"""Five-point deterministic verification gate.

Every plan (model-assisted or rules-only) is audited against the case's
pre-cutoff dossier before it is accepted, cached or written:

  G1 budget      allocations + unallocated == request budget, within one cent
  G2 eligibility each funded placement is an eligible case scope and a campaign ad
                 (never a peer benchmark), and the ad actually ran or is booked there
  G3 limits      no funded placement exceeds its scope cap or its latest active
                 signed ad limit; each funded placement has a confirmed primary
                 and a passing secondary guardrail
  G4 guardrail   every secondary verdict matches its value, operator and threshold
                 (exact arithmetic on the dossier's numerator/denominator)
  G5 evidence    every cited identifier exists in the pre-cutoff dossier

    report = audit_plan(plan, dossier)          # GateReport
    report.passed, report.failures()

Only the dossier decides pass/fail. ``IdIndex`` (built from the full
database) is used for one thing: telling a *leaked* identifier (it exists,
but after the cutoff or in another case) from a *hallucinated* one.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from fractions import Fraction

from .plan import pair_stats
from ..limits import select_limit

GATE_VERSION = "gate-v1"
CENT = Fraction(1, 100)
CHECKS = {
    "G1": "budget reconciles within one cent",
    "G2": "funded placements are eligible campaign placements",
    "G3": "funded placements within caps, confirmed and guardrail-passing",
    "G4": "guardrail verdicts match value, operator and threshold",
    "G5": "cited identifiers exist in the pre-cutoff dossier",
}
ID_RE = re.compile(r"\b(?:case|campaign|scope|ad|delivery|outcome-report|secondary-report|ad-limit|ab-test|video-segment)_\d+\b")


def _f(x) -> Fraction:
    return Fraction(str(x))


@dataclass
class CheckResult:
    check: str
    name: str
    failures: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failures


@dataclass
class GateReport:
    case_id: str
    checks: list[CheckResult]

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    def failures(self) -> list[str]:
        return [f"{c.check}: {m}" for c in self.checks for m in c.failures]

    def to_dict(self) -> dict:
        return {"case_id": self.case_id, "gate_version": GATE_VERSION, "passed": self.passed,
                "checks": {c.check: {"name": c.name, "passed": c.passed, "failures": c.failures} for c in self.checks}}


# ------------------------------------------------------------ id universe --
def dossier_ids(d: dict) -> set[str]:
    """Every identifier a plan may cite for this case."""
    req = d["request"]
    ids = {req["case_id"], req["campaign_id"]}
    ids |= {s["scope_id"] for s in d["scopes"]}
    ids |= {a["ad_id"] for a in d["ads"]}
    ids |= {x["delivery_id"] for x in d["deliveries"]}
    ids |= {x["report_id"] for x in d["outcome_reports"]}
    ids |= {x["report_id"] for x in d["secondary_reports"]}
    ids |= {x["limit_id"] for x in d["ad_limits"]}
    ids |= {x["comparison_id"] for x in d["ab_tests"]}
    ids |= {x["segment_report_id"] for x in d["video_segments"]}
    return {i for i in ids if i}


class IdIndex:
    """Where every identifier lives in the full database (evaluator side only)."""

    TABLES = [("case_scopes", "scope_id"), ("ads", "ad_id"), ("delivery_report", "delivery_id"),
              ("outcome_reports", "report_id"), ("secondary_reports", "report_id"), ("ad_limits", "limit_id"),
              ("ab_tests", "comparison_id"), ("video_segment_metrics", "segment_report_id")]

    def __init__(self, ds):
        self.where: dict[str, str] = {}
        for table, col in self.TABLES:
            for r in ds.query(f"SELECT DISTINCT {col} AS i FROM {table}"):
                self.where.setdefault(r["i"], table)
        for r in ds.requests:
            self.where.setdefault(r["case_id"], "requests")
            self.where.setdefault(r["campaign_id"], "requests")

    def classify(self, ident: str) -> str:
        t = self.where.get(ident)
        return f"leaked ({t} row outside this case's pre-cutoff evidence)" if t else "hallucinated (not in the dataset)"


# ------------------------------------------------------------------ checks --
def _g1_budget(plan, d) -> list[str]:
    budget = d["request"]["budget_usd"]
    allocs = plan.get("allocations_json") or []
    total = sum((_f(a["allocation_usd"]) for a in allocs), Fraction(0))
    un = _f(plan.get("unallocated_budget_usd", 0))
    out = []
    if abs(total + un - _f(budget)) > CENT:
        out.append(f"allocated {float(total):.2f} + unallocated {float(un):.2f} != budget {budget}")
    if un < 0:
        out.append(f"negative unallocated budget {float(un)}")
    for a in allocs:
        if _f(a["allocation_usd"]) <= 0:
            out.append(f"non-positive allocation {a['ad_variant_id']}/{a['scope']['scope_id']}")
    return out


def _g2_eligibility(plan, d) -> list[str]:
    req = d["request"]
    scopes = {s["scope_id"]: s for s in d["scopes"]}
    ads = {a["ad_id"]: a for a in d["ads"]}
    places = {(p["ad_id"], p["scope_id"]) for p in d["placements"]}
    out = []
    for a in plan.get("allocations_json") or []:
        ad, sc = a["ad_variant_id"], a["scope"]["scope_id"]
        s, ad_row = scopes.get(sc), ads.get(ad)
        if s is None:
            out.append(f"{ad}/{sc}: scope not in the case")
        elif s.get("case_id") != req["case_id"]:
            out.append(f"{ad}/{sc}: scope is a peer benchmark scope, not this case's audience")
        elif s.get("eligible") != 1:
            out.append(f"{ad}/{sc}: scope is not eligible")
        if ad_row is None:
            out.append(f"{ad}/{sc}: ad is not in campaign {req['campaign_id']}")
        elif ad_row.get("ad_source") != "campaign":
            out.append(f"{ad}/{sc}: ad is a {ad_row.get('ad_source')} benchmark, not a campaign ad")
        if (ad, sc) not in places:
            out.append(f"{ad}/{sc}: ad never ran or was booked in this scope")
    return out


def _metric_for(plan, ad, sc):
    return next((m for m in plan.get("decision_metrics_json") or []
                 if m["ad_variant_id"] == ad and m["scope"]["scope_id"] == sc), None)


def _exact_meets(num, den, op, limit) -> bool | None:
    if num is None or not den or limit is None:
        return None
    rate = Fraction(int(num) * 100, int(den))
    return rate <= _f(limit) if op == "<=" else rate >= _f(limit) if op == ">=" else None


def _g3_limits(plan, d) -> list[str]:
    req = d["request"]
    scopes = {s["scope_id"]: s for s in d["scopes"]}
    out, per_scope = [], {}
    for a in plan.get("allocations_json") or []:
        ad, sc = a["ad_variant_id"], a["scope"]["scope_id"]
        amt = _f(a["allocation_usd"])
        per_scope[sc] = per_scope.get(sc, Fraction(0)) + amt
        rows = [l for l in d["ad_limits"] if l["ad_id"] == ad and l["scope_id"] == sc]
        lim, _ = select_limit(rows, req["as_of"])
        st = pair_stats(d, ad, sc)
        if lim is not None:
            cap = _f(lim["max_spend_usd"])
            if "block_booking" in lim["flags"]:
                if amt != cap:
                    out.append(f"{ad}/{sc}: indivisible block {lim['limit_id']} costs {lim['max_spend_usd']}, "
                               f"allocated {float(amt)}")
            elif amt > cap + Fraction(1, 200):
                out.append(f"{ad}/{sc}: {float(amt)} exceeds active limit {lim['limit_id']} ({lim['max_spend_usd']})")
            rc = lim.get("remaining_capacity")
            if rc is not None and st["outcomes"] and st["spend_usd"]:
                proj = amt * st["outcomes"] / _f(st["spend_usd"])
                if proj > rc:
                    out.append(f"{ad}/{sc}: projected {float(proj):.1f} outcomes exceed remaining capacity {rc} "
                               f"of {lim['limit_id']}")
        if st["primary_status"] != "confirmed":
            out.append(f"{ad}/{sc}: primary is {st['primary_status']} in the dossier, not confirmed")
        if st["secondary_status"] != "confirmed":
            out.append(f"{ad}/{sc}: secondary guardrail is {st['secondary_status']}, not confirmed")
        elif _exact_meets(st["secondary_num"], st["secondary_den"], req["secondary_operator"],
                          req["secondary_limit_pct"]) is not True:
            out.append(f"{ad}/{sc}: secondary {st['secondary_rate_pct']}% fails "
                       f"{req['secondary_operator']} {req['secondary_limit_pct']}%")
        m = _metric_for(plan, ad, sc)
        if m is None:
            out.append(f"{ad}/{sc}: funded but has no decision metric")
        else:
            ok_status = {"confirmed"} | ({"projected"} if lim is not None and "block_booking" in lim["flags"] else set())
            if m["primary"]["status"] not in ok_status:
                out.append(f"{ad}/{sc}: reported primary status is {m['primary']['status']}")
            if m["secondary"]["meets_limit"] is not True:
                out.append(f"{ad}/{sc}: reported guardrail verdict is {m['secondary']['meets_limit']}")
    for sc, v in per_scope.items():
        cap = scopes.get(sc, {}).get("max_spend_usd")
        if cap is not None and v > _f(cap) + Fraction(1, 200):
            out.append(f"{sc}: {float(v)} allocated exceeds scope cap {cap}")
    return out


def _g4_guardrail(plan, d) -> list[str]:
    req = d["request"]
    op, limit, name = req["secondary_operator"], req["secondary_limit_pct"], req["secondary_metric"]
    out = []
    for m in plan.get("decision_metrics_json") or []:
        ad, sc, s = m["ad_variant_id"], m["scope"]["scope_id"], m["secondary"]
        tag = f"{ad}/{sc}"
        if s["operator"] != op:
            out.append(f"{tag}: operator {s['operator']} != request {op}")
        if limit is None or _f(s["limit"]) != _f(limit):
            out.append(f"{tag}: threshold {s['limit']} != request {limit}")
        if s["name"] != name:
            out.append(f"{tag}: metric {s['name']} != request {name}")
        # internal consistency: the verdict follows from the reported value
        if s["value"] is None:
            if s["meets_limit"] is not None:
                out.append(f"{tag}: verdict {s['meets_limit']} without a value")
        else:
            own = _f(s["value"]) <= _f(s["limit"]) if s["operator"] == "<=" else _f(s["value"]) >= _f(s["limit"])
            if s["meets_limit"] is not own:
                out.append(f"{tag}: verdict {s['meets_limit']} contradicts {s['value']} {s['operator']} {s['limit']}")
        if s.get("numerator") is not None and s.get("denominator"):
            if abs(Fraction(s["numerator"] * 100, s["denominator"]) - _f(s["value"] or 0)) > Fraction(1, 200):
                out.append(f"{tag}: value {s['value']} != {s['numerator']}/{s['denominator']}")
        # against the dossier
        st = pair_stats(d, ad, sc)
        if not st["deliveries"]:
            out.append(f"{tag}: no pre-cutoff delivery behind this metric")
            continue
        if s["status"] != st["secondary_status"]:
            out.append(f"{tag}: status {s['status']} != dossier {st['secondary_status']}")
        truth = _exact_meets(st["secondary_num"], st["secondary_den"], op, limit) \
            if st["secondary_status"] == "confirmed" else None
        if st["secondary_status"] == "confirmed":
            exact = Fraction(int(st["secondary_num"]) * 100, int(st["secondary_den"]))
            if s["value"] is None or abs(_f(s["value"]) - exact) > Fraction(1, 200):
                out.append(f"{tag}: value {s['value']} != dossier {float(exact):.2f}")
        if s["meets_limit"] is not truth:
            out.append(f"{tag}: verdict {s['meets_limit']} != dossier verdict {truth}")
    return out


def _cited(plan) -> list[tuple[str, str]]:
    """(where, identifier) for every identifier the plan cites."""
    out = []
    for i, e in enumerate(plan.get("evidence_refs_json") or []):
        out.append((f"evidence[{i}]", e["source_id"]))
        out += [(f"evidence[{i}].detail", x) for x in ID_RE.findall(e.get("detail") or "")]
    for i, c in enumerate(plan.get("creative_recommendations_json") or []):
        for k in ("ad_variant_id", "source_id"):
            if c.get(k):
                out.append((f"creative[{i}].{k}", c[k]))
        out += [(f"creative[{i}].text", x) for x in ID_RE.findall(" ".join(str(c.get(k) or "") for k in ("proposed_change", "reason")))]
    for i, c in enumerate(plan.get("comparisons_json") or []):
        if c.get("comparison_id"):
            out.append((f"comparison[{i}]", c["comparison_id"]))
        out += [(f"comparison[{i}].text", x) for x in ID_RE.findall(" ".join(str(c.get(k) or "") for k in ("finding", "decision_rule")))]
    for i, m in enumerate(plan.get("decision_metrics_json") or []):
        out += [(f"metric[{i}]", m["ad_variant_id"]), (f"metric[{i}]", m["scope"]["scope_id"])]
    out += [("rationale", x) for x in ID_RE.findall(plan.get("rationale") or "")]
    return out


def _g5_evidence(plan, d, index: IdIndex | None) -> list[str]:
    known = dossier_ids(d)
    out, seen = [], set()
    for where, ident in _cited(plan):
        if ident in known or (where, ident) in seen:
            continue
        seen.add((where, ident))
        why = index.classify(ident) if index else "not in the pre-cutoff dossier"
        out.append(f"{where} cites {ident}: {why}")
    arms = {c["comparison_id"]: set(c["arms"]) for c in d["comparisons"]}
    for i, c in enumerate(plan.get("comparisons_json") or []):
        cid = c.get("comparison_id")
        if cid in arms and not set(c["arms"]) <= arms[cid]:
            out.append(f"comparison[{i}] arms {sorted(set(c['arms']) - arms[cid])} are not arms of {cid}")
    return out


def audit_plan(plan: dict, d: dict, index: IdIndex | None = None) -> GateReport:
    checks = []
    for key, fn in (("G1", lambda: _g1_budget(plan, d)), ("G2", lambda: _g2_eligibility(plan, d)),
                    ("G3", lambda: _g3_limits(plan, d)), ("G4", lambda: _g4_guardrail(plan, d)),
                    ("G5", lambda: _g5_evidence(plan, d, index))):
        try:
            fails = fn()
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as e:  # malformed row: fail closed
            fails = [f"could not check: {type(e).__name__}: {e}"]
        checks.append(CheckResult(key, CHECKS[key], fails))
    return GateReport(d["request"]["case_id"], checks)


# ------------------------------------------------------------------ repair --
_TAG = re.compile(r"^((?:ad|scope)_\d+)(?:/(scope_\d+))?:")


def repair_plan(plan: dict, d: dict, report: GateReport) -> dict:
    """Last-resort fix for a plan that failed the gate: hold back every funded
    placement that failed G2/G3 (its money goes to unallocated), and drop any
    citation, recommendation or comparison that G5 rejected. Never adds money,
    never edits a metric. The caller must audit the result again."""
    bad_pairs, bad_scopes = set(), set()
    for c in report.checks:
        if c.check not in ("G2", "G3"):
            continue
        for msg in c.failures:
            m = _TAG.match(msg)
            if not m:
                continue
            if m.group(2):
                bad_pairs.add((m.group(1), m.group(2)))
            elif m.group(1).startswith("scope_"):
                bad_scopes.add(m.group(1))
    out = {k: v for k, v in plan.items()}
    keep, held = [], []
    for a in plan["allocations_json"]:
        k = (a["ad_variant_id"], a["scope"]["scope_id"])
        (held if k in bad_pairs or k[1] in bad_scopes else keep).append(a)
    out["allocations_json"] = keep
    spent = sum((_f(a["allocation_usd"]) for a in keep), Fraction(0))
    un = _f(d["request"]["budget_usd"]) - spent
    un = round(float(un), 2)
    out["unallocated_budget_usd"] = int(un) if un.is_integer() else un

    known = dossier_ids(d)

    def clean(x) -> bool:
        return all(i in known for _, i in _cited(x))

    out["evidence_refs_json"] = [e for e in plan["evidence_refs_json"] if clean({"evidence_refs_json": [e]})]
    out["creative_recommendations_json"] = [c for c in plan["creative_recommendations_json"]
                                            if clean({"creative_recommendations_json": [c]})]
    out["comparisons_json"] = [c for c in plan["comparisons_json"] if clean({"comparisons_json": [c]})]
    if held or any(i not in known for i in ID_RE.findall(plan.get("rationale") or "")):
        def money(x):
            x = round(float(x), 2)
            return int(x) if x.is_integer() else x
        parts = ([f"Fund {', '.join(f'{a['ad_variant_id']} in {a['scope']['scope_id']} (${money(a['allocation_usd'])})' for a in keep)}."]
                 if keep else ["Hold the budget: no placement passed every check at the cutoff."])
        parts.append(f"${out['unallocated_budget_usd']} stays unallocated.")
        if held:
            parts.append("Held back " + ", ".join(f"{a['ad_variant_id']} in {a['scope']['scope_id']}" for a in held)
                         + ": its primary result, guardrail or limit could not be confirmed.")
        out["rationale"] = " ".join(parts)
    out["_trace"] = {**plan.get("_trace", {}), "gate_repair": {"held_back": [[a["ad_variant_id"], a["scope"]["scope_id"]] for a in held]}}
    return out
