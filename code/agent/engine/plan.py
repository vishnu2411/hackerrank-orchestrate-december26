"""plan_case: dossier -> interpretation (rules, optionally corrected by a model) -> math -> output row."""
from __future__ import annotations

import math
from fractions import Fraction

from ..dossier import build_dossier, meets
from .allocation import Candidate, allocate
from .guardrail import headroom
from .netvalue import net_value
from .rules import rule_interpretation
from .schedule import parse_test_terms, test_feasibility
from .schema import Interpretation

UNIT = {"cost_per_outcome": "USD", "max_confirmed_outcomes": "count", "net_value": "USD"}


def _r2(x):
    return None if x is None else round(float(x), 2)


def _num(x):
    if x is None:
        return None
    x = round(float(x), 2)
    return int(x) if x.is_integer() else x


def pair_stats(d: dict, ad_id: str, scope_id: str) -> dict:
    """Pooled primary and secondary for one (ad, scope) from settled delivery rows."""
    req = d["request"]
    ms = [m for m in d["metrics"] if m["ad_id"] == ad_id and m["scope_id"] == scope_id]
    out = {"deliveries": [m["delivery_id"] for m in ms], "spend_usd": None, "outcomes": None,
           "primary_status": "unavailable", "secondary_status": "unavailable", "secondary_rate_pct": None,
           "secondary_num": None, "secondary_den": None, "outcome_report_ids": [], "secondary_report_ids": []}
    if not ms:
        return out
    out["spend_usd"] = _r2(sum(m["spend_usd"] for m in ms))
    out["outcome_report_ids"] = [m["outcome_report_id"] for m in ms if m["outcome_report_id"]]
    out["secondary_report_ids"] = [m["secondary_report_id"] for m in ms if m.get("secondary_report_id")]
    sts = {m["outcome_status"] for m in ms}
    if sts == {"confirmed"}:
        out["outcomes"] = sum(m["outcomes"] for m in ms)
        out["primary_status"] = "confirmed"
    else:
        out["primary_status"] = "pending" if "pending" in sts else "unavailable"
    ss = {m["secondary_status"] for m in ms}
    if ss == {"confirmed"}:
        num = int(sum(m["secondary_numerator"] for m in ms))
        den = int(sum(m["secondary_denominator"] for m in ms))
        out.update(secondary_status="confirmed", secondary_num=num, secondary_den=den,
                   secondary_rate_pct=_r2(Fraction(num * 100, den)) if den else None)
    else:
        out["secondary_status"] = "pending" if "pending" in ss else "unavailable"
    out["meets_limit"] = meets(out["secondary_rate_pct"], req["secondary_operator"], req["secondary_limit_pct"])
    return out


def unit_value(d: dict | None, ad_id: str, scope_id: str, req: dict) -> tuple[float, float, dict] | None:
    """(contribution per outcome, incentive to subtract, source record) for net value, or None."""
    c = next((x for x in (d or {}).get("contributions", []) if x["ad_id"] == ad_id and x["scope_id"] == scope_id), None)
    if c is None:
        if req.get("outcome_value_usd") is None:
            return None
        c = {"value_usd": req["outcome_value_usd"], "source_id": req["case_id"], "before_incentive": True}
    inc = (req.get("incentive_cost_usd") or 0) if c.get("before_incentive", True) else 0
    return c["value_usd"], inc, c


def primary_value(objective: str, st: dict, req: dict, uv=None):
    n, spend = st["outcomes"], st["spend_usd"]
    if st["primary_status"] != "confirmed":
        return None, st["primary_status"]
    if objective == "max_confirmed_outcomes":
        return n, "confirmed"
    if objective == "net_value":
        if uv is None:
            return None, "unavailable"
        return net_value(n, uv[0], spend, uv[1])["net_value_usd"], "confirmed"
    if not n:
        return None, "unavailable"
    return _r2(Fraction(str(spend)) / n), "confirmed"


def value_per_dollar(objective: str, st: dict, req: dict, uv=None) -> float:
    n, spend = st["outcomes"], st["spend_usd"]
    if not n or not spend:
        return 0.0
    if objective == "net_value":
        # no resolvable contribution -> no value: never rank net value on raw outcomes
        return float(net_value(n, uv[0], spend, uv[1])["_exact_per_dollar"]) if uv else 0.0
    return float(Fraction(n) / Fraction(str(spend)))


def plan_case(ds, request: dict, media=None, interpreter=None, dossier: dict | None = None) -> dict:
    d = dossier or build_dossier(ds, request, media)
    req = d["request"]
    objective = req["objective"]
    interp: Interpretation = rule_interpretation(d)
    if interpreter is not None:
        interp = interpreter(d, interp)
    limits = {l["limit_id"]: l for l in d["ad_limits"]}
    scopes = {s["scope_id"]: s for s in d["scopes"]}
    budget = req["budget_usd"]

    # ---- candidates -----------------------------------------------------------
    cands, stats, considered = [], {}, []
    for r in interp.placements:
        st = pair_stats(d, r.ad_id, r.scope_id)
        stats[(r.ad_id, r.scope_id)] = st
        if not r.include:
            continue
        lim = limits.get(r.binding_limit_id) if r.binding_limit_id else None
        scope_cap = scopes.get(r.scope_id, {}).get("max_spend_usd")
        uv = unit_value(d, r.ad_id, r.scope_id, req) if objective == "net_value" else None
        st["unit_value"] = uv
        vpd = value_per_dollar(objective, st, req, uv)
        if lim is not None and "block_booking" in lim["flags"]:
            price = lim["max_spend_usd"]
            proj = math.floor(Fraction(str(price)) / Fraction(str(st["spend_usd"])) * st["outcomes"]) if st["spend_usd"] else 0
            val = proj
            if objective == "net_value":
                val = float(proj * (Fraction(str(uv[0])) - Fraction(str(uv[1]))) - Fraction(str(price))) if uv else 0.0
            st["projected_outcomes"] = proj
            st["projected_value"] = val
            cands.append(Candidate(r.ad_id, r.scope_id, block_price_usd=price, block_value=val))
            continue
        caps = [c for c in (scope_cap, lim.get("max_spend_usd") if lim else None) if c is not None]
        if lim is not None and lim.get("remaining_capacity") is not None and st["outcomes"]:
            caps.append(math.floor(lim["remaining_capacity"] * Fraction(str(st["spend_usd"])) / st["outcomes"]))
        cands.append(Candidate(r.ad_id, r.scope_id, value_per_dollar=vpd, cap_usd=min(caps) if caps else None))
    scope_caps = {s: scopes[s].get("max_spend_usd") for s in {c.scope_id for c in cands}}
    alloc = allocate(cands, budget, scope_caps, interp.max_blocks)

    # ---- decision metrics ----------------------------------------------------------
    sec = {"name": req["secondary_metric"], "unit": "percent", "operator": req["secondary_operator"],
           "limit": _num(req["secondary_limit_pct"])}
    dm = []
    eligible = {(p["ad_id"], p["scope_id"]) for p in d["placements"] if p["is_eligible"]}
    for r in interp.placements:
        st = stats[(r.ad_id, r.scope_id)]
        if not st["deliveries"] or (r.ad_id, r.scope_id) not in eligible:
            continue  # worked plans report metrics for eligible placements only
        val, status = primary_value(objective, st, req, unit_value(d, r.ad_id, r.scope_id, req) if objective == "net_value" else None)
        if "projected_outcomes" in st:
            # net value: projected booking contribution in USD; otherwise whole projected outcomes
            val = st["projected_value"] if objective == "net_value" else st["projected_outcomes"]
            status = "projected"
        dm.append({"ad_variant_id": r.ad_id, "scope": {"scope_id": r.scope_id},
                   "spend_usd": _num(st["spend_usd"]), "qualifying_outcomes": st["outcomes"],
                   "primary": {"name": objective, "value": _num(val), "unit": "count" if status == "projected" and objective != "net_value" else UNIT[objective], "status": status},
                   "secondary": {**sec, "value": _num(st["secondary_rate_pct"]), "status": st["secondary_status"],
                                 "meets_limit": st.get("meets_limit")}})

    # ---- comparisons -----------------------------------------------------------------
    comparisons = []
    for ac in interp.analyzed_comparisons:
        c = next((x for x in d["comparisons"] if x["comparison_id"] == ac.comparison_id), None)
        if not c:
            continue
        arm_txt = []
        for arm, dels in c["arms"].items():
            ms = [m for m in d["metrics"] if m["delivery_id"] in dels]
            if len(dels) > 1 and not c["pooling_allowed"]:
                ms = ms[:1]  # do not pool unverifiable rosters: report the main delivery only
            spend = sum(m["spend_usd"] for m in ms)
            outs = [m["outcomes"] for m in ms]
            n = sum(outs) if all(o is not None for o in outs) else None
            cpo = _r2(Fraction(str(spend)) / n) if n else None
            nums = [m.get("secondary_numerator") for m in ms]
            dens = [m.get("secondary_denominator") for m in ms]
            rate = _r2(Fraction(int(sum(nums)) * 100, int(sum(dens)))) if None not in nums and None not in dens and sum(dens) else None
            ok = meets(rate, req["secondary_operator"], req["secondary_limit_pct"])
            arm_txt.append(f"{arm} ({'+'.join(m['delivery_id'] for m in ms)}): spend ${_num(spend)}, "
                           f"{n if n is not None else 'pending'} qualifying outcomes"
                           + (f", ${cpo} per outcome" if cpo is not None else "")
                           + (f", {req['secondary_metric']} {rate}% ({'meets' if ok else 'misses'} the limit)" if rate is not None
                              else f", {req['secondary_metric']} pending"))
        finding = "; ".join(arm_txt) + "."
        if c["has_leakage"]:
            finding += " Arms are not comparable: assignment leaked outside the roster."
        if ac.confounded:
            finding += " More than one element changed, so the result credits the whole ad, not one element."
        if ac.finding_note:
            finding += " " + ac.finding_note
        comparisons.append({"status": "analyzed", "comparison_id": c["comparison_id"], "arms": sorted(c["arms"]),
                            "varied": ac.varied, "held_fixed": ac.held_fixed, "finding": finding})
    remaining = alloc["unallocated_usd"]
    for t in interp.proposed_tests:
        entry = {"status": "proposed", "comparison_id": None, "arms": t.arms, "varied": t.varied,
                 "held_fixed": t.held_fixed, "decision_rule": t.decision_rule}
        lim = limits.get(t.test_limit_id) if t.test_limit_id else None
        # slot terms: the named limit row, else the request itself ("$25 of media for each arm")
        def _has_price(x):
            return x.get("media_per_arm_usd") is not None or x.get("total_cost_usd") is not None
        priced = parse_test_terms(lim["reason"], req["as_of"]) if lim is not None else []
        if not any(_has_price(x) for x in priced):
            # the named row carries no price (or none was named): use the request's own terms
            q = [x for x in parse_test_terms(req.get("question") or "", req["as_of"]) if _has_price(x)]
            priced = q or priced
        if priced:
            slots = []
            for s in priced:
                f = test_feasibility(s, remaining, t.result_needed_by)
                slots.append({**{k: v for k, v in s.items() if v is not None}, **f})
            ok = [s for s in slots if s["feasible"]]
            best = min(ok, key=lambda s: s["estimated_cost_usd"]) if ok else (slots[0] if slots else None)
            if best:
                entry.update(estimated_cost_usd=best["estimated_cost_usd"], available_for_test_usd=remaining,
                             fits_budget=best["fits_budget"])
                if t.result_needed_by:
                    entry["fits_deadline"] = best["fits_deadline"]
                entry["slots"] = slots
        comparisons.append(entry)

    # ---- guardrail tolerance ---------------------------------------------------------
    tolerances = []
    for did in interp.guardrail_tolerance_for:
        m = next((x for x in d["metrics"] if x["delivery_id"] == did), None)
        if m and m.get("secondary_denominator"):
            tolerances.append({"delivery_id": did, **headroom(m["secondary_numerator"] or 0, m["secondary_denominator"],
                                                              req["secondary_limit_pct"], req["secondary_operator"])})

    # ---- evidence ------------------------------------------------------------------------
    refs = [{"source_id": req["case_id"], "detail": f"${_num(budget)} budget; {req['secondary_metric']} "
             f"{req['secondary_operator']} {_num(req['secondary_limit_pct'])}%; evidence cutoff {req['as_of']}"}]
    q_terms = [c for c in d.get("contributions", []) if c.get("source") == "request_text"]
    if q_terms:
        seen_ad = {}
        for c in q_terms:
            seen_ad.setdefault(c["ad_id"], c)
        refs[0]["detail"] += ("; signed contribution " + ", ".join(f"${_num(c['value_usd'])} for {a}" for a, c in seen_ad.items())
                              + f" (effective {q_terms[0]['effective_on']})")
    funded = {(a["ad_id"], a["scope_id"]) for a in alloc["allocations"]}
    by_delivery = {m["delivery_id"]: m for m in d["metrics"]}
    for r in interp.placements:
        st = stats[(r.ad_id, r.scope_id)]
        key = (r.ad_id, r.scope_id)
        if not st["deliveries"] or not (r.include or key in funded or r.binding_limit_id or key in eligible):
            continue
        # worked plans cite each eligible placement's deliveries and reports, funded or not
        for did in st["deliveries"]:
            m = by_delivery[did]
            refs.append({"source_id": did, "detail": f"{r.ad_id} in {r.scope_id}: ${_num(m['spend_usd'])} spend"
                         + (f", {m['outcomes']} qualifying outcomes" if m["outcomes"] is not None else f", outcomes {m['outcome_status']}")})
        for rid in st["outcome_report_ids"]:
            refs.append({"source_id": rid, "detail": f"{r.ad_id} in {r.scope_id}: qualifying outcome report"})
        for rid in st["secondary_report_ids"]:
            refs.append({"source_id": rid, "detail": f"{r.ad_id} in {r.scope_id}: {req['secondary_metric']}"})
        uv = st.get("unit_value")
        contrib_txt = (f"signed contribution ${_num(uv[0])} per qualifying outcome"
                       + (f", less ${_num(uv[1])} incentive" if uv[1] else "")) if uv else None
        if r.binding_limit_id:
            refs.append({"source_id": r.binding_limit_id, "detail": f"{r.ad_id} in {r.scope_id}: governing ad limit"
                         + (f"; {contrib_txt}" if uv and uv[2].get("source_id") == r.binding_limit_id else "")})
        if uv and uv[2].get("source_id") not in (req["case_id"], r.binding_limit_id):
            refs.append({"source_id": uv[2]["source_id"], "detail": f"{r.ad_id} in {r.scope_id}: {contrib_txt}"})
    for a in alloc["allocations"]:
        cap = scopes[a["scope_id"]].get("max_spend_usd")
        refs.append({"source_id": a["scope_id"], "detail": "Eligible placement" + (f"; scope cap ${_num(cap)}" if cap is not None else "")})
    for c in comparisons:
        if c.get("comparison_id"):
            refs.append({"source_id": c["comparison_id"], "detail": "Completed comparison used in the plan"})
    for c in interp.creative_recommendations:
        if c.ad_variant_id:
            refs.append({"source_id": c.ad_variant_id, "detail": f"Creative reviewed: {c.element}"})
        if c.source_id:
            refs.append({"source_id": c.source_id, "detail": f"Basis for the {c.element} recommendation"})
    for n in interp.evidence_notes:
        refs.append(n.model_dump())
    seen, uniq = set(), []
    for r in refs:
        if r["source_id"] not in seen:
            seen.add(r["source_id"]); uniq.append(r)

    # ---- rationale -----------------------------------------------------------------------
    if alloc["allocations"]:
        parts = [f"Fund {', '.join(f'{a['ad_id']} in {a['scope_id']} (${_num(a['allocation_usd'])})' for a in alloc['allocations'])}."]
    else:
        parts = ["Hold the budget: no placement is eligible, confirmed and within the guardrail at the cutoff."]
    parts.append(f"${_num(alloc['unallocated_usd'])} stays unallocated.")
    if interp.rationale and interp.rationale.strip():
        parts = [_cap_sentences(interp.rationale.strip())]

    plan = {
        "case_id": req["case_id"],
        "allocations_json": [{"ad_variant_id": a["ad_id"], "scope": {"scope_id": a["scope_id"]},
                              "allocation_usd": a["allocation_usd"]} for a in alloc["allocations"]],
        "unallocated_budget_usd": _num(alloc["unallocated_usd"]),
        "decision_metrics_json": dm,
        "creative_recommendations_json": [{k: v for k, v in c.model_dump().items() if v is not None}
                                          for c in interp.creative_recommendations],
        "comparisons_json": comparisons,
        "evidence_refs_json": uniq,
        "rationale": " ".join(parts),
    }
    plan["_trace"] = {"interpretation": interp.model_dump(), "allocation": alloc, "tolerances": tolerances}
    return plan


RATIONALE_MAX_CHARS = 300


def _cap_sentences(text: str, limit: int = RATIONALE_MAX_CHARS) -> str:
    """Keep whole sentences up to `limit` characters (always at least the first sentence)."""
    import re as _re
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    sents = _re.split(r"(?<=[.!?])\s+", text)
    out = sents[0]
    for s in sents[1:]:
        if len(out) + 1 + len(s) > limit:
            break
        out += " " + s
    return out
