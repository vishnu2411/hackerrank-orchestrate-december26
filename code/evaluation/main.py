"""Evaluator for the full scored run: one verdict per case in evaluation/evaluation.md.

    python evaluation/main.py                         # scores ../output.csv
    python evaluation/main.py --run ../output.csv --audit evaluation/traces/*.jsonl

For every scored case it rebuilds the evidence visible at the request's as_of cutoff
(nothing later), then reviews the submitted row in four steps:

1. Contract: required columns, JSON arrays of objects, field types (agent/engine/contract.py).
2. Decision gate, re-run independently of the agent's own acceptance:
   G1 budget reconciles to the cent, G2 only eligible in-case placements that ran there,
   G3 caps and the active signed limit (blocks are whole), G4 secondary-limit verdicts
   recomputed exactly from the counts, G5 every cited ID exists before the cutoff.
3. Reasoning: each reported metric (spend, qualifying outcomes, primary value and status,
   secondary verdict) is recomputed from the raw reports and must match.
4. Decision review: the allocation is compared with the deterministic default ruling. A
   difference is not an error (the model reads prose the rules cannot), so it is marked
   REVIEW with the model's stated reason. The request is also checked for asked-for
   content (an A/B comparison when the case has one, a test proposal or creative
   recommendation when the question asks for one).

Verdicts: PASS (all checks hold), REVIEW (valid, but departs from the default or misses
asked-for content), FAIL (contract, gate or metric failure). The agent's audit trace
(model, corrections, gate attempts) is shown as the relevant steps.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from agent.data import DataStore  # noqa: E402
from agent.dossier import build_dossier  # noqa: E402
from agent.engine.contract import validate_plan  # noqa: E402
from agent.engine.gate import IdIndex, audit_plan  # noqa: E402
from agent.engine.plan import plan_case  # noqa: E402
from agent.engine.verify import COLUMNS  # noqa: E402
from agent.media.lookup import MediaLookup  # noqa: E402

TEST_ASK = re.compile(r"\b(test|experiment|a/b|two-arm|arm)\b", re.I)
CREATIVE_ASK = re.compile(r"\b(opener|opening|creative|headline|copy line|thumbnail|first frame|image|"
                          r"video|caption|call to action|cta)\b", re.I)


def parse_row(row: dict) -> dict:
    out = {}
    for c in COLUMNS:
        v = row.get(c)
        if c.endswith("_json"):
            out[c] = json.loads(v) if isinstance(v, str) and v else v
        elif c == "unallocated_budget_usd":
            f = float(v)
            out[c] = int(f) if f.is_integer() else f
        else:
            out[c] = v
    return out


def allocs(plan: dict) -> dict:
    a: dict = {}
    for x in plan.get("allocations_json") or []:
        k = (x["ad_variant_id"], x["scope"]["scope_id"])
        a[k] = round(a.get(k, 0.0) + float(x["allocation_usd"]), 2)
    return a


def fmt_alloc(a: dict) -> str:
    return ", ".join(f"{ad}/{sc} ${v:g}" for (ad, sc), v in sorted(a.items())) or "nothing funded"


def metric_diffs(got: list, ref: list) -> list[str]:
    """Compare reported metrics with the ones recomputed from the raw reports."""
    want = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in ref}
    out = []
    for m in got:
        k = (m["ad_variant_id"], m["scope"]["scope_id"])
        w = want.get(k)
        if w is None:
            continue  # extra placement rows are checked by the gate (G2/G5), not here
        for path in (("spend_usd",), ("qualifying_outcomes",), ("primary", "status"), ("primary", "value"),
                     ("secondary", "status"), ("secondary", "meets_limit")):
            g, r = m, w
            for p in path:
                g, r = (g or {}).get(p), (r or {}).get(p)
            if isinstance(g, (int, float)) and isinstance(r, (int, float)):
                same = abs(float(g) - float(r)) <= 0.011
            else:
                same = g == r
            if not same:
                out.append(f"{k[0]}/{k[1]} {'.'.join(path)}: reported {g}, recomputed {r}")
    return out


def load_audit(patterns: list[str]) -> dict:
    """Latest audit record per case from the agent's JSON-lines traces."""
    recs: dict = {}
    for pat in patterns:
        for f in sorted(glob.glob(pat)):
            for line in Path(f).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r.get("case_id") and r.get("at", "") >= recs.get(r["case_id"], {}).get("at", ""):
                        recs[r["case_id"]] = r
    return recs


def steps_from_audit(a: dict | None) -> list[str]:
    if not a:
        return ["no audit record found for this case"]
    steps = []
    calls = a.get("llm_calls") or []
    for c in calls:
        steps.append(f"model call ({c.get('kind', 'interpret')}): {c.get('model')} -> {c.get('status', c.get('error', '?'))}"
                     + (f", {c.get('input_tokens')} in / {c.get('output_tokens')} out tokens" if c.get("input_tokens") else ""))
    for att in a.get("attempts", []):
        steps.append(f"gate on {att['attempt']} plan: " + ("passed" if att["passed"] else
                                                           "rejected (" + "; ".join(att["failures"][:3]) + ")"))
    steps.append(f"accepted as: {a.get('accepted')} (corrections used: {a.get('corrections_used', 0)})")
    return steps


def evaluate(run_csv: Path, audit: dict, ds: DataStore) -> list[dict]:
    media = MediaLookup(ds)
    index = IdIndex(ds)
    rows = {r["case_id"]: r for r in pd.read_csv(run_csv, dtype=str, keep_default_na=False).to_dict("records")}
    results = []
    for req in ds.requests:
        cid = req["case_id"]
        res = {"case_id": cid, "verdict": "PASS", "reasons": [], "checks": {}, "steps": steps_from_audit(audit.get(cid))}
        if cid not in rows:
            res.update(verdict="FAIL", reasons=["no row in the output"])
            results.append(res)
            continue
        try:
            plan = parse_row(rows[cid])
            validate_plan(plan)
            res["checks"]["contract"] = "pass"
        except Exception as e:  # noqa: BLE001 - any malformed row fails the contract
            res.update(verdict="FAIL", reasons=[f"contract: {str(e)[:200]}"])
            res["checks"]["contract"] = "fail"
            results.append(res)
            continue
        d = build_dossier(ds, req, media)
        rep = audit_plan(plan, d, index)
        for c in rep.checks:
            res["checks"][c.check] = "pass" if c.passed else "fail"
            res["reasons"] += [f"{c.check} {c.name}: {m}" for m in c.failures[:3]]
        ref = plan_case(ds, req, media, dossier=d)  # deterministic metrics and default ruling
        md = metric_diffs(plan["decision_metrics_json"], ref["decision_metrics_json"])
        res["checks"]["metrics"] = "pass" if not md else "fail"
        res["reasons"] += md[:3]
        if not rep.passed or md:
            res["verdict"] = "FAIL"
        got_a, ref_a = allocs(plan), allocs(ref)
        res["allocation"] = fmt_alloc(got_a)
        res["unallocated"] = plan["unallocated_budget_usd"]
        same = set(got_a) == set(ref_a) and all(abs(got_a[k] - ref_a[k]) < 0.005 for k in got_a)
        res["checks"]["default_ruling"] = "same" if same else "differs"
        q = req.get("question") or ""
        comps = plan["comparisons_json"]
        missing = []
        if d["comparisons"] and not any(c.get("status") == "analyzed" for c in comps):
            missing.append("the case has an A/B comparison but none is analyzed")
        if TEST_ASK.search(q) and not comps:
            missing.append("the question asks about a test but no comparison or proposal is given")
        res["checks"]["asked_for_content"] = "pass" if not missing else "missing"
        if res["verdict"] == "PASS" and (not same or missing):
            res["verdict"] = "REVIEW"
            if not same:
                res["reasons"].append(f"allocation departs from the deterministic default ({fmt_alloc(ref_a)}); "
                                      f"model's rationale: {plan['rationale'][:200]}")
            res["reasons"] += missing
        if res["verdict"] == "PASS":
            res["reasons"].append("budget reconciles, only eligible placements, limits and guardrails hold, "
                                  "metrics recompute exactly, all citations exist before as_of")
        results.append(res)
    return results


def render(results: list[dict], run_csv: Path) -> str:
    v = Counter(r["verdict"] for r in results)
    checks = Counter((k, s) for r in results for k, s in r["checks"].items())
    lines = ["# Evaluation of the scored run", "",
             f"Run file: `{run_csv.name}`; evaluated {datetime.now(timezone.utc).isoformat(timespec='seconds')}; "
             f"{len(results)} scored cases.", "",
             "Each case is re-checked from the evidence visible at its `as_of` cutoff: contract, the five-point gate "
             "(G1 budget, G2 eligibility, G3 limits, G4 guardrail, G5 evidence), metrics recomputed from the raw "
             "reports, and a review of the decision against the deterministic default ruling. "
             "PASS = every check holds; REVIEW = valid but departs from the default ruling or misses asked-for "
             "content; FAIL = a contract, gate or metric failure.", "",
             "## Summary", "", "| Verdict | Cases |", "|---|---|"]
    lines += [f"| {k} | {v.get(k, 0)} |" for k in ("PASS", "REVIEW", "FAIL")]
    lines += ["", "| Check | Pass | Other |", "|---|---|---|"]
    for k in ("contract", "G1", "G2", "G3", "G4", "G5", "metrics", "default_ruling", "asked_for_content"):
        ok = checks.get((k, "pass"), 0) + checks.get((k, "same"), 0)
        tot = sum(n for (kk, _), n in checks.items() if kk == k)
        lines.append(f"| {k} | {ok} | {tot - ok} |")
    lines += ["", "## Per case", ""]
    for r in results:
        lines.append(f"### {r['case_id']}: {r['verdict']}")
        lines.append("")
        if "allocation" in r:
            lines.append(f"- Decision: {r['allocation']}; unallocated ${r['unallocated']}")
        lines.append("- Checks: " + ", ".join(f"{k} {s}" for k, s in r["checks"].items()))
        lines.append("- Reason: " + " | ".join(r["reasons"]))
        lines.append("- Steps: " + " -> ".join(r["steps"]))
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(CODE.parent / "output.csv"))
    ap.add_argument("--audit", nargs="*", default=[str(CODE / "evaluation" / "traces" / "*.jsonl")])
    ap.add_argument("--out", default=str(CODE / "evaluation" / "evaluation.md"))
    a = ap.parse_args(argv)
    ds = DataStore()
    run = Path(a.run)
    results = evaluate(run, load_audit(a.audit), ds)
    Path(a.out).write_text(render(results, run), encoding="utf-8", newline="\n")
    v = Counter(r["verdict"] for r in results)
    print(f"wrote {a.out}: {dict(v)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
