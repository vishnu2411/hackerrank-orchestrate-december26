"""Run the pipeline on a labelled split and score it against the worked sample plans.

    python -m eval.evaluate --split dev --no-llm          # rules baseline, no API calls
    HOLDOUT_UNLOCK=1 python -m eval.evaluate --split holdout   # full model pipeline
    HOLDOUT_UNLOCK=1 python -m eval.evaluate --split holdout --resume   # after a quota stop
    python -m eval.evaluate --split holdout --score-only --run eval/runs/holdout_llm.csv

Metrics (pandas, one row per case in the split; a missing row counts as wrong):
  schema_valid        row passes the pydantic OutputPlan contract
  verified            row passes the contract and the five-point gate
  exact_allocation    same (ad, scope, dollars to the cent) set as the worked plan
  dollar_l1           sum over (ad, scope) of |worked - ours| dollars; reported as a mean
  unallocated_ok      unallocated budget within one cent
  metric_accuracy     per worked decision metric: primary status and value (+-0.01),
                      secondary status and pass/fail verdict all match
  trap_suite          pass rate of tests/test_synthetic_traps.py (unseen-trap suite)

Phase 5 gate: schema 100%, verified 100%, exact allocation >= 95%,
metric accuracy >= 95%, trap suite 100%.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from agent.data import DataStore  # noqa: E402
from agent.dossier import build_dossier  # noqa: E402
from agent.engine.contract import validate_plan  # noqa: E402
from agent.engine.gate import IdIndex  # noqa: E402
from agent.engine.verify import COLUMNS, verify_plan  # noqa: E402
from eval.splits import load_split  # noqa: E402

GATES = {"schema_valid": 1.0, "verified": 1.0, "exact_allocation": 0.95, "metric_accuracy": 0.95, "trap_suite": 1.0}


def _parse(row: dict) -> dict:
    out = {}
    for c in COLUMNS:
        v = row.get(c)
        if c.endswith("_json"):
            out[c] = json.loads(v) if isinstance(v, str) else v
        elif c == "unallocated_budget_usd":
            f = float(v)
            out[c] = int(f) if f.is_integer() else f
        else:
            out[c] = v
    return out


def _allocs(plan) -> dict:
    a = {}
    for x in plan["allocations_json"]:
        k = (x["ad_variant_id"], x["scope"]["scope_id"])
        a[k] = a.get(k, 0.0) + float(x["allocation_usd"])
    return a


def _metric_ok(w: dict, g: dict | None) -> bool:
    if g is None:
        return False
    wp, gp, ws, gs = w["primary"], g["primary"], w["secondary"], g["secondary"]
    if wp["status"] != gp["status"]:
        return False
    if (wp["value"] is None) != (gp["value"] is None):
        return False
    if wp["value"] is not None and abs(float(wp["value"]) - float(gp["value"])) > 0.011:
        return False
    return ws["status"] == gs["status"] and ws["meets_limit"] == gs["meets_limit"]


def score(split: str, run_csv: Path, ds: DataStore) -> tuple[pd.DataFrame, pd.DataFrame]:
    ids = list(load_split(split))
    reqs = {r["case_id"]: r for r in ds.sample_requests}
    got = {}
    if run_csv.exists() and run_csv.stat().st_size:
        got = {r["case_id"]: r for r in pd.read_csv(run_csv, dtype=str, keep_default_na=False).to_dict("records")}
    index = IdIndex(ds)
    cases, metrics = [], []
    for cid in ids:
        want = _parse(ds.sample_outputs[cid])
        rec = {"case_id": cid, "present": cid in got, "schema_valid": False, "verified": False,
               "exact_allocation": False, "unallocated_ok": False, "verify_failures": ""}
        wa = _allocs(want)
        plan = None
        if cid in got:
            try:
                plan = _parse(got[cid])
                validate_plan(plan)
                rec["schema_valid"] = True
            except (ValueError, ValidationError, TypeError) as e:
                rec["verify_failures"] = f"schema: {str(e)[:200]}"
        if plan is not None and rec["schema_valid"]:
            d = build_dossier(ds, reqs[cid])
            errs = verify_plan(plan, d, index)
            rec["verified"] = not errs
            rec["verify_failures"] = "; ".join(errs[:5])
            ga = _allocs(plan)
            rec["exact_allocation"] = set(wa) == set(ga) and all(abs(wa[k] - ga[k]) < 0.005 for k in wa)
            rec["dollar_l1"] = sum(abs(wa.get(k, 0.0) - ga.get(k, 0.0)) for k in set(wa) | set(ga))
            rec["unallocated_ok"] = abs(float(want["unallocated_budget_usd"]) - float(plan["unallocated_budget_usd"])) < 0.01
            gm = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in plan["decision_metrics_json"]}
        else:
            rec["dollar_l1"] = sum(wa.values())
            gm = {}
        for m in want["decision_metrics_json"]:
            k = (m["ad_variant_id"], m["scope"]["scope_id"])
            metrics.append({"case_id": cid, "ad": k[0], "scope": k[1], "ok": _metric_ok(m, gm.get(k)),
                            "want_primary": f"{m['primary']['status']}:{m['primary']['value']}",
                            "got_primary": f"{gm[k]['primary']['status']}:{gm[k]['primary']['value']}" if k in gm else "missing",
                            "want_secondary": f"{m['secondary']['status']}:{m['secondary']['meets_limit']}",
                            "got_secondary": f"{gm[k]['secondary']['status']}:{gm[k]['secondary']['meets_limit']}" if k in gm else "missing"})
        if not rec["exact_allocation"]:
            rec["want_alloc"] = json.dumps(sorted([f"{a}/{s}=${v:g}" for (a, s), v in wa.items()]))
            rec["got_alloc"] = json.dumps(sorted([f"{a}/{s}=${v:g}" for (a, s), v in _allocs(plan).items()])) if plan else "missing"
        cases.append(rec)
    return pd.DataFrame(cases), pd.DataFrame(metrics)


def trap_suite() -> tuple[int, int]:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rN", "tests/test_synthetic_traps.py",
                        "-p", "no:cacheprovider", "--junitxml", str(CODE / ".cache" / "traps.xml")],
                       cwd=CODE, capture_output=True, text=True)
    import xml.etree.ElementTree as ET
    root = ET.parse(CODE / ".cache" / "traps.xml").getroot()
    suite = root if root.tag == "testsuite" else root[0]
    total = int(suite.get("tests", 0))
    bad = int(suite.get("failures", 0)) + int(suite.get("errors", 0)) + int(suite.get("skipped", 0))
    return total - bad, total


def summarize(cases: pd.DataFrame, metrics: pd.DataFrame, traps: tuple[int, int]) -> dict:
    s = {
        "cases": int(len(cases)),
        "rows_present": int(cases.present.sum()),
        "schema_valid": float(cases.schema_valid.mean()),
        "verified": float(cases.verified.mean()),
        "exact_allocation": float(cases.exact_allocation.mean()),
        "mean_dollar_l1": round(float(cases.dollar_l1.mean()), 2),
        "unallocated_accuracy": float(cases.unallocated_ok.mean()),
        "metric_accuracy": float(metrics.ok.mean()) if len(metrics) else 1.0,
        "metrics_scored": int(len(metrics)),
        "trap_suite": traps[0] / traps[1] if traps[1] else 0.0,
        "trap_tests": f"{traps[0]}/{traps[1]}",
    }
    s["phase5_gate"] = {k: s[k] >= v for k, v in GATES.items()}
    s["phase5_ready"] = all(s["phase5_gate"].values())
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "holdout"], required=True)
    ap.add_argument("--no-llm", action="store_true", help="rules baseline (diagnostic only, not a submission mode)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--run", help="CSV to score (default eval/runs/<split>_<mode>.csv)")
    a = ap.parse_args(argv)
    mode = "rules" if a.no_llm else "llm"
    run_csv = Path(a.run) if a.run else CODE / "eval" / "runs" / f"{a.split}_{mode}.csv"
    run_csv.parent.mkdir(parents=True, exist_ok=True)
    rc = 0
    run_tag = f"{a.split}_{mode}_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if not a.score_only:
        import os
        os.environ["LLM_RUN_TAG"] = run_tag  # every model call of this run is tagged in llm_calls.jsonl
        import main as runner
        args = ["--split", a.split, "--out", str(run_csv), "--audit", str(run_csv.with_suffix(".audit.jsonl"))]
        rc = runner.main(args + (["--no-llm"] if a.no_llm else []) + (["--resume"] if a.resume else []))
    ds = DataStore()
    cases, metrics = score(a.split, run_csv, ds)
    s = summarize(cases, metrics, trap_suite())
    s.update(split=a.split, mode=mode, run=str(run_csv), at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
             quota_stopped=rc == 2)
    rep = CODE / "eval" / "reports" / f"{a.split}_{mode}"
    rep.with_suffix(".json").write_text(json.dumps(s, indent=2))
    cases.to_csv(rep.with_name(rep.name + "_cases.csv"), index=False)
    metrics.to_csv(rep.with_name(rep.name + "_metrics.csv"), index=False)
    if not a.score_only and not a.no_llm:
        from tools.usage_report import load, render
        usage = CODE / "evaluation" / f"test-llm-usage-{a.split}.md"
        usage.parent.mkdir(parents=True, exist_ok=True)
        usage.write_text(render(load(run=run_tag), f"Model usage: {a.split} validation run ({run_tag})"), encoding="utf-8")
        s["usage_report"] = str(usage)
    print(json.dumps(s, indent=2))
    bad = cases[~(cases.exact_allocation & cases.verified)]
    if len(bad) and a.split == "dev":  # only development errors are shown in full
        print(bad.to_string(index=False))
    elif len(bad):
        print(f"{len(bad)} held-out case(s) miss; details in {rep.name}_cases.csv (do not tune on them)")
    return 0 if s["phase5_ready"] else 1


if __name__ == "__main__":
    sys.exit(main())
