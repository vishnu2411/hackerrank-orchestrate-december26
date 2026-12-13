"""Column-by-column comparison of a run CSV with dataset/sample_output.csv.

    python -m eval.compare_outputs --run eval/runs/holdout_llm.csv --out eval/reports/holdout_llm_compare.md

Every output column is compared for the cases in the run:
  allocations          exact (ad, scope, dollars) set; dollar L1
  unallocated          |difference| in dollars
  decision metrics     worked metrics matched (primary status+value, secondary status+verdict); extra rows
  creative recs        count; ad overlap; element overlap (words)
  comparisons          analyzed comparison IDs; proposed-test count; cost / fits_budget / fits_deadline
  evidence refs        source_id precision / recall against the worked citations
  rationale            length; word overlap (Jaccard) with the worked rationale
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from agent.data import DataStore  # noqa: E402
from eval.evaluate import _allocs, _metric_ok, _parse  # noqa: E402

STOP = set("the a an and or of to for in on with is are be it its this that at by as from than then".split())


def _words(t: str | None) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9$%.]+", (t or "").lower()) if w not in STOP and len(w) > 1}


def _jac(a: set, b: set) -> float | None:
    return len(a & b) / len(a | b) if a or b else None


def compare_case(want: dict, got: dict | None) -> dict:
    r = {"case_id": want["case_id"], "present": got is not None}
    if got is None:
        return r
    wa, ga = _allocs(want), _allocs(got)
    r["alloc_exact"] = set(wa) == set(ga) and all(abs(wa[k] - ga[k]) < 0.005 for k in wa)
    r["alloc_l1"] = round(sum(abs(wa.get(k, 0) - ga.get(k, 0)) for k in set(wa) | set(ga)), 2)
    r["unalloc_diff"] = round(float(got["unallocated_budget_usd"]) - float(want["unallocated_budget_usd"]), 2)
    gm = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in got["decision_metrics_json"]}
    wm = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in want["decision_metrics_json"]}
    r["metrics_want"] = len(wm)
    r["metrics_ok"] = sum(_metric_ok(m, gm.get(k)) for k, m in wm.items())
    r["metrics_extra"] = len(set(gm) - set(wm))
    wc, gc = want["creative_recommendations_json"], got["creative_recommendations_json"]
    r["creative_want"], r["creative_got"] = len(wc), len(gc)
    r["creative_ads_match"] = {c.get("ad_variant_id") for c in wc} == {c.get("ad_variant_id") for c in gc}
    r["creative_element_overlap"] = _jac(_words(" ".join(c.get("element", "") for c in wc)),
                                         _words(" ".join(c.get("element", "") for c in gc)))
    wa_ids = {c["comparison_id"] for c in want["comparisons_json"] if c["status"] == "analyzed"}
    ga_ids = {c["comparison_id"] for c in got["comparisons_json"] if c["status"] == "analyzed"}
    r["analyzed_match"] = wa_ids == ga_ids
    wp = [c for c in want["comparisons_json"] if c["status"] == "proposed"]
    gp = [c for c in got["comparisons_json"] if c["status"] == "proposed"]
    r["proposed_want"], r["proposed_got"] = len(wp), len(gp)
    if wp and gp:
        for k in ("estimated_cost_usd", "fits_budget", "fits_deadline"):
            r[f"test_{k}_match"] = wp[0].get(k) == gp[0].get(k) if k in wp[0] else None
    we = {e["source_id"] for e in want["evidence_refs_json"]}
    ge = {e["source_id"] for e in got["evidence_refs_json"]}
    r["evidence_recall"] = round(len(we & ge) / len(we), 3) if we else None
    r["evidence_precision"] = round(len(we & ge) / len(ge), 3) if ge else None
    r["rationale_len_want"], r["rationale_len_got"] = len(want["rationale"]), len(got["rationale"] or "")
    r["rationale_overlap"] = _jac(_words(want["rationale"]), _words(got["rationale"]))
    return r


def summarize(df: pd.DataFrame) -> list[str]:
    p = df[df.present]
    n = len(df)

    def pct(x):
        return f"{100 * x:.1f}%"

    rows = [
        ("Rows present", f"{len(p)}/{n}"),
        ("Allocations: exact match", f"{int(p.alloc_exact.sum())}/{len(p)} ({pct(p.alloc_exact.mean())})"),
        ("Allocations: mean dollar L1", f"${p.alloc_l1.mean():.2f}"),
        ("Unallocated: within one cent", f"{int((p.unalloc_diff.abs() < 0.01).sum())}/{len(p)}"),
        ("Decision metrics: worked metrics matched", f"{int(p.metrics_ok.sum())}/{int(p.metrics_want.sum())} "
                                                     f"({pct(p.metrics_ok.sum() / max(1, p.metrics_want.sum()))})"),
        ("Decision metrics: extra rows we report", f"{int(p.metrics_extra.sum())}"),
        ("Creative recs: same count", f"{int((p.creative_want == p.creative_got).sum())}/{len(p)}"),
        ("Creative recs: same ads", f"{int(p.creative_ads_match.sum())}/{len(p)}"),
        ("Creative recs: element word overlap (mean)", f"{p.creative_element_overlap.dropna().mean():.2f}"),
        ("Comparisons: same analyzed IDs", f"{int(p.analyzed_match.sum())}/{len(p)}"),
        ("Comparisons: same number of proposed tests", f"{int((p.proposed_want == p.proposed_got).sum())}/{len(p)}"),
    ]
    for k in ("estimated_cost_usd", "fits_budget", "fits_deadline"):
        c = f"test_{k}_match"
        if c in p and p[c].notna().any():
            rows.append((f"Proposed test: same {k}", f"{int(p[c].dropna().sum())}/{int(p[c].notna().sum())}"))
    rows += [
        ("Evidence: recall of worked citations (mean)", f"{p.evidence_recall.dropna().mean():.2f}"),
        ("Evidence: precision (mean)", f"{p.evidence_precision.dropna().mean():.2f}"),
        ("Rationale: length worked vs ours (median chars)",
         f"{int(p.rationale_len_want.median())} vs {int(p.rationale_len_got.median())}"),
        ("Rationale: word overlap (mean Jaccard)", f"{p.rationale_overlap.dropna().mean():.2f}"),
    ]
    return ["| Column check | Result |", "|---|---|"] + [f"| {a} | {b} |" for a, b in rows]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out")
    ap.add_argument("--cases", action="store_true", help="include the per-case table")
    a = ap.parse_args(argv)
    ds = DataStore()
    got = {r["case_id"]: _parse(r) for r in pd.read_csv(a.run, dtype=str, keep_default_na=False).to_dict("records")}
    rows = [compare_case(_parse(ds.sample_outputs[cid]), got.get(cid)) for cid in got]
    df = pd.DataFrame(rows)
    md = [f"# {Path(a.run).name} vs sample_output.csv", "", *summarize(df)]
    if a.cases:
        cols = ["case_id", "alloc_exact", "alloc_l1", "unalloc_diff", "metrics_ok", "metrics_want", "creative_want",
                "creative_got", "analyzed_match", "proposed_want", "proposed_got", "evidence_recall",
                "evidence_precision", "rationale_overlap"]
        t = df[[c for c in cols if c in df]]
        md += ["", "## Per case", "", "| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
        md += ["| " + " | ".join("" if pd.isna(v) else (f"{v:.2f}" if isinstance(v, float) else str(v)) for v in r) + " |"
               for r in t.itertuples(index=False)]
    text = "\n".join(md) + "\n"
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
