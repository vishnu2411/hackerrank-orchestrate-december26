"""Compare engine plans with the worked sample plans.

    python tools/score_samples.py            # 9 dev cases
    HOLDOUT_UNLOCK=1 python tools/score_samples.py --holdout   # final check only
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.data import DataStore  # noqa: E402
from agent.engine import plan_case  # noqa: E402
from eval.splits import load_split  # noqa: E402


def alloc_set(rows):
    return {(a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2)) for a in rows}


def metric_map(rows):
    return {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in rows}


def main():
    split = "holdout" if "--holdout" in sys.argv else "dev"
    ds = DataStore()
    reqs = {r["case_id"]: r for r in ds.sample_requests}
    tot = {"alloc": 0, "unalloc": 0, "prim": 0, "prim_n": 0, "sec": 0, "sec_n": 0}
    ids = load_split(split)
    for cid in ids:
        want = ds.sample_outputs[cid]
        got = plan_case(ds, reqs[cid])
        wa, ga = alloc_set(json.loads(want["allocations_json"])), alloc_set(got["allocations_json"])
        ok_a = wa == ga
        ok_u = abs(float(want["unallocated_budget_usd"]) - float(got["unallocated_budget_usd"])) < 0.01
        tot["alloc"] += ok_a; tot["unalloc"] += ok_u
        wm, gm = metric_map(json.loads(want["decision_metrics_json"])), metric_map(got["decision_metrics_json"])
        for k, m in wm.items():
            g = gm.get(k)
            tot["prim_n"] += 1; tot["sec_n"] += 1
            if g and g["primary"]["status"] == m["primary"]["status"] and \
                    (m["primary"]["value"] is None and g["primary"]["value"] is None or
                     m["primary"]["value"] is not None and g["primary"]["value"] is not None and
                     abs(float(m["primary"]["value"]) - float(g["primary"]["value"])) < 0.011):
                tot["prim"] += 1
            if g and g["secondary"]["status"] == m["secondary"]["status"] and g["secondary"]["meets_limit"] == m["secondary"]["meets_limit"]:
                tot["sec"] += 1
        print(f"{cid}: alloc {'OK ' if ok_a else 'XX '} unalloc {'OK' if ok_u else 'XX'}"
              + ("" if ok_a else f"\n   want {sorted(wa)}\n   got  {sorted(ga)}"))
    n = len(ids)
    print(f"\n{split}: allocations {tot['alloc']}/{n}, unallocated {tot['unalloc']}/{n}, "
          f"primary metrics {tot['prim']}/{tot['prim_n']}, secondary {tot['sec']}/{tot['sec_n']}")


if __name__ == "__main__":
    main()
