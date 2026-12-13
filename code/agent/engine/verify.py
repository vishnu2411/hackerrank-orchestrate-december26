"""Hard checks on a finished plan. A plan that fails is never cached as verified."""
from __future__ import annotations

from pydantic import ValidationError

from .contract import validate_plan

COLUMNS = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
           "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]


def verify_plan(plan: dict, d: dict) -> list[str]:
    errs = []
    try:
        validate_plan(plan)
    except ValidationError as e:
        errs += [f"contract: {'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()[:10]]
    req = d["request"]
    for c in COLUMNS:
        if c not in plan:
            errs.append(f"missing column {c}")
    for c in COLUMNS[1:]:
        if c.endswith("_json") and not isinstance(plan.get(c), list):
            errs.append(f"{c} is not a list")
    total = sum(float(a["allocation_usd"]) for a in plan.get("allocations_json", []))
    if total - req["budget_usd"] > 0.005:
        errs.append(f"over budget: {total} > {req['budget_usd']}")
    if abs(req["budget_usd"] - total - float(plan.get("unallocated_budget_usd", -1))) > 0.005:
        errs.append("unallocated != budget - allocations")
    places = {(p["ad_id"], p["scope_id"]): p for p in d["placements"]}
    scope_cap = {s["scope_id"]: s["max_spend_usd"] for s in d["scopes"]}
    by_scope: dict[str, float] = {}
    for a in plan.get("allocations_json", []):
        key = (a["ad_variant_id"], a["scope"]["scope_id"])
        p = places.get(key)
        if p is None or not p["is_eligible"]:
            errs.append(f"funds ineligible or unknown placement {key}")
        if a["allocation_usd"] <= 0:
            errs.append(f"non-positive allocation {key}")
        by_scope[key[1]] = by_scope.get(key[1], 0) + float(a["allocation_usd"])
    blocks = {l["scope_id"] for l in d["ad_limits"] if "block_booking" in l["flags"]}
    for s, v in by_scope.items():
        cap = scope_cap.get(s)
        if cap is not None and s not in blocks and v - cap > 0.005:
            errs.append(f"scope {s} over cap: {v} > {cap}")
    return errs
