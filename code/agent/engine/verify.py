"""Hard checks on a finished plan. A plan that fails is never cached as verified."""
from __future__ import annotations

from pydantic import ValidationError

from .contract import validate_plan
from .gate import audit_plan

COLUMNS = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
           "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]


def verify_plan(plan: dict, d: dict, index=None) -> list[str]:
    """Contract, required columns, then the five-point gate (agent/engine/gate.py)."""
    errs = []
    try:
        validate_plan(plan)
    except ValidationError as e:
        errs += [f"contract: {'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()[:10]]
    for c in COLUMNS:
        if c not in plan:
            errs.append(f"missing column {c}")
    for c in COLUMNS[1:]:
        if c.endswith("_json") and not isinstance(plan.get(c), list):
            errs.append(f"{c} is not a list")
    if errs:
        return errs  # malformed rows are not audited further
    return audit_plan(plan, d, index).failures()
