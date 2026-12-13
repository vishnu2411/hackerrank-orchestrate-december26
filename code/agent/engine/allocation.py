"""Budget allocation as a mixed-integer linear program (scipy.optimize.milp).

Flexible placements get a spend variable x in [0, cap]; indivisible blocks get
a binary y and cost their full signed price. Objective: maximise expected
outcomes (or net value) per the candidates' per-dollar value; blocks are
scored on their floored projection. Constraints: total budget, shared scope
caps, and at most N blocks. Ties go to the cheaper option, then input order.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


@dataclass
class Candidate:
    ad_id: str
    scope_id: str
    value_per_dollar: float = 0.0       # flex: outcomes or net value per $ spent
    cap_usd: float | None = None        # flex: per-placement ceiling (None = budget)
    block_price_usd: float | None = None  # block: all-or-nothing price
    block_value: float | None = None    # block: floored projected outcomes / net value
    meta: dict = field(default_factory=dict)

    @property
    def is_block(self) -> bool:
        return self.block_price_usd is not None


def allocate(cands: list[Candidate], budget: float, scope_caps: dict[str, float | None] | None = None,
             max_blocks: int | None = 1) -> dict:
    scope_caps = scope_caps or {}
    cands = [c for c in cands if (c.block_price_usd or 0) > 0 or (not c.is_block and c.value_per_dollar > 0)]
    if not cands or budget <= 0:
        return {"allocations": [], "spent_usd": 0.0, "unallocated_usd": round(float(budget), 2), "status": "empty"}
    n = len(cands)
    integral_money = float(budget).is_integer() and all(
        (c.cap_usd is None or float(c.cap_usd).is_integer()) for c in cands if not c.is_block)

    # objective (milp minimises): -(value) + tiny tie-breaks (cheaper first, earlier first)
    eps_cost, eps_order = 1e-7, 1e-9
    obj = np.zeros(n)
    lb, ub, integrality = np.zeros(n), np.zeros(n), np.zeros(n)
    cost = np.zeros(n)  # dollars per unit of the variable
    for i, c in enumerate(cands):
        if c.is_block:
            obj[i] = -(c.block_value or 0) + eps_cost * c.block_price_usd + eps_order * i
            ub[i], integrality[i], cost[i] = 1, 1, c.block_price_usd
        else:
            obj[i] = -c.value_per_dollar + eps_order * i
            ub[i] = min(budget, c.cap_usd if c.cap_usd is not None else budget)
            integrality[i] = 1 if integral_money else 0
            cost[i] = 1
    rows, lo, hi = [cost], [0], [budget]
    for s, cap in scope_caps.items():
        if cap is None:
            continue
        row = np.array([1.0 if (c.scope_id == s and not c.is_block) else 0.0 for c in cands])
        if row.any():
            rows.append(row); lo.append(0); hi.append(cap)
    blocks = np.array([1.0 if c.is_block else 0.0 for c in cands])
    if max_blocks is not None and blocks.any():
        rows.append(blocks); lo.append(0); hi.append(max_blocks)
    res = milp(c=obj, constraints=LinearConstraint(np.vstack(rows), lo, hi), bounds=Bounds(lb, ub),
               integrality=integrality)
    if not res.success:
        return {"allocations": [], "spent_usd": 0.0, "unallocated_usd": round(float(budget), 2),
                "status": f"solver: {res.message}"}
    out = []
    for c, v in zip(cands, res.x):
        usd = round(c.block_price_usd * round(v), 2) if c.is_block else round(float(v), 2)
        if usd > 1e-6:
            out.append({"ad_id": c.ad_id, "scope_id": c.scope_id, "allocation_usd": int(usd) if float(usd).is_integer() else usd,
                        "kind": "block" if c.is_block else "flex"})
    spent = round(sum(a["allocation_usd"] for a in out), 2)
    return {"allocations": out, "spent_usd": spent, "unallocated_usd": round(float(budget) - spent, 2), "status": "optimal"}
