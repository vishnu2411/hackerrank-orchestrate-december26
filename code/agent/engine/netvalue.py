"""Net contribution and booking priority, exact (Fraction) then rounded to cents."""
from __future__ import annotations

from fractions import Fraction


def net_value(outcomes: int, value_per_outcome: float, spend_usd: float, incentive_per_outcome: float = 0) -> dict:
    v, inc, spend = Fraction(str(value_per_outcome)), Fraction(str(incentive_per_outcome or 0)), Fraction(str(spend_usd))
    net = outcomes * (v - inc) - spend
    per = net / spend if spend else None
    return {"outcomes": outcomes, "contribution_per_outcome": float(v - inc), "gross_contribution": float(outcomes * (v - inc)),
            "spend_usd": float(spend), "net_value_usd": round(float(net), 2),
            "net_per_dollar": None if per is None else round(float(per), 2), "_exact_per_dollar": per}


def booking_order(rows: list[dict]) -> list[dict]:
    """Rows with outcomes/value/spend/incentive -> sorted by exact net per dollar (desc),
    ties broken by higher total net, then ad/scope id for determinism."""
    scored = []
    for r in rows:
        nv = net_value(r["outcomes"], r["value_per_outcome"], r["spend_usd"], r.get("incentive_per_outcome", 0))
        scored.append({**r, **{k: v for k, v in nv.items() if not k.startswith("_")}, "_key": nv["_exact_per_dollar"]})
    scored.sort(key=lambda r: (-(r["_key"] if r["_key"] is not None else Fraction(-10**9)), -r["net_value_usd"],
                               r.get("ad_id", ""), r.get("scope_id", "")))
    for i, r in enumerate(scored, 1):
        r.pop("_key")
        r["priority"] = i
    return scored
