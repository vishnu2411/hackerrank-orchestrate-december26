"""Guardrail tolerance with exact integer arithmetic (Fraction, floor/ceil)."""
from __future__ import annotations

import math
from fractions import Fraction


def _frac(x) -> Fraction:
    return Fraction(str(x))


def _int(x) -> int:
    """Counts may arrive as floats from SQLite/pandas (23.0); they must be whole numbers."""
    f = Fraction(str(x))
    if f.denominator != 1:
        raise ValueError(f"count {x!r} is not a whole number")
    return int(f)


def tolerance(denominator: int, limit_pct: float, operator: str) -> dict:
    """For ``<=`` (a ceiling on a defect rate): the most defects the reviewed
    cohort can hold. For ``>=`` (a floor on a success rate): the fewest
    successes it needs. Boundary rates are exact percentages at that count."""
    denominator = _int(denominator)
    if denominator <= 0:
        return {"denominator": denominator, "status": "unavailable"}
    bound = _frac(limit_pct) * denominator / 100
    if operator == "<=":
        n = math.floor(bound)
        nxt = n + 1
        return {"denominator": denominator, "operator": "<=", "limit_pct": float(limit_pct),
                "max_defects": n, "rate_at_max_pct": round(float(Fraction(n * 100, denominator)), 2),
                "first_failing_count": nxt if nxt <= denominator else None,
                "first_failing_rate_pct": round(float(Fraction(nxt * 100, denominator)), 2) if nxt <= denominator else None}
    if operator == ">=":
        n = math.ceil(bound)
        return {"denominator": denominator, "operator": ">=", "limit_pct": float(limit_pct),
                "min_successes": n, "rate_at_min_pct": round(float(Fraction(n * 100, denominator)), 2),
                "achievable": n <= denominator,
                "last_failing_count": n - 1 if n > 0 else None}
    raise ValueError(f"unknown operator {operator!r}")


def headroom(numerator: int, denominator: int, limit_pct: float, operator: str) -> dict:
    """How far an observed count is from the limit, in whole events and percentage points."""
    numerator, denominator = _int(numerator), _int(denominator)
    t = tolerance(denominator, limit_pct, operator)
    if t.get("status") == "unavailable":
        return t
    rate = Fraction(numerator * 100, denominator)
    gap_pp = round(float(rate - _frac(limit_pct)), 2)
    if operator == "<=":
        return {**t, "observed": numerator, "observed_rate_pct": round(float(rate), 2), "gap_pp": gap_pp,
                "meets_limit": numerator <= t["max_defects"], "spare_defects": t["max_defects"] - numerator}
    return {**t, "observed": numerator, "observed_rate_pct": round(float(rate), 2), "gap_pp": gap_pp,
            "meets_limit": numerator >= t["min_successes"], "shortfall": max(0, t["min_successes"] - numerator)}
