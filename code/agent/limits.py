"""Which ad-limit row is in force, and what a signed finance row says a unit is worth.

Shared by the dossier, the rules engine and the verification gate so all
three apply the same rule.
"""
from __future__ import annotations

import re

INVALID_LIMIT_FLAGS = {"provisional", "superseded", "future_window", "not_approved"}
# Explicit decoy wording (also caught by the flags above): never resolves a value.
DECOY_FINANCE = re.compile(r"not approved for the current booking|next-cycle finance revision", re.I)
CONTRIBUTION = re.compile(r"contribution is \$(\d[\d,]*(?:\.\d+)?) per qualifying", re.I)
BEFORE_INCENTIVE = re.compile(r"before the per-order incentive|before incentive", re.I)


def select_limit(rows: list[dict], as_of: str) -> tuple[dict | None, str]:
    """Latest usable limit row by as_of: reported and effective by as_of, and not
    provisional/superseded/future-window/not-approved (explicit decoy wording too)."""
    if not rows:
        return None, "no ad limit"
    ok = [r for r in rows if not set(r["flags"]) & INVALID_LIMIT_FLAGS and r["effective_on"] <= as_of
          and r["reported_on"] <= as_of and not DECOY_FINANCE.search(r.get("reason") or "")]
    if not ok:
        return None, "only provisional, superseded, unapproved or future limits"
    ok.sort(key=lambda r: (r["reported_on"], r["effective_on"], r["limit_id"]))
    return ok[-1], "latest signed/current limit"


def finance_contribution(row: dict | None) -> dict | None:
    """Per-qualifying-outcome contribution stated by a signed finance row."""
    if not row or "finance_terms" not in row.get("flags", []):
        return None
    m = CONTRIBUTION.search(row.get("reason") or "")
    if not m:
        return None
    return {"value_usd": float(m.group(1).replace(",", "")), "source_id": row["limit_id"], "source": "signed_limit",
            "before_incentive": bool(BEFORE_INCENTIVE.search(row["reason"]))}


# Request prose: "The signed contribution terms published and effective on 2026-12-15 are
# $22 per qualifying unit for ad_09 and $25 for ad_11."
_Q_TERMS = re.compile(r"contribution terms[^.]*?effective on (\d{4}-\d{2}-\d{2})([^.]*(?:\.\d+[^.]*)*)\.", re.I)
_Q_PAIR = re.compile(r"\$(\d[\d,]*(?:\.\d+)?)(?: per qualifying \w+)? for (ad_\d+)")
_Q_INCENTIVE = re.compile(r"\$(\d[\d,]*(?:\.\d+)?) (?:per[- ]order |per[- ]unit )?incentive|incentive (?:of|is) \$(\d[\d,]*(?:\.\d+)?)", re.I)


def question_contributions(question: str, as_of: str, case_id: str) -> dict[str, dict]:
    """ad_id -> contribution from the request text, only if the terms are effective by as_of."""
    out = {}
    for m in _Q_TERMS.finditer(question or ""):
        if m.group(1) > as_of:
            continue
        for v, ad in _Q_PAIR.findall(m.group(0)):
            out[ad] = {"value_usd": float(v.replace(",", "")), "source_id": case_id, "source": "request_text",
                       "effective_on": m.group(1), "before_incentive": True}
    return out


def question_incentive(question: str) -> float | None:
    m = _Q_INCENTIVE.search(question or "")
    if not m:
        return None
    return float((m.group(1) or m.group(2)).replace(",", ""))
