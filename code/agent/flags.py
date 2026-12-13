"""Regex tags for the free-text fields, written from the real wording in dataset/.

Each tag is a (name, pattern) pair; ``tag(text, RULES)`` returns the sorted
names that match. Patterns are case-insensitive.
"""
from __future__ import annotations

import re

OUTCOME_DEFINITION = [
    ("signed_review", r"signed review replacing|replacing the cumulative snapshot"),
    ("reconciled_final", r"final unique qualifying outcomes after reconciliation"),
    ("qualification_open", r"qualification review still open"),
    ("dashboard_placeholder", r"dashboard placeholder|dashboard display"),
    ("planning_deck", r"planning deck|planning attribution"),
    ("partial_export", r"partial export|final day is (a )?partial|final day is incomplete|only the first \w+ hours"),
    ("dashboard_rate_part", r"(numerator|denominator) for the old dashboard|session denominator for this dashboard"),
]

LIMIT_REASON = [
    ("signed", r"\bsigned\b|current approved ceiling|placement approval for this variant"),
    ("provisional", r"provisional|preliminary|earlier provisional|rate-card renewal is still pending"),
    ("superseded", r"superseded|supersedes it|earlier provisional booking quote"),
    ("future_window", r"next booking proposal|next allocation window|next-cycle|after the next inventory check|"
                      r"different slot requirements after this report"),
    ("not_approved", r"not approved for the current booking|next-cycle finance revision"),
    ("block_booking", r"indivisible|full block price|no partial (placement|blocks?)|for this full \$[\d,.]+ booking"),
    ("day_zero_schedule", r"start date is day zero|compute the result date"),
    ("test_terms", r"per arm|each arm|setup|readout"),
    ("visual_clearance", r"\bartwork|must (show|see|be visible)|viewers (must|can) see|\bvisible\b|\blegible\b|"
                         r"footage that actually played|played portion|served window|media as served|"
                         r"\bcrop|render of|top \d+% of its height|uncropped|tile cannot"),
    ("finance_terms", r"contribution is \$|finance terms|finance revision"),
    ("local_capacity", r"availability is local|backup capacity"),
    ("zero_cap_reason", r"stopped taking|names the other market|excluded|cannot be used"),
]

AB_ASSIGNMENT = [
    ("pooling_ok", r"preassigned on the same roster, with disjoint subjects|one eligible assignment per subject|"
                   r"distinct eligible keys across the entire experiment|passed deduplication and no replacements joined"),
    ("randomized", r"at random|randomi[sz]ed|mutually exclusive arms"),
    ("leakage", r"automatic audience expansion|replenished .* from the general|never used the .*roster|"
                r"cannot clear .*overlap|already exposed|only households that responded|open prospecting|"
                r"paced to the .* after assignment|open countertop qr list|repeat shoppers from the assigned panel|"
                r"unlinked roster|cannot be joined back|no cross-list .* signed off"),
    ("verification_open", r"check for both treatment batches is still open|still open at the booking cutoff"),
    ("refill_delivery", r"refill delivery|refill block|second treatment"),
    ("separate_scope", r"scope recorded separately"),
]


def tag(text: str | None, rules: list[tuple[str, str]]) -> list[str]:
    if not isinstance(text, str) or not text:
        return []
    return sorted(name for name, pat in rules if re.search(pat, text, re.I))
