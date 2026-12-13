"""What interpretation (rules or model) decides. Numbers never come from here:
the model only picks records and writes prose; math procedures do the rest."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class _B(BaseModel):
    model_config = ConfigDict(extra="ignore")


class PlacementRuling(_B):
    ad_id: str
    scope_id: str
    include: bool = Field(description="May this ad get money in this scope today?")
    binding_limit_id: Optional[str] = Field(None, description="The ad_limits row that governs spend now; null if none applies.")
    clearance: Literal["cleared", "not_cleared", "not_required", "unknown"] = "not_required"
    exclude_basis: Optional[Literal["limit_row", "excluded_by_request", "clearance_failed"]] = Field(
        None, description="Required when include=false on a placement the defaults include: a limit row forbids "
                          "spend, the brief/question rules out this market or ad by name, or a required clearance fails.")
    reason: str = ""


class AnalyzedComparison(_B):
    comparison_id: str
    varied: list[str] = Field(default_factory=list)
    held_fixed: list[str] = Field(default_factory=list)
    confounded: bool = Field(False, description="More than one element changed, so no single element gets credit.")
    finding_note: str = Field("", description="Prose only; the arm numbers are added by code.")


class ProposedTest(_B):
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    decision_rule: str
    ad_variant_id: Optional[str] = None
    test_limit_id: Optional[str] = Field(None, description="ad_limits row with the test slot terms, if any.")
    result_needed_by: Optional[str] = Field(None, description="YYYY-MM-DD if the request gives a date for the result.")


class CreativeRecommendation(_B):
    ad_variant_id: Optional[str] = None
    element: str
    proposed_change: str
    reference: Optional[str] = None
    source_id: Optional[str] = None
    reason: Optional[str] = None


class EvidenceNote(_B):
    source_id: str
    detail: str


class Interpretation(_B):
    placements: list[PlacementRuling] = Field(default_factory=list)
    max_blocks: Optional[int] = Field(1, description="How many indivisible blocks may be booked (usually 1).")
    analyzed_comparisons: list[AnalyzedComparison] = Field(default_factory=list)
    proposed_tests: list[ProposedTest] = Field(default_factory=list)
    creative_recommendations: list[CreativeRecommendation] = Field(default_factory=list)
    guardrail_tolerance_for: list[str] = Field(default_factory=list, description="delivery_ids whose tolerance the question asks about")
    evidence_notes: list[EvidenceNote] = Field(default_factory=list)
    rationale: str = Field("", description="2-3 plain sentences, ~170 chars (max 250): decision first, then the deciding number from the dossier.")
