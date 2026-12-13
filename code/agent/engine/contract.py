"""Pydantic v2 contract for one output.csv row, and a strict JSON-schema converter.

``OutputPlan`` mirrors dataset/output_json.md: every column, required nested
fields, closed status vocabularies, and the optional extras the guide allows
(spend and counts behind a metric, test cost/feasibility, sample sizes).
Anything else is rejected (extra="forbid").

``strict_json_schema(model)`` turns a pydantic model into the subset that
OpenRouter / OpenAI "strict" structured outputs accept: every property listed
in ``required``, ``additionalProperties: false`` everywhere, optionals as
``anyOf [T, null]``, no defaults or unsupported keywords, $defs inlined.
"""
from __future__ import annotations

import copy
from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

Status = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]
Num = Union[int, float]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ScopeRef(_Strict):
    scope_id: str


class Allocation(_Strict):
    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: Num = Field(gt=0)


class Primary(_Strict):
    name: str
    value: Optional[Num]
    unit: str
    status: Status


class Secondary(_Strict):
    name: str
    value: Optional[Num]
    unit: str
    status: Status
    operator: Literal["<=", ">="]
    limit: Num
    meets_limit: Optional[bool]
    numerator: Optional[int] = None
    denominator: Optional[int] = None


class DecisionMetric(_Strict):
    ad_variant_id: str
    scope: ScopeRef
    primary: Primary
    secondary: Secondary
    spend_usd: Optional[Num] = None
    qualifying_outcomes: Optional[int] = None

    @model_validator(mode="after")
    def _verdict_matches_status(self):
        if self.secondary.status != "confirmed" and self.secondary.meets_limit is not None and self.secondary.value is None:
            raise ValueError("meets_limit must be null when the secondary value is not established")
        return self


class CreativeRecommendation(_Strict):
    ad_variant_id: Optional[str]
    element: str
    proposed_change: str
    reference: Optional[str] = None
    source_id: Optional[str] = None
    reason: Optional[str] = None


class _Comparison(_Strict):
    arms: list[str] = Field(min_length=2)
    varied: list[str]
    held_fixed: list[str]
    estimated_cost_usd: Optional[Num] = None
    available_for_test_usd: Optional[Num] = None
    fits_budget: Optional[bool] = None
    fits_deadline: Optional[bool] = None
    sample_size_per_arm: Optional[int] = None
    result_date: Optional[str] = None
    slots: Optional[list[dict]] = None


class AnalyzedComparison(_Comparison):
    status: Literal["analyzed"]
    comparison_id: str
    finding: str


class ProposedComparison(_Comparison):
    status: Literal["proposed"]
    comparison_id: None
    decision_rule: str


Comparison = Annotated[Union[AnalyzedComparison, ProposedComparison], Field(discriminator="status")]


class EvidenceRef(_Strict):
    source_id: str
    detail: str


class OutputPlan(_Strict):
    case_id: str
    allocations_json: list[Allocation]
    unallocated_budget_usd: Num = Field(ge=0)
    decision_metrics_json: list[DecisionMetric]
    creative_recommendations_json: list[CreativeRecommendation]
    comparisons_json: list[Comparison]
    evidence_refs_json: list[EvidenceRef]
    rationale: str = Field(min_length=1)


def validate_plan(plan: dict) -> OutputPlan:
    """Raise pydantic.ValidationError if the row breaks the contract."""
    return OutputPlan.model_validate({k: v for k, v in plan.items() if not k.startswith("_")})


# ----------------------------------------------------------- strict schema --
_DROP = {"default", "title", "examples", "minLength", "maxLength", "minimum", "maximum", "exclusiveMinimum",
         "exclusiveMaximum", "minItems", "maxItems", "pattern", "format", "discriminator"}


def strict_json_schema(model: type[BaseModel]) -> dict:
    root = copy.deepcopy(model.model_json_schema())
    defs = root.pop("$defs", {})

    def walk(node):
        if isinstance(node, list):
            return [walk(n) for n in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            return walk(copy.deepcopy(defs[node["$ref"].split("/")[-1]]))
        out = {k: walk(v) for k, v in node.items() if k not in _DROP}
        if out.get("type") == "object" or "properties" in out:
            props = out.get("properties", {})
            out["type"] = "object"
            out["required"] = list(props)
            out["additionalProperties"] = False
        if "oneOf" in out:
            out["anyOf"] = out.pop("oneOf")
        return out

    return walk(root)


def response_format(model: type[BaseModel], name: str) -> dict:
    return {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": strict_json_schema(model)}}
