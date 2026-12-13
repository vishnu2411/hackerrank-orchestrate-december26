"""Phase 3 step 2: model interpretation is validated and merged; math stays in code."""
import json

import pytest

from agent.data import DataStore
from agent.dossier import build_dossier
from agent.engine import plan_case
from agent.engine.guardrail import headroom, tolerance
from agent.engine.interpret_llm import DEFAULT_MODELS, LLMInterpreter
from agent.engine.verify import verify_plan
from agent.llm.gateway import OpenRouterGateway
from tests.openrouter_mock import FakeClock, MockOpenRouter


@pytest.fixture(scope="module")
def ds():
    return DataStore()


def _req(ds, cid):
    return next(r for r in ds.sample_requests if r["case_id"] == cid)


def _interp(ds, tmp_path, script):
    mock = MockOpenRouter(limit=1000)
    mock.script = list(script)
    clock = FakeClock()
    gw = OpenRouterGateway(DEFAULT_MODELS, api_key="k", base_url="https://openrouter.test/api/v1", http=mock.client(),
                           sleep=clock.sleep, clock=clock, state_path=tmp_path / "s.sqlite", usage_log=None)
    return LLMInterpreter(ds, gateway=gw), mock


def test_model_cannot_unlock_a_hard_gate(ds, tmp_path):
    # case_01: ad_13 in Boston fails the uninstall limit; the model tries to fund it anyway.
    li, mock = _interp(ds, tmp_path, [{"placements": [
        {"ad_id": "ad_13", "scope_id": "scope_110", "include": True, "reason": "cheapest"}], "rationale": "x"}])
    plan = plan_case(ds, _req(ds, "case_01"), interpreter=li)
    funded = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in plan["allocations_json"]}
    assert ("ad_13", "scope_110") not in funded
    assert plan["unallocated_budget_usd"] == 15 and len(mock.chat_calls) == 1


def test_model_can_exclude_and_adds_prose(ds, tmp_path):
    li, _ = _interp(ds, tmp_path, [{"placements": [
        {"ad_id": "ad_13", "scope_id": "scope_29", "include": False, "exclude_basis": "excluded_by_request",
         "reason": "brief excludes Seattle"}],
        "creative_recommendations": [{"ad_variant_id": "ad_13", "element": "video opening",
                                      "proposed_change": "Open with the phone shot.", "reference": "00:03-00:04",
                                      "source_id": "video-segment_02"}],
        "evidence_notes": [{"source_id": "video-segment_02", "detail": "phone shot"},
                           {"source_id": "made-up_99", "detail": "dropped"}],
        "rationale": "Boston text passes the uninstall limit."}])
    plan = plan_case(ds, _req(ds, "case_01"), interpreter=li)
    assert {a["ad_variant_id"] for a in plan["allocations_json"]} == {"ad_12"}
    assert plan["unallocated_budget_usd"] == 125
    assert plan["creative_recommendations_json"][0]["reference"] == "00:03-00:04"
    ids = [r["source_id"] for r in plan["evidence_refs_json"]]
    assert "video-segment_02" in ids and "made-up_99" not in ids
    assert "Boston text passes" in plan["rationale"]


def test_invalid_output_repaired_then_fallback(ds, tmp_path):
    # model 1: invalid x3 (two repair turns) -> the per-case budget of 3 requests is spent -> no model answer
    li, mock = _interp(ds, tmp_path, ["a", "b", "c", (400, "response_format not supported", {}), (400, "bad", {}),
                                      "x", "y", "z"])
    plan = plan_case(ds, _req(ds, "case_01"), interpreter=li)
    assert li.last_model is None and len(mock.chat_calls) == 3
    assert li.calls[-1]["error"] == "per-case request budget spent"
    assert plan["unallocated_budget_usd"] == 15


def test_strict_json_schema_requested_then_json_object_fallback(ds, tmp_path):
    li, mock = _interp(ds, tmp_path, [(400, "json_schema not supported by this provider", {}),
                                      {"rationale": "Boston text passes."}])
    plan = plan_case(ds, _req(ds, "case_01"), interpreter=li)
    first, second = mock.chat_calls
    rf = first["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["strict"] is True
    assert first["provider"] == {"require_parameters": True}
    schema = rf["json_schema"]["schema"]
    assert schema["additionalProperties"] is False and set(schema["required"]) == set(schema["properties"])
    assert second["response_format"] == {"type": "json_object"} and "provider" not in second
    last = li.calls[-1]
    assert (last["model"], last["ok"], last["mode"], last["output_tokens"]) == (DEFAULT_MODELS[0], True, "json_object", 50)
    assert "Boston text passes." in last["reply"]
    assert "Boston text passes." in plan["rationale"]


def test_every_plan_meets_output_contract(ds):
    from agent.engine.contract import validate_plan
    for r in ds.requests[::25] + ds.sample_requests:
        validate_plan(plan_case(ds, r))


def test_sample_rows_meet_output_contract(ds):
    from agent.engine.contract import validate_plan
    for o in ds.sample_outputs.values():
        row = {k: (json.loads(v) if k.endswith("_json") else v) for k, v in o.items()}
        row["unallocated_budget_usd"] = float(row["unallocated_budget_usd"])
        validate_plan(row)


def test_contract_rejects_bad_rows(ds):
    from pydantic import ValidationError

    from agent.engine.contract import validate_plan
    good = plan_case(ds, _req(ds, "case_01"))
    good.pop("_trace")
    for mutate in (lambda p: p["allocations_json"][0].pop("scope"),
                   lambda p: p["decision_metrics_json"][0]["primary"].update(status="settled"),
                   lambda p: p["comparisons_json"][0].update(status="analyzed", comparison_id=None),
                   lambda p: p.update(rationale=""),
                   lambda p: p["evidence_refs_json"][0].update(extra="x")):
        bad = json.loads(json.dumps(good))
        mutate(bad)
        with pytest.raises(ValidationError):
            validate_plan(bad)


def test_proposed_test_feasibility_from_real_limit(ds, tmp_path):
    r = next(x for x in ds.requests if x["case_id"] == "case_433")
    d = build_dossier(ds, r)
    lim = next(l for l in d["ad_limits"] if "day_zero_schedule" in l["flags"])
    li, _ = _interp(ds, tmp_path, [{"proposed_tests": [{
        "arms": ["current first line", "platform-lead first line"], "varied": ["first line"],
        "held_fixed": ["general PDF", "CTA", "US audience"], "decision_rule": "Switch if cost per download falls "
        "and failed deliveries stay at or below 8%.", "test_limit_id": lim["limit_id"], "result_needed_by": "2026-02-25"}]}])
    plan = plan_case(ds, r, interpreter=li, dossier=d)
    t = [c for c in plan["comparisons_json"] if c["status"] == "proposed"][0]
    acc = next(s for s in t["slots"] if s.get("name") == "Accelerated")
    assert (acc["result_date"], acc["enough_audience"], acc["feasible"]) == ("2026-02-25", True, True)
    assert t["estimated_cost_usd"] == 22 and t["fits_deadline"] is True
    assert t["available_for_test_usd"] == plan["unallocated_budget_usd"]
    assert not verify_plan(plan, d)


def test_tolerance_matches_case_03_question():
    # case_03: 4 late of 23 reviewed under a 6% ceiling -> at most 1 late order tolerable
    h = headroom(4, 23, 6, "<=")
    assert (h["max_defects"], h["meets_limit"], h["rate_at_max_pct"]) == (1, False, 4.35)
    assert tolerance(50, 92, ">=")["min_successes"] == 46


def test_all_rule_plans_verify(ds):
    # Every rules-only plan passes the five-point gate as built (no repair needed).
    from agent.engine.accept import gated_plan
    for r in ds.requests[:60]:
        d = build_dossier(ds, r)
        plan, audit = gated_plan(ds, r, dossier=d)
        assert verify_plan(plan, d) == [], r["case_id"]
        assert audit["accepted"] == "rules", r["case_id"]


def test_guardrail_accepts_whole_float_counts():
    assert headroom(23.0, 400.0, 6, "<=") == headroom(23, 400, 6, "<=")
    assert tolerance(400.0, 6, "<=")["max_defects"] == 24
    with pytest.raises(ValueError):
        headroom(2.5, 400, 6, "<=")
