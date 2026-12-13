"""Synthetic distribution-shift traps with exact expected answers.

Fixture checks run now. Engine checks skip until ``agent.engine`` exists;
it must provide:

    plan_case(ds: DataStore, request: dict, media: MediaLookup | None) -> dict
        keys are the output.csv columns; *_json values are Python lists
    parse_test_terms(reason: str, as_of: str) -> dict      (keys as in SCHEDULES[i]["terms"])
    test_feasibility(terms: dict, available_usd: float, result_needed_by: str | None) -> dict
"""
import math
from datetime import date, timedelta

import pytest

from tests.synthetic import cases
from tests.synthetic.world import World

TRAPS = {f.__name__: f for f in cases.ALL}


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def _engine():
    return pytest.importorskip("agent.engine", reason="decision engine not built yet (phase 2)")


# ---------------------------------------------------------------- fixtures --
@pytest.mark.parametrize("name", TRAPS)
def test_fixture_is_valid(name, world):
    req, exp = TRAPS[name](world)  # inserts run the real CHECK constraints
    world.build()
    total = sum(usd for *_, usd in exp["allocations"])
    assert total <= req["budget_usd"]
    assert exp["unallocated"] == pytest.approx(req["budget_usd"] - total)


@pytest.mark.parametrize("s", cases.SCHEDULES, ids=lambda s: s["name"])
def test_schedule_expectation_is_consistent(s):
    t, r = s["terms"], s["result"]
    days = math.ceil(t["required_per_arm"] / t["assigned_per_arm_per_day"])
    end = date.fromisoformat(t["start_date"]) + timedelta(days=days + t["review_days"])
    cost = 2 * t["media_per_arm_usd"] + t["setup_fee_usd"]
    assert (days, end.isoformat(), cost) == (r["delivery_days"], r["result_date"], r["estimated_cost_usd"])
    assert r["fits_budget"] == (cost <= s["available_usd"])
    assert r["fits_deadline"] == (end.isoformat() <= s["result_needed_by"])


# ------------------------------------------------------------------ engine --
@pytest.mark.parametrize("name", TRAPS)
def test_engine_answers_trap(name, world):
    engine = _engine()
    from agent.data import DataStore
    from agent.media.lookup import MediaLookup

    req, exp = TRAPS[name](world)
    ds = DataStore(world.build())
    plan = engine.plan_case(ds, req, MediaLookup(ds, world.dir.parent / "media_index.json"))

    got = {(a["ad_variant_id"], a["scope"]["scope_id"], round(a["allocation_usd"], 2))
           for a in plan["allocations_json"]}
    assert got == exp["allocations"]
    assert plan["unallocated_budget_usd"] == pytest.approx(exp["unallocated"])

    by_key = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in plan["decision_metrics_json"]}
    for key, want in exp.get("metrics", {}).items():
        assert key in by_key, f"no decision metric for {key}"
        prim = by_key[key]["primary"]
        assert prim["status"] == want["status"]
        if want["value"] is None:
            assert prim["value"] is None
        else:
            assert prim["value"] == pytest.approx(want["value"], abs=0.01)
    for key, n in exp.get("projected", {}).items():
        prim = by_key[key]["primary"]
        assert (prim["status"], prim["value"]) == ("projected", n)


@pytest.mark.parametrize("s", cases.SCHEDULES, ids=lambda s: s["name"])
def test_engine_parses_day_zero_schedule(s):
    engine = _engine()
    assert engine.parse_test_terms(s["reason"], s["as_of"]) == s["terms"]


@pytest.mark.parametrize("s", cases.SCHEDULES, ids=lambda s: s["name"])
def test_engine_test_feasibility(s):
    engine = _engine()
    got = engine.test_feasibility(s["terms"], s["available_usd"], s["result_needed_by"])
    for k, v in s["result"].items():
        assert got[k] == v, k
