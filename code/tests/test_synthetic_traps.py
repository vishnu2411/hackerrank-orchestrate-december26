"""Synthetic distribution-shift traps with exact expected answers.

Fixture checks run now. Engine checks skip until ``agent.engine`` exists;
it must provide:

    plan_case(ds: DataStore, request: dict, media: MediaLookup | None) -> dict
        keys are the output.csv columns; *_json values are Python lists
    parse_test_terms(reason: str, as_of: str) -> list[dict]   one dict per slot, keys as in cases._slot
    test_feasibility(slot: dict, available_usd: float, result_needed_by: str | None) -> dict

Block bookings are ranked on floor(price / historical spend * outcomes), whole
outcomes only; on a tie the cheaper block wins.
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


def _expected(t, available_usd, needed_by):
    days = math.ceil(t["required_per_arm"] / t["assigned_per_arm_per_day"])
    end = date.fromisoformat(t["start_date"]) + timedelta(days=days + t["review_days"])
    cost = t["total_cost_usd"] if t["total_cost_usd"] is not None else 2 * t["media_per_arm_usd"] + t["setup_fee_usd"]
    enough = t["available_per_arm"] >= t["required_per_arm"]
    fb, fd = cost <= available_usd, end.isoformat() <= needed_by
    return dict(delivery_days=days, result_date=end.isoformat(), estimated_cost_usd=cost, enough_audience=enough,
                fits_budget=fb, fits_deadline=fd, feasible=enough and fb and fd)


@pytest.mark.parametrize("s", cases.SCHEDULES, ids=lambda s: s["name"])
def test_schedule_expectation_is_consistent(s):
    for terms, result in s["slots"]:
        assert _expected(terms, s["available_usd"], s["result_needed_by"]) == result


def test_audience_trap_is_covered():
    assert any(not r["enough_audience"] and r["fits_budget"] and r["fits_deadline"]
               for s in cases.SCHEDULES for _, r in s["slots"])


def test_block_tie_needs_flooring():
    t = cases.block_floor_tie_cheaper_wins.__doc__
    assert 131 * 40 / 377 > 100 * 40 / 300 and math.floor(131 * 40 / 377) == math.floor(100 * 40 / 300), t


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
    assert engine.parse_test_terms(s["reason"], s["as_of"]) == [t for t, _ in s["slots"]]


@pytest.mark.parametrize("s", cases.SCHEDULES, ids=lambda s: s["name"])
def test_engine_test_feasibility(s):
    engine = _engine()
    for terms, result in s["slots"]:
        got = engine.test_feasibility(terms, s["available_usd"], s["result_needed_by"])
        for k, v in result.items():
            assert got[k] == v, (terms["name"], k)
