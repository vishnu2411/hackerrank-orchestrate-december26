"""Per-ad contribution for net_value requests whose outcome_value_usd is blank.

Order: request column -> active signed finance limit -> request prose effective by as_of.
Next-cycle / not-approved finance revisions never resolve a value; the incentive is
subtracted from contributions stated "before the per-order incentive"; a signed
"full $X booking" is an indivisible block.
"""
import pytest

from agent.data import DataStore
from agent.dossier import build_dossier
from agent.engine import plan_case
from agent.engine.gate import audit_plan
from agent.flags import LIMIT_REASON, tag
from agent.limits import finance_contribution, question_contributions, select_limit

SIGNED = ("Signed account finance terms for this full $135 booking. Contribution is $9.20 per qualifying order, "
          "after merchandise and fulfillment costs and before the per-order incentive. Use these terms for this reservation only.")
DECOY = "Next-cycle finance revision: contribution $11.45 before incentive. Not approved for the current booking."


def _row(lid, reason, eff="2026-07-23", rep="2026-07-23"):
    return {"limit_id": lid, "reason": reason, "flags": tag(reason, LIMIT_REASON), "effective_on": eff,
            "reported_on": rep, "max_spend_usd": 135.0}


def test_decoy_revision_never_wins_even_when_latest_and_effective():
    rows = [_row("ad-limit_1", SIGNED), _row("ad-limit_2", DECOY, eff="2026-07-24", rep="2026-07-24")]
    lim, _ = select_limit(rows, "2026-07-30")
    assert lim["limit_id"] == "ad-limit_1"
    c = finance_contribution(lim)
    assert c == {"value_usd": 9.2, "source_id": "ad-limit_1", "source": "signed_limit", "before_incentive": True}


def test_full_booking_is_a_block():
    assert "block_booking" in tag(SIGNED, LIMIT_REASON)
    assert "not_approved" in tag(DECOY, LIMIT_REASON)


def test_question_terms_parsed_only_when_effective():
    q = ("The signed contribution terms published and effective on 2026-12-15 are $22 per qualifying unit "
         "for ad_09 and $25 for ad_11. These amounts already reflect returns.")
    got = question_contributions(q, "2026-12-16", "case_x")
    assert {a: c["value_usd"] for a, c in got.items()} == {"ad_09": 22.0, "ad_11": 25.0}
    assert all(c["source_id"] == "case_x" for c in got.values())
    assert question_contributions(q, "2026-12-14", "case_x") == {}


@pytest.fixture(scope="module")
def ds():
    return DataStore()


def _plan(ds, cid):
    r = next(x for x in ds.requests if x["case_id"] == cid)
    d = build_dossier(ds, r)
    return d, plan_case(ds, r, dossier=d)


def test_higher_contribution_beats_more_outcomes_case_59(ds):
    # ad_102 projects 28 orders vs 21 for ad_101, but $9.20 - $0.55 beats $6.30 - $0.55.
    d, p = _plan(ds, "case_59")
    assert [(a["ad_variant_id"], a["allocation_usd"]) for a in p["allocations_json"]] == [("ad_101", 135)]
    m = {x["ad_variant_id"]: x["primary"] for x in p["decision_metrics_json"] if x["scope"]["scope_id"] == "scope_340"}
    assert m["ad_101"] == {"name": "net_value", "value": 46.65, "unit": "USD", "status": "projected"}  # 21*(9.20-0.55)-135
    assert any(e["source_id"] == "ad-limit_737" and "$9.2" in e["detail"] for e in p["evidence_refs_json"])
    assert audit_plan(p, d).passed


def test_no_positive_booking_holds_budget_case_470(ds):
    d, p = _plan(ds, "case_470")
    assert p["allocations_json"] == [] and p["unallocated_budget_usd"] == 135
    assert audit_plan(p, d).passed


def test_question_text_values_case_532(ds):
    d, p = _plan(ds, "case_532")
    assert {c["source"] for c in d["contributions"]} == {"request_text"}
    assert len(p["allocations_json"]) == 1 and audit_plan(p, d).passed
    assert "signed contribution $18 for ad_09, $25 for ad_11" in p["evidence_refs_json"][0]["detail"]


def test_all_sixteen_cases_now_pass_the_gate_unrepaired(ds):
    for r in ds.requests:
        if r["objective"] == "net_value" and not r["outcome_value_usd"]:
            d = build_dossier(ds, r)
            assert d["contributions"], r["case_id"]
            assert audit_plan(plan_case(ds, r, dossier=d), d).passed, r["case_id"]
