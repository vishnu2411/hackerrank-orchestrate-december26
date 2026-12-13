"""Phase 2 step 1: temporal firewall, trap flags, pre-computed metrics, decision cache."""
import pytest

from agent.cache import DecisionCache, fingerprint
from agent.data import DataStore
from agent.dossier import build_dossier, firewall_audit
from agent.media.lookup import MediaLookup
from eval.splits import load_split
from tests.synthetic import cases
from tests.synthetic.world import World


def _dossier(tmp_path, builder):
    w = World(tmp_path)
    req, _ = builder(w)
    ds = DataStore(w.build())
    return build_dossier(ds, req, MediaLookup(ds, w.dir.parent / "media_index.json"))


def _metric(d, delivery_id):
    return next(m for m in d["metrics"] if m["delivery_id"] == delivery_id)


def _outcome_rows(d, delivery_id):
    return [o for o in d["outcome_reports"] if o["delivery_id"] == delivery_id]


@pytest.fixture(scope="module")
def real():
    return DataStore()


# ------------------------------------------------------------- firewall --
def test_firewall_on_every_dev_case(real):
    reqs = {r["case_id"]: r for r in real.sample_requests}
    for cid in load_split("dev"):
        r = reqs[cid]
        d = build_dossier(real, r)
        for sec in ("outcome_reports", "secondary_reports", "ad_limits", "ab_tests", "video_segments"):
            assert all(row["reported_on"] <= r["as_of"] for row in d[sec]), (cid, sec)
        assert all(row["delivery_date"] <= r["as_of"] for row in d["deliveries"])


def test_case_01_hides_the_late_seattle_report(real):
    r = next(x for x in real.sample_requests if x["case_id"] == "case_01")
    d = build_dossier(real, r)
    assert firewall_audit(real, r)["secondary_reports"] == 1
    m = _metric(d, "delivery_04")
    assert (m["secondary_status"], m["secondary_rate_pct"]) == ("pending", None)
    assert (_metric(d, "delivery_01")["cost_per_outcome"], _metric(d, "delivery_01")["secondary_rate_pct"]) == (6.0, 12.0)
    assert _metric(d, "delivery_01")["secondary_meets_limit"] is False


def test_signed_review_after_cutoff_never_reaches_dossier(tmp_path):
    d = _dossier(tmp_path, cases.signed_review_after_cutoff_ignored)
    assert [o["count"] for o in _outcome_rows(d, "delivery_9201")] == [228]
    assert _metric(d, "delivery_9201")["cost_per_outcome"] == 4.39


# ----------------------------------------------------------------- flags --
def test_signed_review_overrides_snapshot(tmp_path):
    d = _dossier(tmp_path, cases.signed_review_overrides_snapshot)
    rows = _outcome_rows(d, "delivery_9201")
    assert all(o["delivery_has_multiple_outcome_rows"] for o in rows)
    latest = [o for o in rows if o["is_latest_for_delivery"]]
    assert len(latest) == 1 and latest[0]["count"] == 108 and "signed_review" in latest[0]["flags"]
    assert _metric(d, "delivery_9201")["cost_per_outcome"] == 9.26
    assert _metric(d, "delivery_9202")["cost_per_outcome"] == 6.67


def test_pending_past_cutoff(tmp_path):
    d = _dossier(tmp_path, cases.pending_primary_future_settlement)
    (row,) = _outcome_rows(d, "delivery_9201")
    assert row["is_pending_past_cutoff"] and not row["is_overdue_pending"]
    m = _metric(d, "delivery_9201")
    assert (m["outcome_status"], m["cost_per_outcome"], m["outcome_settles_on"]) == ("pending", None, "2026-03-25")


def test_pending_then_settled_is_confirmed(tmp_path):
    d = _dossier(tmp_path, cases.pending_then_settled_before_cutoff)
    assert (_metric(d, "delivery_9201")["outcome_status"], _metric(d, "delivery_9201")["cost_per_outcome"]) == ("confirmed", 5.0)


def test_lone_pending_row_stays_pending(tmp_path):
    d = _dossier(tmp_path, cases.lone_pending_row_past_settlement)
    (row,) = _outcome_rows(d, "delivery_9201")
    assert row["is_overdue_pending"] and not row["is_pending_past_cutoff"]
    assert _metric(d, "delivery_9201")["outcome_status"] == "pending"


def test_funnel_only_delivery_is_unavailable(tmp_path):
    d = _dossier(tmp_path, cases.funnel_only_delivery)
    m = _metric(d, "delivery_9201")
    assert (m["outcome_status"], m["cost_per_outcome"], m["outcome_report_id"]) == ("unavailable", None, None)


def test_partial_export_flagged_and_not_an_outcome(tmp_path):
    d = _dossier(tmp_path, cases.partial_day_export_engagement)
    rows = _outcome_rows(d, "delivery_9201")
    assert all("partial_export" in o["flags"] or "dashboard_rate_part" in o["flags"] for o in rows)
    assert not any(o["is_success_event"] for o in rows)
    assert _metric(d, "delivery_9201")["outcome_status"] == "unavailable"


def test_planning_deck_count_ignored(tmp_path):
    d = _dossier(tmp_path, cases.planning_deck_attribution)
    deck = [o for o in _outcome_rows(d, "delivery_9201") if "planning_deck" in o["flags"]]
    assert deck and not deck[0]["is_success_event"]
    assert (_metric(d, "delivery_9201")["outcomes"], _metric(d, "delivery_9201")["cost_per_outcome"]) == (88, 11.88)


def test_dashboard_placeholder_and_zero_outcomes(tmp_path):
    d = _dossier(tmp_path, cases.dashboard_placeholder)
    rows = _outcome_rows(d, "delivery_9201")
    assert any("dashboard_placeholder" in o["flags"] and not o["is_success_event"] for o in rows)
    m = _metric(d, "delivery_9201")
    assert (m["outcomes"], m["cost_per_outcome"], m["cost_per_outcome_status"]) == (0, None, "unavailable")


def test_block_limits_flagged(tmp_path):
    d = _dossier(tmp_path, cases.block_best_projection)
    assert all("block_booking" in lim["flags"] for lim in d["ad_limits"])


def test_visual_clearance_flag_and_manifest(tmp_path):
    d = _dossier(tmp_path, cases.visual_trafficking_clearance)
    assert all("visual_clearance" in lim["flags"] for lim in d["ad_limits"])
    texts = [t["text"] for t in d["creative_manifests"]["ad_9201"][0]["on_screen_text"]]
    assert "Spend by team" in texts


def test_real_day_zero_and_effective_after_cutoff(real):
    reqs = {r["case_id"]: r for r in real.requests}
    lim = real.one("SELECT l.*, s.case_id FROM ad_limits l JOIN case_scopes s USING (scope_id) "
                   "WHERE limit_id = 'ad-limit_10'")
    d = build_dossier(real, reqs[lim["case_id"]])
    row = next(x for x in d["ad_limits"] if x["limit_id"] == "ad-limit_10")
    assert {"day_zero_schedule", "test_terms", "signed"} <= set(row["flags"])


def test_peer_and_ineligible_placements(real):
    reqs = {r["case_id"]: r for r in real.sample_requests}
    d = build_dossier(real, reqs["case_01"])
    peer = [m for m in d["metrics"] if m["is_peer_benchmark"]]
    assert peer and not any(m["is_eligible_placement"] for m in peer)
    d2 = build_dossier(real, reqs["case_02"])
    inel = [p for p in d2["placements"] if p["scope_eligible"] == 0]
    assert inel and not any(p["is_eligible"] for p in inel)


def test_ab_pooling_vs_leakage(real):
    seen = {}
    for r in real.requests:
        for c in build_dossier(real, r)["comparisons"]:
            seen[c["comparison_id"]] = c
        if {"ab-test_107", "ab-test_219"} <= seen.keys():
            break
    assert seen["ab-test_107"]["pooling_allowed"] and not seen["ab-test_107"]["has_leakage"]
    assert seen["ab-test_219"]["has_leakage"] and not seen["ab-test_219"]["pooling_allowed"]


def test_net_value_precomputed(real):
    r = next(x for x in real.sample_requests if x["case_id"] == "case_12")
    d = build_dossier(real, r)
    m = next(m for m in d["metrics"] if m["ad_id"] == "ad_53" and m["scope_id"] == "scope_46")
    assert (m["net_value_usd"], m["net_per_dollar"]) == (343.0, 4.7)  # 16*26 - 73; 343/73


# ----------------------------------------------------------------- cache --
def test_cache_hit_skips_compute(tmp_path, real):
    r = next(x for x in real.sample_requests if x["case_id"] == "case_01")
    d = build_dossier(real, r)
    cache = DecisionCache(tmp_path / "c.sqlite")
    calls = []
    compute = lambda dz: calls.append(1) or {"case_id": dz["request"]["case_id"], "allocations": []}
    first, hit1 = cache.get_or_compute(d, "p1", "m1", compute, verify=lambda x: True)
    second, hit2 = cache.get_or_compute(build_dossier(real, r), "p1", "m1", compute, verify=lambda x: True)
    assert (hit1, hit2, len(calls), first == second) == (False, True, 1, True)
    assert fingerprint(d, "p2", "m1") != fingerprint(d, "p1", "m1") != fingerprint(d, "p1", "m2")


def test_unverified_decision_is_not_served(tmp_path, real):
    r = next(x for x in real.sample_requests if x["case_id"] == "case_02")
    d = build_dossier(real, r)
    cache = DecisionCache(tmp_path / "c.sqlite")
    calls = []
    compute = lambda dz: calls.append(1) or {"bad": True}
    cache.get_or_compute(d, "p1", "m1", compute, verify=lambda x: False)
    cache.get_or_compute(d, "p1", "m1", compute, verify=lambda x: False)
    assert len(calls) == 2
