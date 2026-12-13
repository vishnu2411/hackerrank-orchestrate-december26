"""Phase 4 step 1: the five-point verification gate.

Each check is shown to (a) pass on real plans and the worked samples and
(b) catch a deliberately broken copy of a real plan.
"""
import copy
import json

import pytest

from agent.data import DataStore
from agent.dossier import build_dossier
from agent.engine import plan_case
from agent.engine.accept import gated_plan
from agent.engine.gate import IdIndex, audit_plan, repair_plan
from agent.engine.schema import EvidenceNote
from eval.splits import load_split


@pytest.fixture(scope="module")
def ds():
    return DataStore()


@pytest.fixture(scope="module")
def index(ds):
    return IdIndex(ds)


@pytest.fixture(scope="module")
def case01(ds):
    r = next(x for x in ds.sample_requests if x["case_id"] == "case_01")
    d = build_dossier(ds, r)
    return r, d, plan_case(ds, r, dossier=d)


def _fails(plan, d, index=None):
    rep = audit_plan(plan, d, index)
    return {c.check: c.failures for c in rep.checks if c.failures}


def test_worked_samples_and_dev_plans_pass(ds, index):
    reqs = {r["case_id"]: r for r in ds.sample_requests}
    for cid in load_split("dev"):
        d = build_dossier(ds, reqs[cid])
        want = {k: json.loads(v) if k.endswith("_json") else v for k, v in ds.sample_outputs[cid].items()}
        assert audit_plan(want, d, index).passed, cid
        assert audit_plan(plan_case(ds, reqs[cid], dossier=d), d, index).passed, cid


# ---------------------------------------------------------------- G1 budget --
def test_g1_budget_within_one_cent(case01):
    _, d, plan = case01
    p = copy.deepcopy(plan)
    p["unallocated_budget_usd"] = plan["unallocated_budget_usd"] + 0.01
    assert "G1" not in _fails(p, d)
    p["unallocated_budget_usd"] = plan["unallocated_budget_usd"] + 0.02
    assert "G1" in _fails(p, d)


# ----------------------------------------------------------- G2 eligibility --
def test_g2_rejects_peer_ad_and_peer_scope(case01):
    _, d, plan = case01
    peer_ad = next(a["ad_id"] for a in d["ads"] if a["ad_source"] == "peer")
    peer_scope = next(s["scope_id"] for s in d["scopes"] if s["case_id"] is None)
    for ad, sc in ((peer_ad, "scope_110"), ("ad_12", peer_scope), ("ad_99999", "scope_110")):
        p = copy.deepcopy(plan)
        p["allocations_json"][0].update(ad_variant_id=ad, scope={"scope_id": sc})
        assert "G2" in _fails(p, d), (ad, sc)


def test_g2_rejects_ineligible_case_scope(ds):
    for r in ds.sample_requests:
        d = build_dossier(ds, r)
        bad = [p for p in d["placements"] if p["scope_eligible"] == 0 and p["ad_source"] == "campaign"]
        if bad:
            plan = plan_case(ds, r, dossier=d)
            plan["allocations_json"].append({"ad_variant_id": bad[0]["ad_id"], "scope": {"scope_id": bad[0]["scope_id"]},
                                             "allocation_usd": 1})
            plan["unallocated_budget_usd"] -= 1
            assert any("not eligible" in m for m in _fails(plan, d).get("G2", []))
            return
    pytest.skip("no ineligible case scope in the samples")


# --------------------------------------------------------------- G3 limits --
def test_g3_limit_scope_cap_status_and_guardrail(case01):
    _, d, plan = case01
    # over the signed ad limit (ad-limit_01 = $55)
    p = copy.deepcopy(plan)
    p["allocations_json"][0]["allocation_usd"] = 60
    p["unallocated_budget_usd"] -= 5
    assert any("ad-limit_01" in m for m in _fails(p, d)["G3"])
    # pending secondary guardrail (ad_12 in Seattle) and failing guardrail (ad_13 in Boston)
    for ad, sc in (("ad_12", "scope_29"), ("ad_13", "scope_110")):
        p = copy.deepcopy(plan)
        p["allocations_json"][1].update(ad_variant_id=ad, scope={"scope_id": sc})
        assert "G3" in _fails(p, d), (ad, sc)
    # scope cap
    p = copy.deepcopy(plan)
    cap = next(s["max_spend_usd"] for s in d["scopes"] if s["scope_id"] == "scope_29")
    p["allocations_json"][1]["allocation_usd"] = cap + 1
    p["unallocated_budget_usd"] = d["request"]["budget_usd"] - 55 - (cap + 1)
    if p["unallocated_budget_usd"] >= 0:
        assert any("scope cap" in m for m in _fails(p, d)["G3"])


def test_g3_reported_status_must_be_confirmed(case01):
    _, d, plan = case01
    p = copy.deepcopy(plan)
    m = next(m for m in p["decision_metrics_json"] if (m["ad_variant_id"], m["scope"]["scope_id"]) == ("ad_12", "scope_110"))
    m["primary"]["status"] = "pending"
    assert "G3" in _fails(p, d)


# ------------------------------------------------------------ G4 guardrail --
@pytest.mark.parametrize("edit", [
    lambda s: s.update(meets_limit=not s["meets_limit"]),
    lambda s: s.update(operator=">=" if s["operator"] == "<=" else "<="),
    lambda s: s.update(limit=s["limit"] + 1),
    lambda s: s.update(value=s["value"] + 0.5),
])
def test_g4_verdict_matches_value_operator_threshold(case01, edit):
    _, d, plan = case01
    p = copy.deepcopy(plan)
    m = next(m for m in p["decision_metrics_json"] if m["secondary"]["value"] is not None)
    edit(m["secondary"])
    assert "G4" in _fails(p, d)


def test_g4_verdict_without_value_is_rejected(case01):
    _, d, plan = case01
    p = copy.deepcopy(plan)
    m = next(m for m in p["decision_metrics_json"] if m["secondary"]["value"] is None)
    m["secondary"]["meets_limit"] = True
    assert "G4" in _fails(p, d)


# ------------------------------------------------------------- G5 evidence --
def test_g5_hallucinated_and_leaked_ids(ds, case01, index):
    r, d, plan = case01
    late = ds.query("SELECT report_id FROM outcome_reports WHERE reported_on > :a LIMIT 1", {"a": r["as_of"]})[0]["report_id"]
    p = copy.deepcopy(plan)
    p["evidence_refs_json"] += [{"source_id": "outcome-report_999999", "detail": "made up"},
                                {"source_id": late, "detail": "from the future"}]
    msgs = _fails(p, d, index)["G5"]
    assert any("outcome-report_999999" in m and "hallucinated" in m for m in msgs)
    assert any(late in m and "leaked" in m for m in msgs)


def test_g5_ids_inside_prose_are_checked(case01):
    _, d, plan = case01
    p = copy.deepcopy(plan)
    p["rationale"] += " See delivery_999999."
    assert "G5" in _fails(p, d)


def test_g5_unknown_comparison_arm(case01):
    _, d, plan = case01
    p = copy.deepcopy(plan)
    c = next(c for c in p["comparisons_json"] if c.get("comparison_id"))
    c["arms"] = c["arms"] + ["arm_999"]
    assert "G5" in _fails(p, d)


# ---------------------------------------------------------- accept / repair --
def test_repair_holds_back_failing_placement(case01):
    _, d, plan = case01
    p = copy.deepcopy(plan)
    p["allocations_json"][1].update(ad_variant_id="ad_12", scope={"scope_id": "scope_29"})  # pending guardrail
    p["evidence_refs_json"].append({"source_id": "ad-limit_999999", "detail": "x"})
    fixed = repair_plan(p, d, audit_plan(p, d))
    assert audit_plan(fixed, d).passed
    assert [a["ad_variant_id"] for a in fixed["allocations_json"]] == ["ad_12"]
    assert fixed["unallocated_budget_usd"] == d["request"]["budget_usd"] - 55
    assert "Held back ad_12 in scope_29" in fixed["rationale"]


def test_model_output_with_hallucinated_citation_is_rejected(ds, case01, index):
    r, d, _ = case01

    def bad_model(dossier, interp):
        interp.evidence_notes.append(EvidenceNote(source_id="secondary-report_999999", detail="invented"))
        return interp

    plan, audit = gated_plan(ds, r, interpreter=bad_model, dossier=d, index=index)
    assert audit["accepted"] == "rules"
    assert audit["attempts"][0]["attempt"] == "model" and not audit["attempts"][0]["passed"]
    assert all(e["source_id"] != "secondary-report_999999" for e in plan["evidence_refs_json"])


def test_model_output_that_passes_is_accepted(ds, case01, index):
    r, d, _ = case01
    plan, audit = gated_plan(ds, r, interpreter=lambda dossier, interp: interp, dossier=d, index=index)
    assert audit["accepted"] == "model"
