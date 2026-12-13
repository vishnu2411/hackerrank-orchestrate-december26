"""Output alignment with the worked samples: eligible-only metrics, evidence coverage,
question-priced tests, and short model rationales."""
from agent.engine.plan import _cap_sentences
from agent.engine.schedule import parse_test_terms


def test_cap_sentences_keeps_whole_sentences():
    text = "Use ad_16 in Seattle. " + "It costs $3.94 per order and passes. " * 20
    out = _cap_sentences(text)
    assert len(out) <= 300 and out.endswith(".")
    assert out.startswith("Use ad_16 in Seattle.")
    assert _cap_sentences("Short one.") == "Short one."


def test_media_of_media_per_arm_wording():
    terms = parse_test_terms("The test needs $25 of media for each arm.", "2026-01-01")
    assert any(t.get("media_per_arm_usd") == 25 for t in terms)


def test_hyphenated_per_arm_minimum():
    terms = parse_test_terms("calculate the shortfall against the $25-per-arm minimum.", "2026-01-01")
    assert terms[0]["media_per_arm_usd"] == 25


def test_prompt_forbids_pick_phrase_filter():
    from agent.engine.interpret_llm import SYSTEM
    assert "choose the pickup ad" in SYSTEM


def test_exclusion_without_basis_is_ignored():
    from agent.engine.interpret_llm import merge
    from agent.engine.schema import Interpretation, PlacementRuling
    d = {"ad_limits": [], "comparisons": [], "metrics": [], "scopes": [], "outcome_reports": [],
         "secondary_reports": [], "video_segments": [], "ads": [], "request": {"case_id": "c"}}
    base = Interpretation(placements=[PlacementRuling(ad_id="a1", scope_id="s1", include=True),
                                      PlacementRuling(ad_id="a2", scope_id="s1", include=True)])
    prop = Interpretation(placements=[
        PlacementRuling(ad_id="a1", scope_id="s1", include=False, reason="one more would breach"),
        PlacementRuling(ad_id="a2", scope_id="s1", include=False, exclude_basis="excluded_by_request")])
    got = {p.ad_id: p.include for p in merge(d, base, prop).placements}
    assert got == {"a1": True, "a2": False}
