"""Phase 4 step 2: bounded self-repair, persistence and quarantine.

The model's first answer cites an ID that is not in the dossier (G5 fails).
The exact broken assertions go back in a correction turn, at most twice;
then the rules plan, or quarantine when the rules fallback is off.
"""
import json

import pandas as pd
import pytest

import main as runner
from agent.cache import DecisionCache
from agent.data import DataStore
from agent.dossier import build_dossier
from agent.engine.accept import gated_plan
from agent.engine.gate import IdIndex
from agent.engine.interpret_llm import DEFAULT_MODELS, LLMInterpreter
from agent.llm.gateway import OpenRouterGateway
from tests.openrouter_mock import FakeClock, MockOpenRouter

BAD = {"placements": [], "rationale": "Backed by outcome-report_999999."}
GOOD = {"placements": [], "rationale": "Boston text passes the uninstall limit."}


@pytest.fixture(scope="module")
def ds():
    return DataStore()


@pytest.fixture(scope="module")
def case01(ds):
    r = next(x for x in ds.sample_requests if x["case_id"] == "case_01")
    return r, build_dossier(ds, r), IdIndex(ds)


def _interp(ds, tmp_path, script):
    mock = MockOpenRouter(limit=1000)
    mock.script = list(script)
    clock = FakeClock()
    gw = OpenRouterGateway(DEFAULT_MODELS, api_key="k", base_url="https://openrouter.test/api/v1", http=mock.client(),
                           sleep=clock.sleep, clock=clock, state_path=tmp_path / "s.sqlite", usage_log=None)
    return LLMInterpreter(ds, gateway=gw), mock


def test_correction_turn_carries_exact_failures_and_fixes_plan(ds, case01, tmp_path):
    r, d, idx = case01
    li, mock = _interp(ds, tmp_path, [BAD, GOOD])
    plan, audit = gated_plan(ds, r, interpreter=li, dossier=d, index=idx)
    assert audit["accepted"] == "model_corrected" and audit["corrections_used"] == 1
    assert len(mock.chat_calls) == 2
    note = mock.chat_calls[1]["messages"][-1]["content"]
    assert "G5: rationale cites outcome-report_999999: hallucinated" in note
    # same conversation: the bad answer is in the history, same model
    assert mock.chat_calls[1]["messages"][-2]["role"] == "assistant"
    assert mock.chat_calls[1]["model"] == mock.chat_calls[0]["model"]
    assert "outcome-report_999999" not in plan["rationale"]


def test_two_retries_max_then_rules(ds, case01, tmp_path):
    r, d, idx = case01
    li, mock = _interp(ds, tmp_path, [BAD, BAD, BAD, GOOD])
    plan, audit = gated_plan(ds, r, interpreter=li, dossier=d, index=idx)
    assert len(mock.chat_calls) == 3  # first answer + 2 corrections, never more
    assert [a["attempt"] for a in audit["attempts"]] == ["model", "correction_1", "correction_2", "rules"]
    assert audit["accepted"] == "rules" and audit["model_rejected"]


def test_invalid_correction_counts_as_a_retry(ds, case01, tmp_path):
    r, d, idx = case01
    li, mock = _interp(ds, tmp_path, [BAD, "not json", GOOD])
    plan, audit = gated_plan(ds, r, interpreter=li, dossier=d, index=idx)
    assert audit["accepted"] == "model_corrected" and audit["corrections_used"] == 2
    assert len(mock.chat_calls) == 3


def test_quarantine_without_rules_fallback(ds, case01, tmp_path):
    r, d, idx = case01
    li, _ = _interp(ds, tmp_path, [BAD, BAD, BAD])
    plan, audit = gated_plan(ds, r, interpreter=li, dossier=d, index=idx, rules_fallback=False)
    assert audit["accepted"] == "quarantined"


def test_review_queue_roundtrip(tmp_path):
    c = DecisionCache(tmp_path / "d.sqlite")
    audit = {"attempts": [{"attempt": "model", "passed": False, "failures": ["G1: x"]}]}
    c.quarantine("fp1", "case_x", "run1", audit, {"case_id": "case_x"})
    q = c.review_queue()
    assert [(x["case_id"], json.loads(x["failures_json"])) for x in q] == [("case_x", ["G1: x"])]
    c.resolve("case_x")
    assert c.review_queue() == [] and len(c.review_queue("resolved")) == 1


def test_runner_writes_only_verified_rows_and_queues_the_rest(ds, tmp_path, monkeypatch):
    cases = ["case_36", "case_59"]
    real = runner.gated_plan

    def fake(ds_, r, *a, **k):
        plan, audit = real(ds_, r, *a, **k)
        if r["case_id"] == "case_59":  # simulate a case nothing could verify
            audit["accepted"] = "quarantined"
        return plan, audit

    monkeypatch.setattr(runner, "gated_plan", fake)
    monkeypatch.setattr(runner, "DecisionCache", lambda: DecisionCache(tmp_path / "d.sqlite"))
    out, trace = tmp_path / "out.csv", tmp_path / "trace.jsonl"
    runner.main(["--no-llm", "--cases", *cases, "--out", str(out), "--audit", str(trace)])
    df = pd.read_csv(out, dtype=str)
    assert list(df.columns) == runner.COLUMNS and list(df.case_id) == ["case_36"]
    lines = [json.loads(x) for x in trace.read_text().splitlines()]
    assert {x["case_id"]: x["accepted"] for x in lines} == {"case_36": "rules", "case_59": "quarantined"}
    q = DecisionCache(tmp_path / "d.sqlite").review_queue()
    assert [x["case_id"] for x in q] == ["case_59"]
    # resume keeps the written row and retries only the missing case
    monkeypatch.setattr(runner, "gated_plan", real)
    runner.main(["--no-llm", "--cases", *cases, "--out", str(out), "--audit", str(trace), "--resume"])
    assert list(pd.read_csv(out, dtype=str).case_id) == ["case_36", "case_59"]
    assert DecisionCache(tmp_path / "d.sqlite").review_queue() == []


def test_llm_mode_has_no_rule_fallback_when_no_model_answers(ds, case01, tmp_path):
    r, d, idx = case01
    li, _ = _interp(ds, tmp_path, [(500, "down", {})] * 30)  # every model and retry fails
    plan, audit = gated_plan(ds, r, interpreter=li, dossier=d, index=idx, rules_fallback=False)
    assert audit["accepted"] == "quarantined"
    assert "no model answered" in audit["attempts"][0]["failures"][0]


def test_truncated_answer_moves_to_next_model_without_repair_turn(ds, case01, tmp_path):
    r, d, idx = case01
    cut = {"__finish__": "length", "__content__": '{"placements": [{"ad_id": "ad_1'}
    li, mock = _interp(ds, tmp_path, [cut, GOOD])
    plan, audit = gated_plan(ds, r, interpreter=li, dossier=d, index=idx, rules_fallback=False)
    assert audit["accepted"] == "model"
    assert [c["model"] for c in mock.chat_calls] == DEFAULT_MODELS[:2]  # second model, not a repair turn
    assert li.calls[0]["error"] == "truncated at max_tokens"


def test_per_case_budget_counts_answered_requests_only(ds, case01, tmp_path):
    r, d, idx = case01
    # 503 (retried, not charged) -> BAD (1) -> correction BAD (2) -> correction GOOD (3)
    li, mock = _interp(ds, tmp_path, [(503, "busy", {}), BAD, BAD, GOOD, GOOD])
    plan, audit = gated_plan(ds, r, interpreter=li, dossier=d, index=idx, rules_fallback=False)
    assert len(mock.chat_calls) == 4
    assert audit["accepted"] == "model_corrected" and audit["corrections_used"] == 2


def test_budget_caps_answered_requests_at_three(ds, case01, tmp_path):
    r, d, idx = case01
    li, mock = _interp(ds, tmp_path, [BAD, BAD, BAD, GOOD])
    plan, audit = gated_plan(ds, r, interpreter=li, dossier=d, index=idx, rules_fallback=False)
    assert len(mock.chat_calls) == 3 and audit["accepted"] == "quarantined"


def test_upstream_errors_on_first_model_do_not_skip_the_second(ds, case01, tmp_path):
    r, d, idx = case01
    li, mock = _interp(ds, tmp_path, [(504, "upstream 429", {})] * 5 + [GOOD])
    plan, audit = gated_plan(ds, r, interpreter=li, dossier=d, index=idx, rules_fallback=False)
    assert audit["accepted"] == "model" and li.last_model == DEFAULT_MODELS[1]


def test_hard_deadline_on_a_hung_call(ds, tmp_path, monkeypatch):
    from agent.llm.gateway import DeadlineExceeded
    monkeypatch.setenv("OPENROUTER_TIMEOUT_S", "0.3")
    li, mock = _interp(ds, tmp_path, [{"__sleep__": 2}])
    with pytest.raises(DeadlineExceeded):
        li.gateway.chat(DEFAULT_MODELS[0], [{"role": "user", "content": "x"}])
    assert li.gateway.sends == 1  # not retried
