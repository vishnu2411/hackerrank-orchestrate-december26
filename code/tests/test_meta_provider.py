"""Meta Model API provider: https://api.meta.ai/v1, MODEL_API_KEY, model muse-ember-1.1."""
import pytest

from agent.data import DataStore
from agent.engine import plan_case
from agent.engine.interpret_llm import META_MODELS, LLMInterpreter
from agent.llm.gateway import OpenRouterGateway, QuotaExhausted
from tests.openrouter_mock import FakeClock, MockOpenRouter


@pytest.fixture(scope="module")
def ds():
    return DataStore()


def _meta(ds, tmp_path, script, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "meta")
    monkeypatch.setenv("MODEL_API_KEY", "meta-test-key")
    monkeypatch.delenv("AGENT_MODELS", raising=False)
    mock = MockOpenRouter()
    mock.script = list(script)
    clock = FakeClock()
    gw = OpenRouterGateway(META_MODELS, base_url="https://api.meta.ai/v1", http=mock.client(),
                           sleep=clock.sleep, clock=clock, state_path=tmp_path / "s.sqlite", usage_log=None)
    return LLMInterpreter(ds, gateway=gw), mock, gw


def _req(ds, cid):
    return next(r for r in ds.sample_requests if r["case_id"] == cid)


def test_meta_request_shape(ds, tmp_path, monkeypatch):
    li, mock, gw = _meta(ds, tmp_path, [{"rationale": "Boston text passes."}], monkeypatch)
    assert gw.provider == "meta" and gw.api_key == "meta-test-key" and gw.base_url == "https://api.meta.ai/v1"
    assert li.models == ["muse-ember-1.1"]
    plan_case(ds, _req(ds, "case_01"), interpreter=li)
    body = mock.chat_calls[0]
    assert body["model"] == "muse-ember-1.1"
    assert body["response_format"]["type"] == "json_schema" and body["response_format"]["json_schema"]["strict"] is True
    assert body["max_completion_tokens"] == 12000 and "max_tokens" not in body
    assert "provider" not in body and "models" not in body and "reasoning" not in body  # nothing OpenRouter-only
    assert body["reasoning_effort"] == "high" and "temperature" not in body
    assert body["response_format"]["json_schema"]["name"] == "case_decision"
    assert mock.key_calls == 0  # no OpenRouter key/quota endpoint
    assert li.last_model == "muse-ember-1.1"


def test_meta_strict_schema_refused_falls_back_to_non_strict(ds, tmp_path, monkeypatch):
    li, mock, _ = _meta(ds, tmp_path, [(400, "schema not in strict subset", {}), {"rationale": "ok"}], monkeypatch)
    plan_case(ds, _req(ds, "case_01"), interpreter=li)
    second = mock.chat_calls[1]["response_format"]
    assert second["type"] == "json_schema" and second["json_schema"]["strict"] is False
    assert li.last_model == "muse-ember-1.1"


def test_meta_out_of_credit_stops_the_run(ds, tmp_path, monkeypatch):
    li, _, _ = _meta(ds, tmp_path, [(402, "insufficient credit", {})], monkeypatch)
    with pytest.raises(QuotaExhausted):
        plan_case(ds, _req(ds, "case_01"), interpreter=li)


def test_meta_reasoning_effort_override_and_none_refused(ds, tmp_path, monkeypatch):
    li, mock, _ = _meta(ds, tmp_path, [{"rationale": "ok"}], monkeypatch)
    monkeypatch.setenv("AGENT_REASONING_EFFORT", "max")
    plan_case(ds, _req(ds, "case_01"), interpreter=li)
    assert mock.chat_calls[0]["reasoning_effort"] == "max"
    monkeypatch.setenv("AGENT_REASONING_EFFORT", "none")
    with pytest.raises(ValueError, match="none"):
        li._kwargs("json_schema")


def test_reply_parsed_with_model_validate_json():
    from agent.engine.interpret_llm import parse_interpretation
    assert parse_interpretation('{"rationale": "x"}').rationale == "x"
    assert parse_interpretation('```json\n{"rationale": "y"}\n```').rationale == "y"


def test_missing_meta_key_fails_fast(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "meta")
    monkeypatch.delenv("MODEL_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="MODEL_API_KEY"):
        OpenRouterGateway(META_MODELS)


def test_meta_does_not_sleep_between_calls(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "meta")
    monkeypatch.setenv("MODEL_API_KEY", "k")
    monkeypatch.delenv("LLM_MIN_INTERVAL_S", raising=False)
    mock = MockOpenRouter()
    mock.script = [{"rationale": "a"}, {"rationale": "b"}, {"rationale": "c"}]
    clock = FakeClock()
    g = OpenRouterGateway(META_MODELS, base_url="https://api.meta.ai/v1", http=mock.client(), sleep=clock.sleep,
                          clock=clock, state_path=tmp_path / "s.sqlite", usage_log=None)
    for _ in range(3):
        g.chat("muse-ember-1.1", [{"role": "user", "content": "x"}])
    assert sum(clock.sleeps) == 0 and mock.key_calls == 0


def test_cache_audit_purges_openrouter_rows(tmp_path):
    import sqlite3

    from agent.cache import DecisionCache
    from tools.cache_audit import main as audit
    db = tmp_path / "d.sqlite"
    c = DecisionCache(db)
    c.put("fp1", "case_36", "v", "meta/muse-ember-1.1:free|nvidia/nemotron-3.5-super-vl:free", {"x": 1}, True)
    c.put("fp2", "case_36", "v", "muse-ember-1.1", {"x": 2}, True)
    c.put("fp3", "case_59", "v", "none", {"x": 3}, True)
    c.close()
    assert audit(["--db", str(db)]) == 1
    assert audit(["--db", str(db), "--purge"]) == 0
    left = sqlite3.connect(db).execute("SELECT model FROM decisions ORDER BY model").fetchall()
    assert left == [("muse-ember-1.1",), ("none",)]
