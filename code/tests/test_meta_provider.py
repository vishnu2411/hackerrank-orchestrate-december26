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
    assert "provider" not in body  # no OpenRouter routing options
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


def test_meta_reasoning_effort_is_optional(ds, tmp_path, monkeypatch):
    li, mock, _ = _meta(ds, tmp_path, [{"rationale": "ok"}], monkeypatch)
    monkeypatch.setenv("AGENT_REASONING_EFFORT", "low")
    plan_case(ds, _req(ds, "case_01"), interpreter=li)
    assert mock.chat_calls[0]["reasoning_effort"] == "low"


def test_missing_meta_key_fails_fast(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "meta")
    monkeypatch.delenv("MODEL_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="MODEL_API_KEY"):
        OpenRouterGateway(META_MODELS)
