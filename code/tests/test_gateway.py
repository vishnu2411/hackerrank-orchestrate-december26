"""Phase 3 step 1: free-tier quota, pacing, retries and free-only failover (mocked OpenRouter)."""
import json

import pytest

from agent.llm.gateway import OpenRouterGateway, PaidModelError, QuotaExhausted, RequestRejected, assert_free
from tests.openrouter_mock import FakeClock, MockOpenRouter

FREE = ["meta/muse-ember-1.1:free", "google/gemma-4-26b-a4b-it:free", "nvidia/nemotron-3.5-super-vl:free"]
MSG = [{"role": "user", "content": "hi"}]


def gw(tmp_path, mock, clock=None, **kw):
    clock = clock or FakeClock()
    return OpenRouterGateway(FREE, api_key="k", base_url="https://openrouter.test/api/v1", http=mock.client(),
                             sleep=clock.sleep, clock=clock, state_path=tmp_path / "s.sqlite",
                             usage_log=tmp_path / "calls.jsonl", **kw), clock


def test_paid_models_rejected_before_any_call():
    with pytest.raises(PaidModelError):
        assert_free(FREE + ["openai/gpt-5"])
    with pytest.raises(PaidModelError):  # ':free' suffix but priced in /models metadata
        assert_free(FREE, {FREE[0]: {"pricing": {"prompt": "0.000001", "completion": "0"}}})
    assert_free(FREE, {m: {"pricing": {"prompt": "0", "completion": "0"}} for m in FREE})


def test_chat_on_unlisted_paid_model_refused(tmp_path):
    g, _ = gw(tmp_path, MockOpenRouter())
    with pytest.raises(PaidModelError):
        g.chat("anthropic/claude-x", MSG)


def test_quota_from_key_endpoint(tmp_path):
    m = MockOpenRouter(used=49, limit=50)
    g, _ = gw(tmp_path, m)
    m.script = [{"ok": 1}]
    g.chat(FREE[0], MSG)
    with pytest.raises(QuotaExhausted):  # 50/50 used now
        g.chat(FREE[0], MSG)
    assert len(m.chat_calls) == 1


def test_quota_reserve_and_paid_tier(tmp_path):
    m = MockOpenRouter(used=990, limit=1000, is_free_tier=False)
    g, _ = gw(tmp_path, m, reserve=10)
    with pytest.raises(QuotaExhausted):
        g.chat(FREE[0], MSG)


def test_quota_fallback_when_field_missing(tmp_path):
    m = MockOpenRouter(free_field=False, is_free_tier=True)
    g, _ = gw(tmp_path, m)
    q = g.quota()
    assert (q.limit, q.used, q.source) == (50, 0, "key_endpoint+local")
    m.script = [{"ok": 1}]
    g.chat(FREE[0], MSG)
    assert g.quota().used == 1
    m.is_free_tier = False
    assert g.quota().limit == 1000


def test_pacing_over_3_seconds_and_20_per_minute(tmp_path):
    m = MockOpenRouter(limit=1000)
    g, clock = gw(tmp_path, m)
    m.script = [{"ok": i} for i in range(25)]
    starts = []
    orig = g._pace
    g._pace = lambda: (orig(), starts.append(clock.t))
    for _ in range(25):
        g.chat(FREE[0], MSG)
    gaps = [b - a for a, b in zip(starts, starts[1:])]
    assert min(gaps) >= 3.1 - 1e-9
    assert all(sum(1 for t in starts if s <= t < s + 60) <= 20 for s in starts)


def test_transient_errors_retried_with_backoff(tmp_path):
    m = MockOpenRouter(limit=1000)
    g, clock = gw(tmp_path, m)
    m.script = [(429, "Rate limit exceeded: free-models-per-min", {"retry-after": "7"}), (503, "busy", {}), {"ok": 1}]
    resp = g.chat(FREE[0], MSG)
    assert json.loads(resp.choices[0].message.content) == {"ok": 1}
    assert len(m.chat_calls) == 3
    assert max(clock.sleeps) >= 7  # Retry-After honoured


def test_daily_limit_429_not_retried(tmp_path):
    m = MockOpenRouter(limit=1000)
    g, _ = gw(tmp_path, m)
    m.script = [(429, "Rate limit exceeded: free-models-per-day. Add 10 credits to unlock 1000.", {})]
    with pytest.raises(QuotaExhausted):
        g.chat(FREE[0], MSG)
    assert len(m.chat_calls) == 1


def test_permanent_errors_not_retried(tmp_path):
    m = MockOpenRouter(limit=1000)
    g, _ = gw(tmp_path, m)
    for status in (400, 402, 404):
        m.script = [(status, "nope", {})]
        with pytest.raises(RequestRejected):
            g.chat(FREE[0], MSG)
    assert len(m.chat_calls) == 3


def test_retries_stop_after_max_attempts(tmp_path):
    m = MockOpenRouter(limit=1000)
    g, _ = gw(tmp_path, m, max_attempts=3)
    m.script = [(502, "bad gateway", {})] * 3
    with pytest.raises(Exception):
        g.chat(FREE[0], MSG)
    assert len(m.chat_calls) == 3


def test_no_server_side_fallback_list_sent(tmp_path):
    m = MockOpenRouter(limit=1000)
    g, _ = gw(tmp_path, m)
    m.script = [{"ok": 1}]
    g.chat(FREE[0], MSG, temperature=0)
    body = m.chat_calls[0]
    assert body["model"] == FREE[0] and "models" not in body and "route" not in body


def test_calls_logged_for_usage_report(tmp_path):
    m = MockOpenRouter(limit=1000)
    g, _ = gw(tmp_path, m)
    m.script = [{"ok": 1}]
    g.chat(FREE[0], MSG)
    rec = json.loads((tmp_path / "calls.jsonl").read_text().splitlines()[-1])
    assert (rec["model"], rec["status"], rec["input_tokens"], rec["output_tokens"]) == (FREE[0], "ok", 100, 50)
