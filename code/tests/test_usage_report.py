import json

from tools.usage_report import load, render


def test_usage_report_per_call_and_totals(tmp_path, monkeypatch):
    log = tmp_path / "calls.jsonl"
    rows = [
        {"at": "2026-12-13T10:00:00+00:00", "run": "r1", "provider": "meta", "model": "muse-ember-1.1", "status": "ok",
         "case_id": "case_04", "kind": "interpretation", "http_requests": 1, "input_tokens": 6000, "output_tokens": 2000,
         "reasoning_tokens": 1500, "seconds": 12.5},
        {"at": "2026-12-13T10:01:00+00:00", "run": "r1", "provider": "meta", "model": "muse-ember-1.1", "status": "ok",
         "case_id": "case_04", "kind": "correction", "http_requests": 2, "input_tokens": 9000, "output_tokens": 1000,
         "reasoning_tokens": None, "seconds": 8.0},
        {"at": "2026-12-13T09:00:00+00:00", "run": "old", "model": "x:free", "status": "ok", "input_tokens": 1,
         "output_tokens": 1, "seconds": 1},
    ]
    log.write_text("\n".join(json.dumps(r) for r in rows))
    monkeypatch.setenv("LLM_INPUT_COST_PER_MTOK", "1.0")
    monkeypatch.setenv("LLM_OUTPUT_COST_PER_MTOK", "4.0")
    md = render(load(run="r1", path=log), "t")
    assert "| Model calls | 2 (2 answered, 0 failed) |" in md
    assert "| HTTP requests (incl. retries) | 3 |" in md
    assert "| Total tokens | 18,000 |" in md and "| Average tokens per request | 9,000" in md
    assert "| Estimated total cost | $0.0270" in md  # 15k in * $1/M + 3k out * $4/M
    assert md.count("| case_04 |") == 2 and "x:free" not in md


def test_provider_inferred_for_old_lines(tmp_path):
    log = tmp_path / "c.jsonl"
    log.write_text(json.dumps({"at": "a", "model": "muse-ember-1.1", "status": "ok", "input_tokens": 1,
                               "output_tokens": 1, "seconds": 1}) + "\n" +
                   json.dumps({"at": "b", "model": "meta/muse-ember-1.1:free", "status": "ok", "input_tokens": 1,
                               "output_tokens": 1, "seconds": 1}))
    assert list(load(path=log).provider) == ["meta", "openrouter"]
