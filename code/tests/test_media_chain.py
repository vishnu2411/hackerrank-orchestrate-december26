"""Media indexer end to end on a mocked OpenRouter: failover, repair, quota stop, no reprocessing."""
import json

import pytest

from agent.data import DataStore
from agent.llm.gateway import OpenRouterGateway
from agent.media import av, client as media_client, indexer as I
from agent.media.lookup import MediaLookup
from tests.openrouter_mock import FakeClock, MockOpenRouter

FREE = media_client.DEFAULT_CHAIN
GOOD = {"summary": "s", "products": [{"name": "kit", "colors": ["white"], "item_count": 2}],
        "on_screen_text": [{"text": "Order now", "start_s": 1, "end_s": 2}],
        "timeline": [{"second": 1, "scene": "b"}, {"second": 0, "scene": "a"}]}
VID = "media/amazon/grocery-feeding-a-household-1075967455322605.mp4"


@pytest.fixture
def setup(tmp_path, monkeypatch):
    meta = {m: {"architecture": {"input_modalities": ["text", "image"]},
                "pricing": {"prompt": "0", "completion": "0"}} for m in FREE}
    mock = MockOpenRouter(limit=1000, models=meta)
    clock = FakeClock()

    def make_gateway(models):
        return OpenRouterGateway(models, api_key="k", base_url="https://openrouter.test/api/v1", http=mock.client(),
                                 sleep=clock.sleep, clock=clock, state_path=tmp_path / "s.sqlite", usage_log=None)

    orig_init = media_client.VisionClient.__init__
    monkeypatch.setattr(media_client.VisionClient, "__init__",
                        lambda self, chain=None, cache_dir=None, gateway=None:
                        orig_init(self, chain, None, gateway or make_gateway(chain or FREE)))
    monkeypatch.setattr(av, "transcribe", lambda p: [av.AudioCue(kind="speech", text="hello", start_s=0, end_s=1)])
    return mock, tmp_path / "idx.json"


def test_failover_repair_and_cache(setup):
    mock, idx = setup
    img = sorted(p for p in I.unique_media(DataStore()) if p.endswith(".jpg"))[0]
    # video: muse 400 (rejected) -> gemma invalid JSON -> repaired
    mock.script = [(400, "unsupported", {}), "not json", "```json\n" + json.dumps(GOOD) + "\n```"]
    I.build(only=[VID], index_path=idx)
    # image: muse 503 x5 (retries exhausted) -> gemma ok
    mock.script = [(503, "busy", {})] * 5 + [GOOD]
    I.build(only=[img], index_path=idx)
    n = len(mock.chat_calls)
    I.build(only=[VID, img], index_path=idx)  # nothing re-processed
    assert len(mock.chat_calls) == n
    recs = json.loads(idx.read_text())["records"]
    v = recs[VID]
    assert (v["status"], v["model"], v["input_mode"], v["transcript_source"]) == ("ok", FREE[1], "frames", "faster-whisper")
    assert [t["second"] for t in v["analysis"]["timeline"]] == [0, 1]
    assert recs[img]["model"] == FREE[1]
    parts = mock.chat_calls[0]["messages"][1]["content"]
    assert {p["type"] for p in parts} == {"text", "image_url"}
    assert [p["text"] for p in parts if p["type"] == "text" and p["text"].startswith("Frame at")][:2] == ["Frame at 00:00", "Frame at 00:01"]
    lk = MediaLookup(DataStore(), idx)
    assert lk.for_ad(v["ad_ids"][0])[0].path == VID


def test_quota_exhaustion_stops_run_without_marking_failed(setup):
    mock, idx = setup
    mock.used = mock.limit  # nothing left today
    I.build(only=[VID], index_path=idx)
    assert mock.chat_calls == []
    assert not idx.exists() or VID not in json.loads(idx.read_text())["records"]
