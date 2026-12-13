import json, os, sys, tempfile, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["OPENROUTER_API_KEY"] = "test"
from agent.media import client as C, indexer as I, av
from agent.media.lookup import MediaLookup
from agent.data import DataStore
class E(Exception):
    def __init__(s, code): super().__init__(f"err {code}"); s.status_code = code
good = {"summary": "s", "products": [{"name": "kit", "colors": ["white"], "item_count": 2}],
        "on_screen_text": [{"text": "Order now", "start_s": 1, "end_s": 2}],
        "timeline": [{"second": 1, "scene": "b"}, {"second": 0, "scene": "a"}]}
script = []  # per call: ("raise", code) or ("text", str)
seen = []
def create(**kw):
    parts = kw["messages"][1]["content"]
    assert all(c["type"] in ("text", "image_url") for c in parts), "non-image media part sent"
    labels = [c["text"] for c in parts if c["type"] == "text" and c["text"].startswith("Frame at")]
    seen.append((kw["model"], len(parts), labels[:2] + labels[-1:]))
    kind, val = script.pop(0)
    if kind == "raise": raise E(val)
    u = types.SimpleNamespace(prompt_tokens=100, completion_tokens=50)
    return types.SimpleNamespace(usage=u, choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=val))])
meta = {"meta/muse-ember-1.1:free": {"architecture": {"input_modalities": ["text", "image", "video", "audio"]}},
        "google/gemma-4-26b-a4b-it:free": {"architecture": {"input_modalities": ["text", "image", "video"]}}}
C.VisionClient._models_meta = lambda self: meta
C.time.sleep = lambda s: None
orig_init = C.VisionClient.__init__
def init(self, *a, **k):
    orig_init(self, *a, **k)
    self.client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
C.VisionClient.__init__ = init
av.transcribe = lambda p: [av.AudioCue(kind="speech", text="hello", start_s=0, end_s=1)]
idx = Path(tempfile.mkdtemp()) / "idx.json"
vid = "media/amazon/grocery-feeding-a-household-1075967455322605.mp4"
img = sorted(p for p in I.unique_media(DataStore()) if p.endswith(".jpg"))[0]
# video: muse 429 x3 -> gemma returns bad JSON then repaired good
script[:] = [("raise", 429)] * 3 + [("text", "not json"), ("text", "```json\n" + json.dumps(good) + "\n```")]
I.build(only=[vid], index_path=idx)
# image: muse 400 -> gemma ok
script[:] = [("raise", 400), ("text", json.dumps(good))]
I.build(only=[img], index_path=idx)
# a model without image input is skipped without a call
meta["nvidia/nemotron-3.5-super-vl:free"] = {"architecture": {"input_modalities": ["text"]}}
# rerun: nothing should be called
script[:] = []; n = len(seen); I.build(only=[vid, img], index_path=idx); assert len(seen) == n, "reprocessed!"
recs = json.loads(idx.read_text())["records"]
for k, r in recs.items():
    print(k.split('/')[-1], r["status"], r["model"], r["input_mode"], r["transcript_source"], [(c["model"].split('/')[0], c["ok"], (c["error"] or "")[:20]) for c in r["calls"]])
print("timeline sorted:", [t["second"] for t in recs[vid]["analysis"]["timeline"]])
print("calls seen:", seen)
lk = MediaLookup(DataStore(), idx); print("lookup for_ad:", [r.path.split('/')[-1] for r in lk.for_ad(recs[vid]["ad_ids"][0])], lk.at(vid, 0.5, 1.5))
rec = recs[vid]
assert rec["input_mode"] == "frames" and rec["transcript_source"] == "faster-whisper" and rec["frames_sampled"] > 0
print("ALL CHECKS PASSED")
