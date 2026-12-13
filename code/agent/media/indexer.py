"""Build the persistent creative media lookup.

    python -m agent.media.indexer            # index everything not yet indexed
    python -m agent.media.indexer --dry-run  # no API calls: probe, sample frames, plan per model
    python -m agent.media.indexer --only media/x/y.mp4 --force

Run from code/. Each unique file is processed once; the result is keyed by
its dataset-relative path and checked by SHA-256, so case runs only read
code/data/media_index.json and never call a model for media.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from ..data import DataStore, split_media_path
from . import av
from .schema import MediaAnalysis, MediaRecord

CODE_DIR = Path(__file__).resolve().parents[2]
INDEX_PATH = CODE_DIR / "data" / "media_index.json"
CACHE_DIR = CODE_DIR / ".cache"

SYSTEM_PROMPT = """You catalogue advertising creatives for a media-buying agency.
Describe only what is actually visible or audible. Copy all text verbatim,
including prices, punctuation and capitalisation. Never guess at text you
cannot read; leave it out. Do not identify real people; describe them.
For video, times are seconds from the start of the file and `timeline`
must have one entry per second of footage you were given.
Reply with one JSON object that matches this JSON Schema and nothing else:
"""


def unique_media(ds: DataStore) -> dict[str, list[str]]:
    """Dataset-relative path -> ad_ids that use it (carousel cells split)."""
    out: dict[str, list[str]] = {}
    for r in ds.query("SELECT ad_id, media_path FROM ads WHERE media_path <> '' ORDER BY ad_id"):
        for p in split_media_path(r["media_path"]):
            out.setdefault(p, []).append(r["ad_id"])
    return dict(sorted(out.items()))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_index(path: Path = INDEX_PATH) -> dict[str, dict]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8")).get("records", {})
    return {}


def save_index(records: dict[str, dict], path: Path = INDEX_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"version": 1, "records": dict(sorted(records.items()))},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


class MessageBuilder:
    """Shapes one asset for whichever model is being tried."""

    def __init__(self, abspath: Path, rel: str, kind: str, probe, brand: str, run_whisper: bool = True):
        self.abspath, self.rel, self.kind, self.probe, self.brand = abspath, rel, kind, probe, brand
        self.run_whisper = run_whisper  # False in dry runs: plan only
        self._frames: dict[float, list] = {}
        self._transcript = None
        self.max_frames = int(os.getenv("MEDIA_MAX_FRAMES", "60"))

    def frames(self, fps: float):
        if fps not in self._frames:
            self._frames[fps] = av.sample_frames(self.abspath, fps=fps, max_frames=self.max_frames)
        return self._frames[fps]

    def transcript(self):
        if self._transcript is None:
            self._transcript = av.transcribe(self.abspath) if self.probe.has_audio and self.run_whisper else []
        return self._transcript

    def __call__(self, caps):
        schema = json.dumps(MediaAnalysis.model_json_schema(), separators=(",", ":"))
        header = f"Brand: {self.brand}\nFile: {self.rel}\nType: {self.kind}"
        plan = {"model": caps.id, "frames_sampled": 0, "transcript_source": None}
        content: list[dict] = []
        if self.kind == "image":
            plan["input_mode"] = "image"
            mime = "image/png" if self.rel.lower().endswith(".png") else "image/jpeg"
            content = [{"type": "text", "text": header + "\nCatalogue this image."},
                       {"type": "image_url", "image_url": {"url": av.data_url(mime, self.abspath.read_bytes())}}]
        else:
            dur = self.probe.duration_s or 0
            header += f"\nDuration: {dur:.1f} s"
            fits = caps.max_video_s is None or dur <= caps.max_video_s
            if caps.video and fits:
                plan["input_mode"] = "native_video"
                content = [{"type": "text", "text": header},
                           {"type": "video_url", "video_url": {"url": av.data_url("video/mp4", self.abspath.read_bytes())}}]
            else:
                plan["input_mode"] = "frames"
                fps = caps.video_fps if dur * caps.video_fps <= self.max_frames else self.max_frames / max(dur, 1)
                frames = self.frames(round(fps, 4))
                plan["frames_sampled"] = len(frames)
                content = [{"type": "text", "text": header + f"\nFrames sampled at {fps:.3g} per second; "
                            "each frame is preceded by its timestamp."}]
                for t, jpg in frames:
                    content.append({"type": "text", "text": f"t={t:.1f}s"})
                    content.append({"type": "image_url", "image_url": {"url": av.data_url("image/jpeg", jpg)}})
            if self.probe.has_audio:
                if caps.audio and plan["input_mode"] == "native_video":
                    plan["transcript_source"] = "model"
                    content[0]["text"] += "\nInclude spoken words, music and sound effects in audio_cues."
                else:
                    cues = self.transcript()
                    plan["transcript_source"] = "faster-whisper"
                    lines = "\n".join(f"[{c.start_s:.1f}-{c.end_s:.1f}s] {c.text}" for c in cues) or "(no speech detected)"
                    content[0]["text"] += ("\nYou cannot hear this file. Local speech transcript with timestamps "
                                           "(copy it into audio_cues as speech):\n" + lines)
            else:
                content[0]["text"] += "\nThe file has no audio track; leave audio_cues empty."
            content[0]["text"] += "\nCatalogue this video, including a per-second timeline."
        messages = [{"role": "system", "content": SYSTEM_PROMPT + schema},
                    {"role": "user", "content": content}]
        return messages, plan


def build(only: list[str] | None = None, force: bool = False, dry_run: bool = False, limit: int | None = None,
          index_path: Path = INDEX_PATH) -> dict[str, dict]:
    ds = DataStore()
    files = unique_media(ds)
    brands = {r["ad_id"]: r["brand"] for r in ds.query("SELECT ad_id, brand FROM ads")}
    records = load_index(index_path)
    todo = [p for p in files if not only or p in only]
    client = None
    if not dry_run:
        from .client import VisionClient
        client = VisionClient(cache_dir=CACHE_DIR)
        print("model chain:", ", ".join(f"{m} {sorted(c.inputs)}{'' if c.known else ' (not in /models)'}"
                                        for m, c in client.caps.items()), file=sys.stderr)
    done = 0
    for rel in todo:
        if limit is not None and done >= limit:
            break
        abspath = ds.media_abspath(rel)
        digest = sha256(abspath)
        prev = records.get(rel)
        if prev and prev.get("status") == "ok" and prev.get("sha256") == digest and not force:
            continue
        kind = ds.media[rel].kind
        probe = av.probe(abspath)
        rec = MediaRecord(path=rel, sha256=digest, kind=kind, ad_ids=files[rel], probe=probe)
        builder = MessageBuilder(abspath, rel, kind, probe, brands[files[rel][0]], run_whisper=not dry_run)
        done += 1
        if dry_run:
            from .client import ModelCaps, DEFAULT_CHAIN, MODEL_OVERRIDES
            plans = []
            for m in DEFAULT_CHAIN:
                caps = ModelCaps(id=m, **MODEL_OVERRIDES.get(m, {}))
                _, plan = builder(caps)  # frames-only assumption when metadata is unknown
                plans.append(plan)
            print(json.dumps({"path": rel, "kind": kind, "probe": probe.model_dump(), "plans": plans}))
            continue
        try:
            analysis, model, calls, plan = client.analyze(builder)
            rec.analysis, rec.model, rec.calls = analysis, model, calls
            rec.input_mode, rec.frames_sampled = plan.get("input_mode"), plan.get("frames_sampled", 0)
            rec.transcript_source = plan.get("transcript_source")
            rec.status = "ok"
        except Exception as e:
            rec.status, rec.error = "failed", str(e)[:1000]
            rec.calls = getattr(e, "calls", [])
        rec.processed_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        records[rel] = rec.model_dump(mode="json")
        save_index(records, index_path)  # after every file so a crash loses nothing
        print(f"[{rec.status}] {rel} via {rec.model or '-'} ({rec.input_mode or '-'})", file=sys.stderr)
    return records


def main(argv=None) -> int:
    try:
        from dotenv import load_dotenv
        load_dotenv(CODE_DIR.parent / ".env")
    except ImportError:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", help="dataset-relative media paths to (re)index")
    ap.add_argument("--force", action="store_true", help="re-process even if already indexed")
    ap.add_argument("--dry-run", action="store_true", help="no API calls; print the per-model plan")
    ap.add_argument("--limit", type=int, help="stop after N files")
    a = ap.parse_args(argv)
    records = build(a.only, a.force, a.dry_run, a.limit)
    if not a.dry_run:
        ok = sum(1 for r in records.values() if r["status"] == "ok")
        print(f"{ok}/{len(unique_media(DataStore()))} files indexed -> {INDEX_PATH}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
