"""FFmpeg / ffprobe helpers and local faster-whisper transcription."""
from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

from .schema import AudioCue, ProbeInfo


def _need(tool: str) -> str:
    exe = shutil.which(tool)
    if not exe:
        try:  # pip package that downloads static ffmpeg/ffprobe builds on first use
            import static_ffmpeg
            static_ffmpeg.add_paths(weak=True)
            exe = shutil.which(tool)
        except ImportError:
            pass
    if not exe:
        raise RuntimeError(f"{tool} not found; run `pip install static-ffmpeg` or install FFmpeg on PATH")
    return exe


def probe(path: Path) -> ProbeInfo:
    out = subprocess.run(
        [_need("ffprobe"), "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
        capture_output=True, text=True, check=True).stdout
    data = json.loads(out)
    info = ProbeInfo(bytes=path.stat().st_size)
    for s in data.get("streams", []):
        if s.get("codec_type") == "video" and info.width is None:
            info.width, info.height = s.get("width"), s.get("height")
            num, _, den = (s.get("avg_frame_rate") or "0/1").partition("/")
            if den and float(den):
                info.fps = round(float(num) / float(den), 3)
        elif s.get("codec_type") == "audio":
            info.has_audio = True
    dur = (data.get("format") or {}).get("duration")
    if dur and info.fps:  # still images report a duration too; only keep it for real video
        info.duration_s = round(float(dur), 3)
    return info


def frame_times(duration_s: float, interval_s: float = 1.0, max_frames: int = 60) -> list[float]:
    """Timestamps to sample: every ``interval_s`` from 0, plus the closing frame.

    If that exceeds ``max_frames`` the interval is widened to fit; the opening
    (0 s) and closing frames are always kept.
    """
    if duration_s <= 0:
        return [0.0]
    last = max(0.0, round(duration_s - 0.1, 2))  # a frame that still decodes near the end
    n = int(duration_s // interval_s) + 1
    if n + 1 > max_frames:
        interval_s = duration_s / max(1, max_frames - 2)
    times = [round(i * interval_s, 2) for i in range(int(duration_s // interval_s) + 1) if i * interval_s < last]
    if not times or last - times[-1] > 0.25:
        times.append(last)
    return times[:max_frames]


def frame_at(path: Path, t: float, width: int = 640) -> bytes:
    """One JPEG frame at ``t`` seconds (accurate seek)."""
    out = subprocess.run(
        [_need("ffmpeg"), "-v", "error", "-i", str(path), "-ss", f"{t:.3f}", "-frames:v", "1",
         "-vf", f"scale='min({width},iw)':-2", "-q:v", "4", "-f", "image2", "-c:v", "mjpeg", "pipe:1"],
        capture_output=True, check=True).stdout
    if not out:
        raise RuntimeError(f"no frame decoded at {t}s in {path.name}")
    return out


def sample_frames(path: Path, duration_s: float, interval_s: float = 1.0, max_frames: int = 60,
                  width: int = 640) -> list[tuple[float, bytes]]:
    """(timestamp_s, jpeg_bytes) for each sampled time."""
    return [(t, frame_at(path, t, width)) for t in frame_times(duration_s, interval_s, max_frames)]


def mmss(t: float) -> str:
    whole = int(t)
    frac = t - whole
    base = f"{whole // 60:02d}:{whole % 60:02d}"
    return base if frac < 0.05 else f"{base}.{int(round(frac * 10)) % 10}"


def extract_audio_wav(path: Path, dest: Path) -> Path:
    subprocess.run([_need("ffmpeg"), "-v", "error", "-y", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000",
                    "-f", "wav", str(dest)], check=True)
    return dest


def trim_video(path: Path, seconds: float, dest: Path) -> Path:
    """Re-encode the first ``seconds`` (for models with a length limit)."""
    subprocess.run([_need("ffmpeg"), "-v", "error", "-y", "-i", str(path), "-t", str(seconds),
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-c:a", "aac", str(dest)], check=True)
    return dest


@lru_cache(maxsize=1)
def _whisper():
    from faster_whisper import WhisperModel  # imported lazily: heavy
    return WhisperModel(os.getenv("WHISPER_MODEL", "small"), device=os.getenv("WHISPER_DEVICE", "cpu"),
                        compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "int8"))


def transcribe(path: Path) -> list[AudioCue]:
    """Local speech transcription with segment timestamps."""
    with tempfile.TemporaryDirectory() as tmp:
        wav = extract_audio_wav(path, Path(tmp) / "a.wav")
        segments, _ = _whisper().transcribe(str(wav), vad_filter=True, word_timestamps=False)
        return [AudioCue(kind="speech", text=s.text.strip(), start_s=round(s.start, 2), end_s=round(s.end, 2))
                for s in segments if s.text.strip()]


def data_url(mime: str, blob: bytes) -> str:
    return f"data:{mime};base64,{base64.b64encode(blob).decode()}"
