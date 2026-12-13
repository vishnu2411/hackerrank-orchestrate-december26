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


def sample_frames(path: Path, fps: float = 1.0, max_frames: int = 60, width: int = 640) -> list[tuple[float, bytes]]:
    """JPEG frames at ``fps``; returns (timestamp_s, jpeg_bytes). Frame i is at i/fps seconds."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [_need("ffmpeg"), "-v", "error", "-i", str(path), "-vf", f"fps={fps},scale={width}:-2",
             "-frames:v", str(max_frames), "-q:v", "4", str(Path(tmp) / "f_%05d.jpg")],
            check=True)
        files = sorted(Path(tmp).glob("f_*.jpg"))
        return [(round(i / fps, 3), f.read_bytes()) for i, f in enumerate(files)]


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
