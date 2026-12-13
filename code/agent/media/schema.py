"""Pydantic v2 schema for one inspected creative file.

``MediaAnalysis`` is what the model must return. ``MediaRecord`` wraps it with
facts we measure ourselves (hash, probe data, which model answered, tokens).
Times are seconds from the start of the original file, matching the
video_segment_metrics convention (milliseconds there, seconds here).
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Base(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)


class ProductAttribute(_Base):
    name: str = Field(description="Product or object as shown, e.g. 'white sneaker', 'wall-anchoring kit'.")
    colors: list[str] = Field(default_factory=list, description="Visible colors, most prominent first.")
    finish: Optional[str] = Field(None, description="Surface finish, e.g. matte, glossy, leatherette, brushed metal.")
    item_count: Optional[int] = Field(None, ge=0, description="How many of this item are visible; null if unclear.")
    first_seen_s: Optional[float] = Field(None, ge=0, description="Video only: first second the item is visible.")
    notes: Optional[str] = Field(None, description="SKU, size, packaging or other distinguishing detail.")


class OnScreenText(_Base):
    text: str = Field(description="Verbatim text, keeping spelling, case, prices and punctuation.")
    start_s: Optional[float] = Field(None, ge=0, description="Video only.")
    end_s: Optional[float] = Field(None, ge=0, description="Video only.")
    location: Optional[str] = Field(None, description="Where it appears, e.g. top banner, button, product label.")


class UIState(_Base):
    description: str = Field(description="Software or app screen state, e.g. 'cart with pickup time selector open'.")
    app_or_site: Optional[str] = None
    start_s: Optional[float] = Field(None, ge=0)
    end_s: Optional[float] = Field(None, ge=0)


class AudioCue(_Base):
    kind: Literal["speech", "music", "sound_effect", "silence", "other"]
    text: Optional[str] = Field(None, description="Verbatim words for speech or sung lyrics.")
    start_s: float = Field(ge=0)
    end_s: float = Field(ge=0)


class TimelineSecond(_Base):
    """One entry per sampled frame: what a viewer sees at that second."""
    second: int = Field(ge=0)
    scene: str = Field(description="What is on screen during this second.")
    framing: Optional[str] = Field(None, description="Camera framing: close-up, medium, wide, overhead, screen recording...")
    products_visible: list[str] = Field(default_factory=list)
    on_screen_text: list[str] = Field(default_factory=list, description="Verbatim text visible this second.")
    ui_state: Optional[str] = None
    audio: Optional[str] = Field(None, description="Speech or sound heard this second.")


class MediaAnalysis(_Base):
    """What the vision model returns for one file."""
    summary: str = Field(description="Two or three sentences on what the creative shows and its message.")
    framing: Optional[str] = Field(None, description="Overall camera framing / composition.")
    background: Optional[str] = None
    people: list[str] = Field(default_factory=list, description="People shown, described without identifying them.")
    products: list[ProductAttribute] = Field(default_factory=list)
    on_screen_text: list[OnScreenText] = Field(default_factory=list)
    ui_states: list[UIState] = Field(default_factory=list)
    audio_cues: list[AudioCue] = Field(default_factory=list)
    timeline: list[TimelineSecond] = Field(default_factory=list, description="Video only: one entry per second.")
    call_to_action: Optional[str] = Field(None, description="Verbatim CTA shown or spoken, if any.")
    product_first_shown_s: Optional[float] = Field(None, ge=0, description="Video only: second the product first appears.")

    @model_validator(mode="after")
    def _ordered(self) -> "MediaAnalysis":
        self.timeline.sort(key=lambda t: t.second)
        for c in self.audio_cues:
            if c.end_s < c.start_s:
                c.end_s = c.start_s
        return self


class ProbeInfo(_Base):
    width: Optional[int] = None
    height: Optional[int] = None
    duration_s: Optional[float] = None
    fps: Optional[float] = None
    has_audio: bool = False
    bytes: int = 0


class CallUsage(_Base):
    model: str
    ok: bool
    input_tokens: int = 0
    output_tokens: int = 0
    error: Optional[str] = None


class MediaRecord(_Base):
    path: str
    sha256: str
    kind: Literal["image", "video", "audio", "other"]
    ad_ids: list[str]
    probe: ProbeInfo
    analysis: Optional[MediaAnalysis] = None
    model: Optional[str] = Field(None, description="OpenRouter model that produced the analysis.")
    input_mode: Optional[str] = Field(None, description="frames (video as timestamped JPEGs) | image")
    frames_sampled: int = 0
    transcript_source: Optional[Literal["model", "faster-whisper"]] = None
    calls: list[CallUsage] = Field(default_factory=list)
    status: Literal["ok", "failed", "pending"] = "pending"
    error: Optional[str] = None
    processed_at: Optional[str] = None
