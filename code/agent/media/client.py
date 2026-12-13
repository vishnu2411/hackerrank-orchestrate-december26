"""OpenRouter vision client with an ordered model fallback chain.

Only image_url and text parts are ever sent. Videos are pre-cut into
timestamped JPEG frames and their audio is transcribed locally, because the
models did not analyse native video blocks.

Each model's accepted inputs come from OpenRouter's /models metadata
(architecture.input_modalities), cached locally. Overrides in
MODEL_OVERRIDES apply on top (e.g. Gemma's 60-second video limit).
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from ..llm.gateway import OpenRouterGateway, QuotaExhausted, assert_free

from .schema import CallUsage, MediaAnalysis

DEFAULT_CHAIN = [
    "meta/muse-ember-1.1:free",
    "google/gemma-4-26b-a4b-it:free",
    "nvidia/nemotron-3.5-super-vl:free",
]

# Per-model overrides on top of /models metadata (none needed now that video
# is always sent as image frames).
MODEL_OVERRIDES: dict[str, dict] = {}


@dataclass
class ModelCaps:
    id: str
    inputs: set[str] = field(default_factory=lambda: {"text", "image"})
    known: bool = False  # False when /models did not list it

    @property
    def image(self) -> bool:
        return "image" in self.inputs


class AllModelsFailed(RuntimeError):
    def __init__(self, calls: list[CallUsage]):
        super().__init__("; ".join(f"{c.model}: {c.error}" for c in calls))
        self.calls = calls


def _extract_json(text: str) -> dict:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if fence:
        text = fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in response")
    return json.loads(text[start:end + 1])


class VisionClient:
    def __init__(self, chain: list[str] | None = None, cache_dir: Path | None = None, gateway=None):
        env_chain = [m.strip() for m in os.getenv("MEDIA_MODELS", "").split(",") if m.strip()]
        self.chain = chain or env_chain or DEFAULT_CHAIN
        assert_free(self.chain)  # fail before any network call
        self.cache_dir = cache_dir
        self.gateway = gateway or OpenRouterGateway(self.chain, provider=os.getenv("MEDIA_PROVIDER", "openrouter"))
        self.client = self.gateway.client
        self.caps = {m: self._caps(m) for m in self.chain}
        assert_free(self.chain, self._meta)  # and again against live pricing

    # -- capabilities ---------------------------------------------------
    def _models_meta(self) -> dict[str, dict]:
        cache = self.cache_dir / "openrouter_models.json" if self.cache_dir else None
        if cache and cache.exists() and time.time() - cache.stat().st_mtime < 86400:
            return json.loads(cache.read_text())
        try:
            data = {m["id"]: m for m in self.client.models.list().model_dump()["data"]}
        except Exception:
            return json.loads(cache.read_text()) if cache and cache.exists() else {}
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(data))
        return data

    def _caps(self, model: str) -> ModelCaps:
        meta = getattr(self, "_meta", None)
        if meta is None:
            meta = self._meta = self._models_meta()
        caps = ModelCaps(id=model)
        m = meta.get(model)
        if m:
            caps.known = True
            caps.inputs = set((m.get("architecture") or {}).get("input_modalities") or ["text", "image"])
        for k, v in MODEL_OVERRIDES.get(model, {}).items():
            setattr(caps, k, v)
        return caps

    # -- calling --------------------------------------------------------
    def analyze(self, build_messages) -> tuple[MediaAnalysis, str, list[CallUsage], dict]:
        """``build_messages(caps)`` returns (messages, plan) for a model.

        Tries each free model in order. The gateway handles quota, pacing and
        transient retries; any other failure moves on to the next model, and
        invalid JSON gets one repair turn. QuotaExhausted stops the run.
        """
        calls: list[CallUsage] = []
        for model in self.chain:
            caps = self.caps[model]
            try:
                messages, plan = build_messages(caps)
            except Exception as e:  # e.g. asset can't be shaped for this model
                calls.append(CallUsage(model=model, ok=False, error=f"prepare: {e}"))
                continue
            repaired = False
            while True:
                try:
                    resp = self.gateway.chat(
                        model, messages, temperature=0,
                        max_tokens=int(os.getenv("MEDIA_MAX_OUTPUT_TOKENS", "8000")),
                        response_format={"type": "json_object"})
                except QuotaExhausted:
                    raise
                except Exception as e:
                    calls.append(CallUsage(model=model, ok=False, error=f"{type(e).__name__}: {str(e)[:200]}"))
                    break
                u = resp.usage
                call = CallUsage(model=model, ok=False, input_tokens=getattr(u, "prompt_tokens", 0) or 0,
                                 output_tokens=getattr(u, "completion_tokens", 0) or 0)
                calls.append(call)
                text = (resp.choices[0].message.content or "") if resp.choices else ""
                try:
                    analysis = MediaAnalysis.model_validate(_extract_json(text))
                    call.ok = True
                    return analysis, model, calls, plan
                except (ValueError, ValidationError) as e:
                    call.error = f"invalid output: {str(e)[:300]}"
                    if repaired:
                        break
                    repaired = True
                    messages = messages + [
                        {"role": "assistant", "content": text[:20000]},
                        {"role": "user", "content": "That did not validate against the schema: "
                         f"{str(e)[:1500]}\nReturn only the corrected JSON object."},
                    ]
        raise AllModelsFailed(calls)
