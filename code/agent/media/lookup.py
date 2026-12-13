"""Read-only access to the media index during case runs (no model calls)."""
from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

from ..data import DataStore
from .indexer import INDEX_PATH
from .schema import MediaRecord


class MediaLookup:
    def __init__(self, ds: DataStore, path: Path = INDEX_PATH):
        self.ds, self.path = ds, path

    @cached_property
    def records(self) -> dict[str, MediaRecord]:
        if not self.path.exists():
            return {}
        raw = json.loads(self.path.read_text(encoding="utf-8"))["records"]
        return {k: MediaRecord.model_validate(v) for k, v in raw.items()}

    def get(self, rel_path: str) -> MediaRecord | None:
        return self.records.get(rel_path)

    def for_ad(self, ad_id: str) -> list[MediaRecord]:
        """Records for an ad in carousel order; missing files are skipped."""
        return [r for m in self.ds.ad_media(ad_id) if (r := self.records.get(m.path))]

    def at(self, rel_path: str, start_s: float, end_s: float) -> list[dict]:
        """Timeline seconds overlapping [start_s, end_s), e.g. a video segment window."""
        rec = self.get(rel_path)
        if not rec or not rec.analysis:
            return []
        return [t.model_dump() for t in rec.analysis.timeline if start_s <= t.second < end_s or
                (t.second <= start_s < t.second + 1)]
