"""Read-only access to every source in dataset/.

All eight SQLite databases are ATTACHed to one in-memory connection, each
opened with SQLite's ``mode=ro`` URI flag, and the session is locked with
``PRAGMA query_only``. Table names are unique across the files, so queries
can join them directly (``SELECT ... FROM delivery_report JOIN ads USING (ad_id)``)
without naming the database. Source files are never copied or modified.
"""
from __future__ import annotations

import csv
import re
import sqlite3
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from urllib.parse import quote

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "dataset"

# alias -> file. The alias is also the single table inside each file.
DATABASES = {
    "ads": "ads.sqlite",
    "case_scopes": "case_scopes.sqlite",
    "delivery_report": "delivery_report.sqlite",
    "outcome_reports": "outcome_reports.sqlite",
    "secondary_reports": "secondary_reports.sqlite",
    "ad_limits": "ad_limits.sqlite",
    "ab_tests": "ab_tests.sqlite",
    "video_segment_metrics": "video_segment_metrics.sqlite",
}

MEDIA_TYPES = {".jpg": "image", ".jpeg": "image", ".png": "image", ".mp4": "video", ".mov": "video",
               ".mp3": "audio", ".wav": "audio", ".m4a": "audio"}


def split_media_path(value: str | None) -> list[str]:
    return [p.strip() for p in (value or "").splitlines() if p.strip()]


def _ro_uri(path: Path) -> str:
    return f"file:{quote(path.resolve().as_posix())}?mode=ro"


def connect_readonly(dataset_dir: Path = DATASET_DIR) -> sqlite3.Connection:
    """One connection with every database attached read-only."""
    conn = sqlite3.connect("file::memory:", uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    for alias, filename in DATABASES.items():
        path = dataset_dir / filename
        if not path.exists():
            raise FileNotFoundError(path)
        conn.execute("ATTACH DATABASE ? AS " + alias, (_ro_uri(path),))
    conn.execute("PRAGMA query_only = ON")
    return conn


@dataclass(frozen=True)
class Brief:
    campaign_id: str
    brand_slug: str
    title: str
    path: Path
    text: str


@dataclass(frozen=True)
class MediaFile:
    path: str          # relative to dataset/, as stored in ads.media_path
    kind: str          # image | video | audio | other
    exists: bool


@dataclass
class DataStore:
    """Single entry point for every input the agent reads."""

    dataset_dir: Path = DATASET_DIR
    conn: sqlite3.Connection = field(init=False)

    def __post_init__(self) -> None:
        self.conn = connect_readonly(self.dataset_dir)

    # ---- SQL ---------------------------------------------------------
    def query(self, sql: str, params: tuple | dict = ()) -> list[dict]:
        return [dict(r) for r in self.conn.execute(sql, params)]

    def one(self, sql: str, params: tuple | dict = ()) -> dict | None:
        row = self.conn.execute(sql, params).fetchone()
        return dict(row) if row else None

    def close(self) -> None:
        self.conn.close()

    # ---- CSV inputs --------------------------------------------------
    def _csv(self, name: str) -> list[dict]:
        with open(self.dataset_dir / name, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    @cached_property
    def requests(self) -> list[dict]:
        return self._csv("marketing_requests.csv")

    @cached_property
    def sample_requests(self) -> list[dict]:
        return self._csv("sample_marketing_requests.csv")

    @cached_property
    def sample_outputs(self) -> dict[str, dict]:
        return {r["case_id"]: r for r in self._csv("sample_output.csv")}

    @cached_property
    def output_header(self) -> list[str]:
        with open(self.dataset_dir / "output.csv", newline="", encoding="utf-8") as f:
            return next(csv.reader(f))

    # ---- Briefs ------------------------------------------------------
    @cached_property
    def briefs(self) -> dict[str, Brief]:
        out: dict[str, Brief] = {}
        for p in sorted((self.dataset_dir / "campaign_briefs").glob("*.md")):
            text = p.read_text(encoding="utf-8")
            m = re.search(r"campaign_\d+", text)
            if not m:
                raise ValueError(f"No campaign ID in {p.name}")
            title = text.splitlines()[0].lstrip("# ").strip() if text else p.stem
            out[m.group(0)] = Brief(m.group(0), p.stem, title, p, text)
        return out

    def brief(self, campaign_id: str) -> Brief:
        return self.briefs[campaign_id]

    # ---- Media -------------------------------------------------------
    @cached_property
    def media(self) -> dict[str, MediaFile]:
        """Every file under media/ plus every path the ad catalog references."""
        idx: dict[str, MediaFile] = {}
        root = self.dataset_dir / "media"
        for p in root.rglob("*"):
            if p.is_file():
                rel = p.relative_to(self.dataset_dir).as_posix()
                idx[rel] = MediaFile(rel, MEDIA_TYPES.get(p.suffix.lower(), "other"), True)
        for r in self.query("SELECT DISTINCT media_path FROM ads WHERE media_path <> ''"):
            for rel in split_media_path(r["media_path"]):
                if rel not in idx:
                    idx[rel] = MediaFile(rel, MEDIA_TYPES.get(Path(rel).suffix.lower(), "other"), False)
        return idx

    def ad_media(self, ad_id: str) -> list[MediaFile]:
        """Media for one ad, in carousel order. Carousel ads store several
        newline-separated paths in a single ads.media_path cell."""
        row = self.one("SELECT media_path FROM ads WHERE ad_id = ?", (ad_id,))
        return [self.media[p] for p in split_media_path(row["media_path"] if row else "")]

    def media_abspath(self, rel: str) -> Path:
        return self.dataset_dir / rel

    # ---- Inventory ---------------------------------------------------
    def inventory(self) -> dict:
        tables = {a: self.one(f"SELECT COUNT(*) AS n FROM {a}.{a}")["n"] for a in DATABASES}
        kinds: dict[str, int] = {}
        for m in self.media.values():
            kinds[m.kind] = kinds.get(m.kind, 0) + 1
        return {
            "tables": tables,
            "requests": len(self.requests),
            "sample_requests": len(self.sample_requests),
            "sample_outputs": len(self.sample_outputs),
            "briefs": len(self.briefs),
            "media_by_kind": kinds,
            "media_missing": sorted(m.path for m in self.media.values() if not m.exists),
        }
