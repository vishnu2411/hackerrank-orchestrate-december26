"""Fingerprint a dossier and keep verified decisions in a local SQLite cache.

fingerprint = sha256(canonical JSON of {dossier, prompt_version, model}).
Canonical JSON: sorted keys, no whitespace, UTF-8, floats as Python repr,
so the same evidence always hashes the same. A hit returns the stored
decision with zero API calls; only decisions marked verified are served.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
CACHE_PATH = CODE_DIR / ".cache" / "decisions.sqlite"


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def fingerprint(dossier: dict, prompt_version: str, model: str) -> str:
    payload = canonical_json({"dossier": dossier, "prompt_version": prompt_version, "model": model})
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class DecisionCache:
    def __init__(self, path: Path = CACHE_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.execute("""CREATE TABLE IF NOT EXISTS decisions (
            fingerprint TEXT PRIMARY KEY, case_id TEXT NOT NULL, prompt_version TEXT NOT NULL,
            model TEXT NOT NULL, decision_json TEXT NOT NULL, verified INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL)""")
        self.conn.execute("CREATE INDEX IF NOT EXISTS decisions_case ON decisions(case_id)")
        self.conn.commit()

    def get(self, fp: str) -> dict | None:
        """The stored decision if it exists and passed verification; else None (a miss)."""
        row = self.conn.execute("SELECT decision_json FROM decisions WHERE fingerprint = ? AND verified = 1",
                                (fp,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, fp: str, case_id: str, prompt_version: str, model: str, decision: dict, verified: bool) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO decisions VALUES (?, ?, ?, ?, ?, ?, ?)",
            (fp, case_id, prompt_version, model, json.dumps(decision, ensure_ascii=False), int(verified),
             datetime.now(timezone.utc).isoformat(timespec="seconds")))
        self.conn.commit()

    def get_or_compute(self, dossier: dict, prompt_version: str, model: str, compute, verify) -> tuple[dict, bool]:
        """Return (decision, from_cache). ``compute(dossier)`` runs only on a miss;
        ``verify(decision)`` decides whether the result is stored as verified."""
        fp = fingerprint(dossier, prompt_version, model)
        hit = self.get(fp)
        if hit is not None:
            return hit, True
        decision = compute(dossier)
        self.put(fp, dossier["request"]["case_id"], prompt_version, model, decision, bool(verify(decision)))
        return decision, False

    def close(self) -> None:
        self.conn.close()
