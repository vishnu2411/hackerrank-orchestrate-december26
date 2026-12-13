"""Audit (and optionally purge) non-live rows in the decision cache.

    python tools/cache_audit.py            # report rows for the 500 production case_ids
    python tools/cache_audit.py --purge    # delete OpenRouter/mock rows for those case_ids

A row is "non-live" when its model chain is an OpenRouter free model (":free"),
or names a mock/test endpoint. Rules-only rows (model "none") and live Meta rows
(e.g. "muse-ember-1.1") are kept. Exit code 0 only when no non-live row remains.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.cache import CACHE_PATH  # noqa: E402
from agent.data import DataStore  # noqa: E402

NON_LIVE = "(model LIKE '%:free%' OR model LIKE '%mock%' OR model LIKE '%test%')"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(CACHE_PATH))
    ap.add_argument("--purge", action="store_true")
    a = ap.parse_args(argv)
    if not Path(a.db).exists():
        print(f"no cache at {a.db}: 0 rows, 0 non-live rows")
        return 0
    ids = [r["case_id"] for r in DataStore().requests]
    con = sqlite3.connect(a.db)
    con.execute("CREATE TEMP TABLE prod (case_id TEXT PRIMARY KEY)")
    con.executemany("INSERT INTO prod VALUES (?)", [(i,) for i in ids])
    con.commit()
    q = "FROM decisions WHERE case_id IN (SELECT case_id FROM prod)"
    print(f"production case_ids: {len(ids)}")
    for model, version, n in con.execute(f"SELECT model, prompt_version, COUNT(*) {q} GROUP BY 1, 2 ORDER BY 1, 2"):
        print(f"  {n:4d} rows  model={model!r}  version={version!r}")
    has_queue = con.execute("SELECT 1 FROM sqlite_master WHERE name = 'review_queue'").fetchone()
    if a.purge:
        d = con.execute(f"DELETE {q} AND {NON_LIVE}").rowcount
        rq = 0
        if has_queue:  # queue rows have no model column: drop production entries left by non-live runs
            rq = con.execute("DELETE FROM review_queue WHERE case_id IN (SELECT case_id FROM prod) "
                             "AND audit_json LIKE '%:free%'").rowcount
        con.commit()
        print(f"purged {d} non-live decision rows and {rq} review-queue rows")
    left = con.execute(f"SELECT COUNT(*) {q} AND {NON_LIVE}").fetchone()[0]
    print(f"non-live (OpenRouter/mock) rows left for production case_ids: {left}")
    con.close()
    return 0 if left == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
