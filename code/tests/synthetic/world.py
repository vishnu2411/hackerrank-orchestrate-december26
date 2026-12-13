"""Build a throwaway dataset/ folder that uses the real table schemas.

Schemas (including CHECK constraints) are copied from the real SQLite files,
so a fixture that would be impossible in the real data fails at insert time.
"""
from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

REAL = Path(__file__).resolve().parents[3] / "dataset"
DBS = ["ads", "case_scopes", "delivery_report", "outcome_reports", "secondary_reports",
       "ad_limits", "ab_tests", "video_segment_metrics"]
CAMPAIGN = "campaign_99"


def _schema(name: str) -> str:
    with sqlite3.connect(f"file:{REAL / (name + '.sqlite')}?mode=ro", uri=True) as c:
        return c.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()[0]


class World:
    def __init__(self, root: Path):
        self.dir = root / "dataset"
        (self.dir / "campaign_briefs").mkdir(parents=True)
        (self.dir / "media").mkdir()
        self.conns = {}
        for n in DBS:
            c = sqlite3.connect(self.dir / f"{n}.sqlite")
            c.execute(_schema(n))
            self.conns[n] = c
        self.requests: list[dict] = []
        self.media_records: dict[str, dict] = {}
        (self.dir / "campaign_briefs" / "synthetic.md").write_text(
            f"# Synthetic · trap fixtures\n\n- **Campaign ID** `{CAMPAIGN}`\n", encoding="utf-8")
        self._n = 0

    def _id(self, prefix: str) -> str:
        self._n += 1
        return f"{prefix}_{9000 + self._n}"

    def _ins(self, table: str, **row) -> None:
        cols = ",".join(row)
        self.conns[table].execute(f"INSERT INTO {table} ({cols}) VALUES ({','.join('?' * len(row))})",
                                  tuple(row.values()))

    # ---- rows -----------------------------------------------------------
    def request(self, case_id, *, budget, as_of, deadline, objective="cost_per_outcome",
                success_event="qualified_order", secondary_metric="return_rate", op="<=", limit=10,
                question="", outcome_value_usd=None, incentive_cost_usd=None):
        r = dict(case_id=case_id, campaign_id=CAMPAIGN, question=question, as_of=as_of,
                 decision_deadline=deadline, budget_usd=budget, objective=objective,
                 success_event=success_event, outcome_value_usd=outcome_value_usd,
                 incentive_cost_usd=incentive_cost_usd, secondary_metric=secondary_metric,
                 secondary_operator=op, secondary_limit_pct=limit)
        self.requests.append(r)
        return r

    def scope(self, scope_id, case_id, *, cap=None, eligible=1, region="Test City"):
        self._ins("case_scopes", scope_id=scope_id, case_id=case_id, country="US", region=region,
                  audience="test audience", platform="Facebook", channel="facebook_feed", device="mobile",
                  os="iOS", language="en-US", age_band="18+", eligible=eligible, max_spend_usd=cap)

    def ad(self, ad_id, *, media_path="", copy="Synthetic ad copy.", cta="Shop Now"):
        self._ins("ads", ad_id=ad_id, campaign_id=CAMPAIGN, ad_copy=copy, cta=cta, media_path=media_path,
                  ad_source="campaign", brand="Synthetic")

    def delivery(self, delivery_id, scope_id, ad_id, *, date, spend, clicks=200, impressions=8000):
        self._ins("delivery_report", delivery_id=delivery_id, scope_id=scope_id, delivery_date=date,
                  impressions=impressions, clicks=clicks, interactions=None, video_starts=None,
                  spend_usd=spend, ad_id=ad_id)

    def outcome(self, delivery_id, count, *, reported_on, event="qualified_order", stage="outcome",
                settles_on=None, definition=None, report_id=None):
        rid = report_id or self._id("outcome-report")
        self._ins("outcome_reports", report_id=rid, delivery_id=delivery_id, event=event, stage=stage,
                  count=count, reported_on=reported_on, settles_on=settles_on, measurement_definition=definition)
        return rid

    def secondary(self, delivery_id, num, den, *, reported_on, metric="return_rate", window=7, settles_on=None):
        rid = self._id("secondary-report")
        self._ins("secondary_reports", report_id=rid, delivery_id=delivery_id, metric=metric, numerator=num,
                  denominator=den, window_days=window, reported_on=reported_on, settles_on=settles_on)
        return rid

    def limit(self, scope_id, ad_id, *, max_spend, on, reason, reported_on=None, capacity=None):
        lid = self._id("ad-limit")
        self._ins("ad_limits", limit_id=lid, scope_id=scope_id, ad_id=ad_id, max_spend_usd=max_spend,
                  remaining_capacity=capacity, effective_on=on, reported_on=reported_on or on, reason=reason)
        return lid

    def media(self, rel_path: str, analysis: dict, ad_ids: list[str]):
        """A pre-built media-index record (stands in for the offline model pass)."""
        p = self.dir / rel_path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"\xff\xd8synthetic\xff\xd9")
        self.media_records[rel_path] = {
            "path": rel_path, "sha256": "synthetic", "kind": "image", "ad_ids": ad_ids,
            "probe": {"width": 640, "height": 640}, "analysis": analysis, "model": "synthetic",
            "input_mode": "image", "status": "ok"}

    # ---- finish -----------------------------------------------------------
    def build(self) -> Path:
        for c in self.conns.values():
            c.commit()
            c.close()
        with open(REAL / "marketing_requests.csv", newline="", encoding="utf-8") as f:
            header = next(csv.reader(f))
        for name, rows in (("marketing_requests.csv", self.requests), ("sample_marketing_requests.csv", [])):
            with open(self.dir / name, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=header)
                w.writeheader()
                w.writerows(rows)
        (self.dir / "sample_output.csv").write_text((REAL / "output.csv").read_text(encoding="utf-8"), encoding="utf-8")
        (self.dir / "output.csv").write_text((REAL / "output.csv").read_text(encoding="utf-8"), encoding="utf-8")
        (self.dir.parent / "media_index.json").write_text(
            json.dumps({"version": 1, "records": self.media_records}), encoding="utf-8")
        return self.dir
