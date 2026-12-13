"""Temporal-safe case dossier: every record a decision may use, flagged and pre-computed.

    dossier = build_dossier(ds, request, media)   # plain JSON-able dict

The cutoff is enforced inside SQL: outcome, secondary, limit, A/B and
video-segment rows with reported_on > as_of, and deliveries dated after
as_of, never leave the database. Raw rows are kept as they are; derived
fields are added under names starting with ``is_``/``flags`` or in the
``metrics`` and ``placements`` sections, so the model never divides.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .data import DataStore
from .flags import AB_ASSIGNMENT, LIMIT_REASON, OUTCOME_DEFINITION, tag
from .limits import finance_contribution, question_contributions, question_incentive, select_limit

DOSSIER_VERSION = "1"


# ---------------------------------------------------------------- helpers --
def _df(ds: DataStore, sql: str, params: dict) -> pd.DataFrame:
    return pd.read_sql_query(sql, ds.conn, params=params)


def _num(x) -> float | None:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        x = float(x)
    return x


def _records(df: pd.DataFrame) -> list[dict]:
    df = df.astype(object).where(pd.notna(df), None)
    return [{k: _num(v) for k, v in r.items()} for r in df.to_dict("records")]


def _r2(x) -> float | None:
    return None if x is None else round(float(x), 2)


def _opt(v):
    """CSV cell -> float or None."""
    if v is None or v == "":
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def normalize_request(req: dict) -> dict:
    out = dict(req)
    for k in ("budget_usd", "outcome_value_usd", "incentive_cost_usd", "secondary_limit_pct"):
        out[k] = _opt(req.get(k))
    if out["incentive_cost_usd"] is None and question_incentive(req.get("question")) is not None:
        out["incentive_cost_usd"] = question_incentive(req.get("question"))
        out["incentive_source"] = "request_text"
    return out


def meets(value: float | None, op: str, limit: float | None) -> bool | None:
    if value is None or limit is None:
        return None
    return value <= limit if op == "<=" else value >= limit if op == ">=" else None


# ----------------------------------------------------------------- SQL ---
SQL_SCOPES = """
SELECT s.* FROM case_scopes s WHERE s.case_id = :case_id
UNION
SELECT s.* FROM case_scopes s
 WHERE s.case_id IS NULL AND s.scope_id IN (
   SELECT d.scope_id FROM delivery_report d JOIN ads a USING (ad_id)
    WHERE a.campaign_id = :campaign_id AND a.ad_source = 'peer')
ORDER BY scope_id"""

SQL_ADS = "SELECT * FROM ads WHERE campaign_id = :campaign_id ORDER BY ad_id"

# Deliveries in the case's scopes, plus peer benchmark deliveries for this campaign.
SQL_DELIVERIES = """
SELECT d.* FROM delivery_report d
 WHERE d.delivery_date <= :as_of AND (
   d.scope_id IN (SELECT scope_id FROM case_scopes WHERE case_id = :case_id)
   OR (d.ad_id IN (SELECT ad_id FROM ads WHERE campaign_id = :campaign_id AND ad_source = 'peer')
       AND d.scope_id IN (SELECT scope_id FROM case_scopes WHERE case_id IS NULL)))
ORDER BY d.delivery_id"""

SQL_OUTCOMES = """SELECT * FROM outcome_reports
 WHERE reported_on <= :as_of AND delivery_id IN ({ids}) ORDER BY delivery_id, reported_on, report_id"""
SQL_SECONDARY = """SELECT * FROM secondary_reports
 WHERE reported_on <= :as_of AND delivery_id IN ({ids}) ORDER BY delivery_id, reported_on, report_id"""
SQL_SEGMENTS = """SELECT * FROM video_segment_metrics
 WHERE reported_on <= :as_of AND delivery_id IN ({ids}) ORDER BY delivery_id, segment_start_ms"""
SQL_LIMITS = """SELECT * FROM ad_limits
 WHERE reported_on <= :as_of AND scope_id IN (SELECT scope_id FROM case_scopes WHERE case_id = :case_id)
 ORDER BY scope_id, ad_id, reported_on, effective_on, limit_id"""
# Whole comparisons that touch the case's deliveries, still cut at as_of.
SQL_AB = """SELECT * FROM ab_tests
 WHERE reported_on <= :as_of AND comparison_id IN (
   SELECT comparison_id FROM ab_tests WHERE delivery_id IN ({ids}))
 ORDER BY comparison_id, arm_id, delivery_id"""

SQL_HIDDEN = """SELECT
 (SELECT COUNT(*) FROM outcome_reports WHERE reported_on > :as_of AND delivery_id IN ({ids})) AS outcome_reports,
 (SELECT COUNT(*) FROM secondary_reports WHERE reported_on > :as_of AND delivery_id IN ({ids})) AS secondary_reports,
 (SELECT COUNT(*) FROM ad_limits WHERE reported_on > :as_of
     AND scope_id IN (SELECT scope_id FROM case_scopes WHERE case_id = :case_id)) AS ad_limits,
 (SELECT COUNT(*) FROM ab_tests WHERE reported_on > :as_of AND delivery_id IN ({ids})) AS ab_tests,
 (SELECT COUNT(*) FROM video_segment_metrics WHERE reported_on > :as_of AND delivery_id IN ({ids})) AS video_segments,
 (SELECT COUNT(*) FROM delivery_report WHERE delivery_date > :as_of
     AND scope_id IN (SELECT scope_id FROM case_scopes WHERE case_id = :case_id)) AS deliveries"""


def _in(ids: list[str]) -> tuple[str, dict]:
    names = {f"id{i}": v for i, v in enumerate(ids)}
    return (",".join(f":{k}" for k in names) or "NULL"), names


# --------------------------------------------------------------- builder ---
def build_dossier(ds: DataStore, request: dict, media=None) -> dict[str, Any]:
    req = normalize_request(request)
    p = {"case_id": req["case_id"], "campaign_id": req["campaign_id"], "as_of": req["as_of"]}

    scopes = _df(ds, SQL_SCOPES, p)
    ads = _df(ds, SQL_ADS, p)
    deliv = _df(ds, SQL_DELIVERIES, p)
    ids_sql, ids_p = _in(deliv.delivery_id.tolist())
    q = {**p, **ids_p}
    outcomes = _df(ds, SQL_OUTCOMES.format(ids=ids_sql), q)
    secondary = _df(ds, SQL_SECONDARY.format(ids=ids_sql), q)
    segments = _df(ds, SQL_SEGMENTS.format(ids=ids_sql), q)
    limits = _df(ds, SQL_LIMITS, p)
    ab = _df(ds, SQL_AB.format(ids=ids_sql), q)

    as_of = req["as_of"]
    case_scope_ids = set(scopes.loc[scopes.case_id == req["case_id"], "scope_id"])
    ad_source = dict(zip(ads.ad_id, ads.ad_source))

    # --- scopes / deliveries ------------------------------------------------
    scopes["is_case_scope"] = scopes.scope_id.isin(case_scope_ids)
    scopes["is_peer_scope"] = scopes.case_id.isna()
    deliv["ad_source"] = deliv.ad_id.map(ad_source)
    deliv["is_peer_benchmark"] = deliv.ad_source.eq("peer") | ~deliv.scope_id.isin(case_scope_ids)
    elig = dict(zip(scopes.scope_id, scopes.eligible))
    deliv["is_eligible_placement"] = (deliv.scope_id.map(elig).eq(1) & deliv.ad_source.eq("campaign")
                                      & deliv.scope_id.isin(case_scope_ids))

    # --- outcome rows ---------------------------------------------------------
    outcomes["is_success_event"] = outcomes.stage.eq("outcome") & outcomes.event.eq(req["success_event"])
    outcomes["is_pending"] = outcomes["count"].isna()
    outcomes["is_pending_past_cutoff"] = outcomes.is_pending & (outcomes.settles_on > as_of)
    outcomes["flags"] = outcomes.measurement_definition.map(lambda t: tag(t, OUTCOME_DEFINITION))
    succ = outcomes[outcomes.is_success_event]
    n_rows = succ.groupby("delivery_id").size()
    outcomes["delivery_has_multiple_outcome_rows"] = outcomes.delivery_id.map(n_rows).fillna(0).gt(1)
    latest_outcome = succ.sort_values(["reported_on", "report_id"]).groupby("delivery_id").tail(1).set_index("delivery_id")
    outcomes["is_latest_for_delivery"] = outcomes.report_id.isin(latest_outcome.report_id)
    outcomes["is_overdue_pending"] = outcomes.is_latest_for_delivery & outcomes.is_pending & (outcomes.settles_on <= as_of)

    # --- secondary rows --------------------------------------------------------
    secondary["is_guardrail_metric"] = secondary.metric.eq(req["secondary_metric"])
    secondary["is_pending"] = secondary.numerator.isna()
    secondary["is_pending_past_cutoff"] = secondary.is_pending & (secondary.settles_on > as_of)
    secondary["rate_pct"] = np.where(secondary.numerator.notna() & secondary.denominator.gt(0),
                                     (secondary.numerator / secondary.denominator.where(secondary.denominator > 0) * 100).round(2),
                                     np.nan)
    guard = secondary[secondary.is_guardrail_metric]
    latest_sec = guard.sort_values(["reported_on", "report_id"]).groupby("delivery_id").tail(1).set_index("delivery_id")
    secondary["is_latest_for_delivery"] = secondary.report_id.isin(latest_sec.report_id)

    # --- limits -----------------------------------------------------------------
    limits["is_effective_after_cutoff"] = limits.effective_on > as_of
    limits["flags"] = limits.reason.map(lambda t: tag(t, LIMIT_REASON))
    limits["is_zero_cap"] = limits.max_spend_usd.eq(0)
    nlim = limits.groupby(["scope_id", "ad_id"]).size()
    limits["pair_has_multiple_limits"] = [nlim[(s, a)] > 1 for s, a in zip(limits.scope_id, limits.ad_id)]

    # --- A/B ---------------------------------------------------------------------
    ab["flags"] = ab.assignment_method.map(lambda t: tag(t, AB_ASSIGNMENT))
    comparisons = []
    for cid, g in ab.groupby("comparison_id", sort=True):
        f = set().union(*g["flags"])
        arms = {a: sorted(gg.delivery_id) for a, gg in g.groupby("arm_id")}
        multi = any(len(v) > 1 for v in arms.values())
        comparisons.append({
            "comparison_id": cid, "arms": arms, "reported_on": g.reported_on.max(),
            "has_leakage": "leakage" in f,
            "multi_delivery_arm": multi,
            "pooling_allowed": multi and "pooling_ok" in f and not f & {"leakage", "verification_open"},
            # several deliveries in an arm, but nothing says the rosters were disjoint
            "pooling_unverified": multi and not f & {"pooling_ok", "leakage", "verification_open"},
            "flags": sorted(f)})

    # --- contribution per qualifying outcome, per (ad, scope) ------------------------
    # request column -> active signed finance limit -> request prose effective by as_of
    q_vals = question_contributions(req.get("question"), as_of, req["case_id"])
    lim_recs = _records(limits)
    contributions = []
    for ad_id, scope_id in sorted(set(zip(deliv.ad_id, deliv.scope_id)) | set(zip(limits.ad_id, limits.scope_id))):
        if scope_id not in case_scope_ids:
            continue
        if req.get("outcome_value_usd") is not None:
            c = {"value_usd": req["outcome_value_usd"], "source_id": req["case_id"], "source": "request_column",
                 "before_incentive": True}
        else:
            lim, _ = select_limit([l for l in lim_recs if l["ad_id"] == ad_id and l["scope_id"] == scope_id], as_of)
            c = finance_contribution(lim) or q_vals.get(ad_id)
        if c:
            contributions.append({"ad_id": ad_id, "scope_id": scope_id, **c})
    contrib = {(c["ad_id"], c["scope_id"]): c for c in contributions}

    # --- per-delivery metrics ------------------------------------------------------
    incentive = req.get("incentive_cost_usd") or 0.0
    metrics = []
    for d in deliv.itertuples(index=False):
        lo = latest_outcome.loc[d.delivery_id] if d.delivery_id in latest_outcome.index else None
        ls = latest_sec.loc[d.delivery_id] if d.delivery_id in latest_sec.index else None
        m = {"delivery_id": d.delivery_id, "ad_id": d.ad_id, "scope_id": d.scope_id, "spend_usd": _r2(d.spend_usd),
             "impressions": int(d.impressions), "clicks": int(d.clicks),
             "ctr_pct": _r2(d.clicks / d.impressions * 100) if d.impressions else None,
             "outcome_report_id": None, "outcomes": None, "outcome_status": "unavailable"}
        if lo is not None:
            m["outcome_report_id"] = lo.report_id
            if pd.isna(lo["count"]):
                m["outcome_status"] = "pending"
                m["outcome_settles_on"] = lo.settles_on
            else:
                m["outcomes"] = int(lo["count"])
                m["outcome_status"] = "confirmed"
        n = m["outcomes"]
        if m["outcome_status"] == "confirmed":
            m["cvr_pct"] = _r2(n / d.clicks * 100) if d.clicks else None
            m["cost_per_outcome"] = _r2(d.spend_usd / n) if n else None
            m["cost_per_outcome_status"] = "confirmed" if n else "unavailable"
            c = contrib.get((d.ad_id, d.scope_id))
            if c is not None:
                value = c["value_usd"]
                net = n * (value - (incentive if c["before_incentive"] else 0.0)) - d.spend_usd
                m["net_value_usd"] = _r2(net)
                m["net_per_dollar"] = _r2(net / d.spend_usd) if d.spend_usd else None
        else:
            m["cost_per_outcome"] = None
            m["cost_per_outcome_status"] = m["outcome_status"]
        if ls is not None:
            m["secondary_report_id"] = ls.report_id
            m["secondary_numerator"] = _num(ls.numerator) if pd.notna(ls.numerator) else None
            m["secondary_denominator"] = _num(ls.denominator) if pd.notna(ls.denominator) else None
            m["secondary_window_days"] = int(ls.window_days)
            if pd.isna(ls.numerator):
                m["secondary_status"], m["secondary_rate_pct"] = "pending", None
                m["secondary_settles_on"] = ls.settles_on
            elif not ls.denominator:
                m["secondary_status"], m["secondary_rate_pct"] = "unavailable", None
            else:
                m["secondary_status"], m["secondary_rate_pct"] = "confirmed", _r2(ls.numerator / ls.denominator * 100)
        else:
            m["secondary_status"], m["secondary_rate_pct"] = "unavailable", None
        m["secondary_meets_limit"] = meets(m["secondary_rate_pct"], req["secondary_operator"], req["secondary_limit_pct"])
        m["is_eligible_placement"] = bool(d.is_eligible_placement)
        m["is_peer_benchmark"] = bool(d.is_peer_benchmark)
        metrics.append(m)

    # --- placements: (ad, scope) pairs a plan could fund ------------------------------
    placements = []
    pairs = sorted(set(zip(deliv.ad_id, deliv.scope_id)) | set(zip(limits.ad_id, limits.scope_id)))
    for ad_id, scope_id in pairs:
        if scope_id not in case_scope_ids:
            continue
        ms = [m for m in metrics if m["ad_id"] == ad_id and m["scope_id"] == scope_id]
        srow = scopes.loc[scopes.scope_id == scope_id].iloc[0]
        lrows = limits[(limits.ad_id == ad_id) & (limits.scope_id == scope_id)]
        placements.append({
            "ad_id": ad_id, "scope_id": scope_id,
            "is_eligible": bool(srow.eligible == 1 and ad_source.get(ad_id) == "campaign"),
            "scope_eligible": _num(srow.eligible), "scope_cap_usd": _num(srow.max_spend_usd),
            "ad_source": ad_source.get(ad_id),
            "ran_here": bool(ms), "delivery_ids": [m["delivery_id"] for m in ms],
            "limit_ids": lrows.limit_id.tolist(),
            "all_outcomes_confirmed": bool(ms) and all(m["outcome_status"] == "confirmed" for m in ms),
            "total_spend_usd": _r2(sum(m["spend_usd"] for m in ms)) if ms else None,
            "total_outcomes": sum(m["outcomes"] for m in ms) if ms and all(m["outcomes"] is not None for m in ms) else None,
        })
    for pl in placements:
        if pl["total_outcomes"]:
            pl["pooled_cost_per_outcome"] = _r2(pl["total_spend_usd"] / pl["total_outcomes"])

    # --- creative manifests ----------------------------------------------------------------
    manifests = {}
    for ad_id in ads.ad_id:
        manifests[ad_id] = [compress_media(r) for r in (media.for_ad(ad_id) if media else [])]

    brief = ds.briefs.get(req["campaign_id"])
    return {
        "dossier_version": DOSSIER_VERSION,
        "request": req,
        "brief": brief.text if brief else None,
        "cutoff": as_of,
        "scopes": _records(scopes),
        "ads": _records(ads),
        "creative_manifests": manifests,
        "deliveries": _records(deliv),
        "outcome_reports": _records(outcomes),
        "secondary_reports": _records(secondary),
        "ad_limits": _records(limits),
        "ab_tests": _records(ab),
        "comparisons": comparisons,
        "video_segments": _records(segments.assign(
            retention_pct=(segments.playbacks_at_end / segments.playbacks_at_start.where(segments.playbacks_at_start > 0) * 100).round(2))),
        "metrics": metrics,
        "placements": placements,
        "contributions": contributions,
    }


def compress_media(rec) -> dict:
    """Small, decision-relevant view of one media-index record."""
    a = rec.analysis
    out = {"path": rec.path, "kind": rec.kind, "duration_s": rec.probe.duration_s}
    if not a:
        out["status"] = rec.status
        return out
    out.update({
        "summary": a.summary, "framing": a.framing, "call_to_action": a.call_to_action,
        "product_first_shown_s": a.product_first_shown_s,
        "products": [{k: v for k, v in p.model_dump().items() if v not in (None, [], "")} for p in a.products],
        "on_screen_text": [{k: v for k, v in t.model_dump().items() if v is not None} for t in a.on_screen_text],
        "ui_states": [u.description for u in a.ui_states],
        "speech": [{"start_s": c.start_s, "end_s": c.end_s, "text": c.text} for c in a.audio_cues if c.kind == "speech"],
        "timeline": [f"{t.second}s: {t.scene}" + (f" | text: {'; '.join(t.on_screen_text)}" if t.on_screen_text else "")
                     for t in a.timeline],
    })
    return out


def firewall_audit(ds: DataStore, request: dict) -> dict:
    """Counts of rows the cutoff removed, for the evaluator only (never sent to a model:
    even a count can hint that a result is coming)."""
    req = normalize_request(request)
    p = {"case_id": req["case_id"], "campaign_id": req["campaign_id"], "as_of": req["as_of"]}
    ids = [r["delivery_id"] for r in ds.query(SQL_DELIVERIES, p)]
    ids_sql, ids_p = _in(ids)
    return ds.one(SQL_HIDDEN.format(ids=ids_sql), {**p, **ids_p})
