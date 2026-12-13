"""Deterministic defaults for every ruling the model may later override."""
from __future__ import annotations

import re

from .schema import AnalyzedComparison, Interpretation, PlacementRuling

INVALID_LIMIT_FLAGS = {"provisional", "superseded", "future_window", "not_approved"}
STOP = set("the a an and or of to for in on with must show see be is are this that its it as by at from any "
           "before after only all both viewers artwork visible explicitly use used using placement slot".split())


def select_limit(rows: list[dict], as_of: str) -> tuple[dict | None, str]:
    """Latest usable limit row by as_of: not provisional/superseded/future/not-approved, effective by as_of."""
    if not rows:
        return None, "no ad limit"
    ok = [r for r in rows if not set(r["flags"]) & INVALID_LIMIT_FLAGS and r["effective_on"] <= as_of]
    if not ok:
        return None, "only provisional, superseded or future limits"
    ok.sort(key=lambda r: (r["reported_on"], r["effective_on"], r["limit_id"]))
    return ok[-1], "latest signed/current limit"


def _words(t: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", t.lower()) if len(w) > 2 and w not in STOP}


def requirement_text(reason: str) -> str:
    sents = re.split(r"(?<=\.)\s+", reason)
    keep = [s for s in sents if re.search(r"must|visible|legible|requires|show|see |only if|cleared", s, re.I)]
    return " ".join(keep) or reason


def clearance_heuristic(reason: str, manifests: list[dict]) -> tuple[str, str]:
    """Word overlap between the clearance requirement and the indexed creative text."""
    if not manifests or not any(m.get("summary") for m in manifests):
        return "unknown", "creative not indexed"
    need = _words(requirement_text(reason))
    blob = " ".join(
        " ".join([m.get("summary") or "", " ".join(t.get("text", "") for t in m.get("on_screen_text", [])),
                  " ".join(m.get("ui_states", [])), " ".join(m.get("timeline", [])),
                  " ".join(s.get("text") or "" for s in m.get("speech", []))]) for m in manifests)
    have = _words(blob) | {w.rstrip("s") for w in _words(blob)}
    hit = {w for w in need if w in have or w.rstrip("s") in have or any(p in have for p in w.split("-"))}
    score = len(hit) / max(1, len(need))
    return ("cleared" if score >= 0.5 else "not_cleared"), f"{len(hit)}/{len(need)} requirement words seen: {sorted(hit)}"


def _split_list(text: str) -> list[str]:
    text = re.sub(r"\band\b", ",", text)
    return [p.strip(" .") for p in text.split(",") if p.strip(" .")]


def rule_interpretation(d: dict) -> Interpretation:
    req, as_of = d["request"], d["request"]["as_of"]
    limits_by_pair: dict[tuple, list] = {}
    for l in d["ad_limits"]:
        limits_by_pair.setdefault((l["ad_id"], l["scope_id"]), []).append(l)
    metrics = {}
    for m in d["metrics"]:
        metrics.setdefault((m["ad_id"], m["scope_id"]), []).append(m)
    rulings = []
    for p in d["placements"]:
        key = (p["ad_id"], p["scope_id"])
        lim, why_lim = select_limit(limits_by_pair.get(key, []), as_of)
        ms = metrics.get(key, [])
        reasons, include = [], True
        if not p["is_eligible"]:
            include = False; reasons.append("ineligible scope or peer ad")
        if not p["ran_here"]:
            include = False; reasons.append("no delivery history in this scope")
        if ms and not all(m["outcome_status"] == "confirmed" for m in ms):
            include = False; reasons.append("primary outcome not confirmed: " + ",".join(sorted({m["outcome_status"] for m in ms})))
        if ms and any((m.get("outcomes") == 0) for m in ms) and sum(m.get("outcomes") or 0 for m in ms) == 0:
            include = False; reasons.append("zero qualifying outcomes")
        if ms and not all(m["secondary_meets_limit"] is True for m in ms):
            include = False; reasons.append("guardrail not met or not settled")
        if limits_by_pair.get(key) and lim is None:
            include = False; reasons.append(why_lim)
        if lim is not None and lim.get("max_spend_usd") == 0:
            include = False; reasons.append(f"zero cap ({lim['limit_id']})")
        clearance, cnote = "not_required", ""
        if lim is not None and "visual_clearance" in lim["flags"]:
            clearance, cnote = clearance_heuristic(lim["reason"], d["creative_manifests"].get(p["ad_id"], []))
            if clearance != "cleared":
                include = False; reasons.append(f"creative clearance {clearance}: {cnote}")
        rulings.append(PlacementRuling(ad_id=p["ad_id"], scope_id=p["scope_id"], include=include,
                                       binding_limit_id=lim["limit_id"] if lim else None, clearance=clearance,
                                       reason="; ".join(reasons) or "eligible, confirmed, within guardrail"))
    comps = []
    for c in d["comparisons"]:
        rows = [r for r in d["ab_tests"] if r["comparison_id"] == c["comparison_id"]]
        changed = " ".join(r["changed_element"] for r in rows)
        varied = sorted({s.strip() for s in re.findall(r"(?:The )?([^.]*\bchanged from[^.]*)\.", changed)} |
                        {s.strip() for s in re.findall(r"(Added an opening line[^.]*)\.", changed)})
        held = []
        for r in rows[:1]:
            m = re.search(r"shared ([^.]*)\.", r["held_fixed"]) or re.search(r"settings: ([^.]*)\.", r["held_fixed"])
            held = _split_list(m.group(1)) if m else []
        comps.append(AnalyzedComparison(comparison_id=c["comparison_id"], varied=varied, held_fixed=held,
                                        confounded=len(varied) > 1))
    return Interpretation(placements=rulings, max_blocks=1, analyzed_comparisons=comps)
