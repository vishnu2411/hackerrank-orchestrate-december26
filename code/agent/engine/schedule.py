"""Test slot terms (regex over signed limit text) and feasibility (ceil + calendar, start = day zero)."""
from __future__ import annotations

import math
import re
from datetime import date, timedelta

MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                      "september", "october", "november", "december"], 1)}
WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_MON = r"(January|February|March|April|May|June|July|August|September|October|November|December)"


def _int(s: str) -> int:
    s = s.lower()
    return WORDS[s] if s in WORDS else int(s)


def _money(s: str) -> float | int:
    v = float(s.replace(",", ""))
    return int(v) if v.is_integer() else v


def _date(text: str, as_of: str) -> str | None:
    m = re.search(r"(\d{4}-\d{2}-\d{2})", text)
    if m:
        return m.group(1)
    m = re.search(_MON + r" (\d{1,2})", text)
    if not m:
        return None
    ref = date.fromisoformat(as_of)
    d = date(ref.year, MONTHS[m.group(1).lower()], int(m.group(2)))
    if d < ref - timedelta(days=180):  # e.g. "January 3" seen in late December
        d = date(ref.year + 1, d.month, d.day)
    return d.isoformat()


def _review_days(text: str) -> int | None:
    m = re.search(r"[Aa]llow (\w+) (?:more )?days? after delivery", text)
    return _int(m.group(1)) if m else None


def _start_sentence(text: str) -> str:
    for pat in (r"[^.]*\btest slot is [^.]*\.", r"[^.]*\bclearance for the new \w+ begins [^.]*\.",
                r"\bStart [^.]*\.", r"[^.]*\bbegins [^.]*\."):
        m = re.search(pat, text)
        if m:
            return m.group(0)
    return text


def parse_test_terms(reason: str, as_of: str) -> list[dict]:
    """One dict per slot (a reason may offer mutually exclusive named slots)."""
    start = _date(_start_sentence(reason), as_of)
    review = _review_days(reason)
    slots = []
    # Named, total-priced slots: "Standard costs $28 total, needs 24 ..., has 30 available ..., delivers 12 per arm per day."
    for m in re.finditer(r"(\b[A-Z][a-z]+) costs \$([\d.,]+) total, ([^.]*)\.", reason):
        name, total, rest = m.group(1), _money(m.group(2)), m.group(3)
        req = re.search(r"needs (\d+)", rest)
        avail = re.search(r"(?:has )?(\d+) (?:approved unique users |available )per arm", rest) or \
            re.search(r"has (\d+) (?:approved )?(?:unique )?(?:users )?(?:available )?per arm", rest)
        per_day = re.search(r"(?:delivers|deliver) (\d+) per arm per day", rest)
        slots.append(dict(name=name, start_date=start, media_per_arm_usd=None, setup_fee_usd=0, total_cost_usd=total,
                          required_per_arm=int(req.group(1)) if req else None,
                          available_per_arm=int(avail.group(1)) if avail else None,
                          assigned_per_arm_per_day=int(per_day.group(1)) if per_day else None, review_days=review))
    if slots:
        return slots
    # Single per-arm slot.
    media = re.search(r"\$([\d.,]*\d)(?:[ -]of[ -]media)?[ -](?:for[ -]each|per)[ -]arm", reason)
    setup = re.search(r"setup (?:is |charge (?:is |of )?)?\$([\d.,]+)", reason)
    if re.search(r"no setup charge", reason, re.I):
        setup_v = 0
    else:
        setup_v = _money(setup.group(1)) if setup else 0
    req = re.search(r"(?:book|takes|needs) (\d+) (?:distinct |unique )?(?:eligible )?(?:recipients|people|users)", reason)
    avail = re.search(r"(?:with )?(\d+) available per arm", reason)
    per_day = re.search(r"(\d+) assigned per arm per day|assign (\d+) per arm each day", reason)
    return [dict(name=None, start_date=start, media_per_arm_usd=_money(media.group(1)) if media else None,
                 setup_fee_usd=setup_v, total_cost_usd=None,
                 required_per_arm=int(req.group(1)) if req else None,
                 available_per_arm=int(avail.group(1)) if avail else None,
                 assigned_per_arm_per_day=int(next(g for g in per_day.groups() if g)) if per_day else None,
                 review_days=review)]


def test_feasibility(slot: dict, available_usd: float | None, result_needed_by: str | None) -> dict:
    need, per_day = slot["required_per_arm"], slot["assigned_per_arm_per_day"]
    days = math.ceil(need / per_day) if need and per_day else None
    result = None
    if days is not None and slot["start_date"] and slot["review_days"] is not None:
        result = (date.fromisoformat(slot["start_date"]) + timedelta(days=days + slot["review_days"])).isoformat()
    if slot.get("total_cost_usd") is not None:
        cost = slot["total_cost_usd"]
    elif slot.get("media_per_arm_usd") is not None:
        cost = 2 * slot["media_per_arm_usd"] + (slot.get("setup_fee_usd") or 0)
    else:
        cost = None
    enough = None if need is None or slot.get("available_per_arm") is None else slot["available_per_arm"] >= need
    fb = None if cost is None or available_usd is None else cost <= available_usd
    fd = None if result is None or not result_needed_by else result <= result_needed_by
    feasible = all(x is not False for x in (enough, fb, fd)) and None not in (enough, fb) and \
        (fd is not None or not result_needed_by)
    return dict(delivery_days=days, result_date=result, estimated_cost_usd=cost, enough_audience=enough,
                fits_budget=fb, fits_deadline=fd, feasible=feasible)
