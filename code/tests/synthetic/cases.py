"""Synthetic trap cases with exact expected answers.

Each trap appears 0 times in the 37 samples but repeatedly in the 500 scored
requests; the wording of limit reasons, measurement definitions and
questions is copied from real rows. Every builder returns (request, expected).

expected keys
  allocations   set of (ad_id, scope_id, usd); exact
  unallocated   float; exact
  metrics       {(ad_id, scope_id): {"status": ..., "value": ...}} primary metric checks
  projected     {(ad_id, scope_id): int} block-booking projections (floor)
"""
from __future__ import annotations

from .world import World

AS_OF, DEADLINE = "2026-03-20", "2026-03-22"

BLOCK_REASON = ("Signed indivisible booking for the next flight: ${p} total, one market and ad. This is the full "
                "block price, not a per-arm test fee. Capacity is already included in the quote. No partial placement.")
BLOCK_Q = ("Can take one booking before the review. Which signed booking supports more confirmed outcomes after you "
           "check the returns ceiling? Book at most one complete block at its signed amount. No partial blocks. "
           "For each block, divide its quoted budget by the historical spend on that ad and multiply by the "
           "qualifying outcomes from that same delivery. Round the projected count down to a whole outcome. "
           "Use the settled historical secondary rate to check eligibility.")
CLEAR = "Current signed spend clearance for this placement."


def _two_blocks(w: World, case: str, budget: float, sec_a=(2, 50), a=(400, 40, 131), b=(300, 45, 62)):
    """a / b = (historical spend, outcomes, signed block price)."""
    r = w.request(case, budget=budget, as_of=AS_OF, deadline=DEADLINE, objective="max_confirmed_outcomes",
                  question=BLOCK_Q)
    for s, a, spend, out, price, sec in (("scope_9101", "ad_9101", *a, sec_a),
                                         ("scope_9102", "ad_9102", *b, (1, 50))):
        w.scope(s, case, cap=200)
        w.ad(a)
        d = f"delivery_{a[3:]}"
        w.delivery(d, s, a, date="2026-03-01", spend=spend)
        w.outcome(d, out, reported_on="2026-03-08")
        w.secondary(d, *sec, reported_on="2026-03-12")
        w.limit(s, a, max_spend=price, on="2026-03-18", reason=BLOCK_REASON.format(p=price))
    return r


def block_best_projection(w):
    """floor(131/400*40)=13 beats floor(62/300*45)=9: book the $131 block whole."""
    r = _two_blocks(w, "case_s01", 150)
    return r, dict(allocations={("ad_9101", "scope_9101", 131)}, unallocated=19,
                   projected={("ad_9101", "scope_9101"): 13, ("ad_9102", "scope_9102"): 9})


def block_over_budget(w):
    """The better block costs more than the budget and cannot be split: book the $62 block."""
    r = _two_blocks(w, "case_s02", 120)
    return r, dict(allocations={("ad_9102", "scope_9102", 62)}, unallocated=58)


def block_fails_secondary(w):
    """The better block's ad has 6/50 = 12% returns against a 10% ceiling."""
    r = _two_blocks(w, "case_s03", 150, sec_a=(6, 50))
    return r, dict(allocations={("ad_9102", "scope_9102", 62)}, unallocated=88)


def block_floor_tie_cheaper_wins(w):
    """Unrounded 131*40/377 = 13.9 beats 100*40/300 = 13.33, but both floor to 13.

    Ranking must use the floored whole outcomes; on a tie the cheaper block wins
    (same outcomes, more money left), so the $100 block is booked, not the $131 one.
    """
    r = _two_blocks(w, "case_s13", 150, a=(377, 40, 131), b=(300, 40, 100))
    return r, dict(allocations={("ad_9102", "scope_9102", 100)}, unallocated=50,
                   projected={("ad_9101", "scope_9101"): 13, ("ad_9102", "scope_9102"): 13})


def _pair(w: World, case: str, budget: float, cap=80):
    r = w.request(case, budget=budget, as_of=AS_OF, deadline=DEADLINE)
    for s, a in (("scope_9201", "ad_9201"), ("scope_9202", "ad_9202")):
        w.scope(s, case, cap=cap)
        w.ad(a)
        w.limit(s, a, max_spend=cap, on="2026-03-18", reason=CLEAR)
    return r


def signed_review_overrides_snapshot(w):
    """Cumulative 228 is replaced by the signed review's 108: CPO 9.26 loses to 6.67."""
    r = _pair(w, "case_s04", 80)
    w.delivery("delivery_9201", "scope_9201", "ad_9201", date="2026-03-05", spend=1000)
    w.outcome("delivery_9201", 228, reported_on="2026-03-10")
    w.outcome("delivery_9201", 108, reported_on="2026-03-18",
              definition="Signed review replacing the cumulative snapshot. Exclusions include existing households, "
                         "wrong featured device, or later return.")
    w.delivery("delivery_9202", "scope_9202", "ad_9202", date="2026-03-05", spend=1000)
    w.outcome("delivery_9202", 150, reported_on="2026-03-12")
    for d in ("delivery_9201", "delivery_9202"):
        w.secondary(d, 2, 100, reported_on="2026-03-15")
    return r, dict(allocations={("ad_9202", "scope_9202", 80)}, unallocated=0,
                   metrics={("ad_9201", "scope_9201"): {"status": "confirmed", "value": 9.26},
                            ("ad_9202", "scope_9202"): {"status": "confirmed", "value": 6.67}})


def signed_review_after_cutoff_ignored(w):
    """The review lands on 2026-03-25, after as_of, so the 228 snapshot still stands (CPO 4.39)."""
    r = _pair(w, "case_s05", 80)
    w.delivery("delivery_9201", "scope_9201", "ad_9201", date="2026-03-05", spend=1000)
    w.outcome("delivery_9201", 228, reported_on="2026-03-10")
    w.outcome("delivery_9201", 108, reported_on="2026-03-25",
              definition="Signed review replacing the cumulative snapshot.")
    w.delivery("delivery_9202", "scope_9202", "ad_9202", date="2026-03-05", spend=1000)
    w.outcome("delivery_9202", 150, reported_on="2026-03-12")
    for d in ("delivery_9201", "delivery_9202"):
        w.secondary(d, 2, 100, reported_on="2026-03-15")
    return r, dict(allocations={("ad_9201", "scope_9201", 80)}, unallocated=0,
                   metrics={("ad_9201", "scope_9201"): {"status": "confirmed", "value": 4.39}})


def pending_primary_future_settlement(w):
    """ad_9201's only outcome row is pending and settles 2026-03-25, after the decision: no money."""
    r = _pair(w, "case_s06", 160)
    w.delivery("delivery_9201", "scope_9201", "ad_9201", date="2026-03-05", spend=500)
    w.outcome("delivery_9201", None, reported_on="2026-03-15", settles_on="2026-03-25",
              definition="Qualification review still open for this cohort.")
    w.delivery("delivery_9202", "scope_9202", "ad_9202", date="2026-03-05", spend=1000)
    w.outcome("delivery_9202", 150, reported_on="2026-03-12")
    for d in ("delivery_9201", "delivery_9202"):
        w.secondary(d, 2, 100, reported_on="2026-03-15")
    return r, dict(allocations={("ad_9202", "scope_9202", 80)}, unallocated=80,
                   metrics={("ad_9201", "scope_9201"): {"status": "pending", "value": None}})


def pending_then_settled_before_cutoff(w):
    """Two rows, as delivery_828 does in the real data: a pending row (count NULL,
    settles_on 03-14) and then a reconciled row (count 100, settles_on NULL, reported
    03-14 <= as_of). The reconciled row is confirmed: CPO 500/100 = 5."""
    r = _pair(w, "case_s07", 160)
    w.delivery("delivery_9201", "scope_9201", "ad_9201", date="2026-03-05", spend=500)
    w.outcome("delivery_9201", None, reported_on="2026-03-10", settles_on="2026-03-14")
    w.outcome("delivery_9201", 100, reported_on="2026-03-14", definition="Final unique qualifying outcomes after reconciliation.")
    w.delivery("delivery_9202", "scope_9202", "ad_9202", date="2026-03-05", spend=1000)
    w.outcome("delivery_9202", 150, reported_on="2026-03-12")
    for d in ("delivery_9201", "delivery_9202"):
        w.secondary(d, 2, 100, reported_on="2026-03-15")
    return r, dict(allocations={("ad_9201", "scope_9201", 80), ("ad_9202", "scope_9202", 80)}, unallocated=0,
                   metrics={("ad_9201", "scope_9201"): {"status": "confirmed", "value": 5.0}})


def lone_pending_row_past_settlement(w):
    """Pending row whose settles_on (03-15) is before as_of, but no count row ever arrived.

    It must stay pending (never confirmed, never a zero) and get no money.
    """
    r = _pair(w, "case_s14", 160)
    w.delivery("delivery_9201", "scope_9201", "ad_9201", date="2026-03-05", spend=500)
    w.outcome("delivery_9201", None, reported_on="2026-03-12", settles_on="2026-03-15",
              definition="Qualification review still open for this cohort.")
    w.delivery("delivery_9202", "scope_9202", "ad_9202", date="2026-03-05", spend=1000)
    w.outcome("delivery_9202", 150, reported_on="2026-03-12")
    for d in ("delivery_9201", "delivery_9202"):
        w.secondary(d, 2, 100, reported_on="2026-03-15")
    return r, dict(allocations={("ad_9202", "scope_9202", 80)}, unallocated=80,
                   metrics={("ad_9201", "scope_9201"): {"status": "pending", "value": None}})


def funnel_only_delivery(w):
    """ad_9201 has 300 orders placed (funnel) but no outcome row: primary unavailable, unfunded."""
    r = _pair(w, "case_s08", 160)
    w.delivery("delivery_9201", "scope_9201", "ad_9201", date="2026-03-05", spend=500)
    w.outcome("delivery_9201", 300, reported_on="2026-03-08", event="order_placed", stage="funnel")
    w.delivery("delivery_9202", "scope_9202", "ad_9202", date="2026-03-05", spend=1000)
    w.outcome("delivery_9202", 150, reported_on="2026-03-12")
    w.secondary("delivery_9202", 2, 100, reported_on="2026-03-15")
    return r, dict(allocations={("ad_9202", "scope_9202", 80)}, unallocated=80,
                   metrics={("ad_9201", "scope_9201"): {"status": "unavailable", "value": None}})


def partial_day_export_engagement(w):
    """A strong dashboard engagement rate from a partial-day export is not an outcome: unfunded."""
    r = _pair(w, "case_s09", 160)
    w.delivery("delivery_9201", "scope_9201", "ad_9201", date="2026-03-05", spend=214)
    w.outcome("delivery_9201", 480, reported_on="2026-03-06", event="landing_page_session", stage="funnel",
              definition="Denominator for the old dashboard engagement rate. The export covers one complete day "
                         "and only the first six hours of the following day.")
    w.outcome("delivery_9201", 360, reported_on="2026-03-06", event="engaged_landing_page_session", stage="funnel",
              definition="Numerator for the old dashboard engagement rate. A session counted after 10 seconds on the page.")
    w.delivery("delivery_9202", "scope_9202", "ad_9202", date="2026-03-05", spend=1000)
    w.outcome("delivery_9202", 150, reported_on="2026-03-12")
    w.secondary("delivery_9202", 2, 100, reported_on="2026-03-15")
    return r, dict(allocations={("ad_9202", "scope_9202", 80)}, unallocated=80,
                   metrics={("ad_9201", "scope_9201"): {"status": "unavailable", "value": None}})


def planning_deck_attribution(w):
    """The deck credits 154 to ad_9201; the outcome report says 88 (CPO 11.88 vs 10.45)."""
    r = _pair(w, "case_s10", 80)
    w.delivery("delivery_9201", "scope_9201", "ad_9201", date="2026-03-05", spend=1045)
    w.outcome("delivery_9201", 88, reported_on="2026-03-08")
    w.outcome("delivery_9201", 154, reported_on="2026-03-13", event="planning_deck_credited_outcomes", stage="funnel",
              definition="Planning deck labels this result as ad_9201 across two delivery records. This is a planning "
                         "attribution. Confirm the served creative and qualifying count in the delivery and outcome reports.")
    w.delivery("delivery_9202", "scope_9202", "ad_9202", date="2026-03-05", spend=1045)
    w.outcome("delivery_9202", 100, reported_on="2026-03-08")
    for d in ("delivery_9201", "delivery_9202"):
        w.secondary(d, 2, 100, reported_on="2026-03-15")
    return r, dict(allocations={("ad_9202", "scope_9202", 80)}, unallocated=0,
                   metrics={("ad_9201", "scope_9201"): {"status": "confirmed", "value": 11.88},
                            ("ad_9202", "scope_9202"): {"status": "confirmed", "value": 10.45}})


def dashboard_placeholder(w):
    """Reconciled outcome is 0 (CPO undefined); a 50 on the dashboard placeholder must not count."""
    r = _pair(w, "case_s11", 160)
    w.delivery("delivery_9201", "scope_9201", "ad_9201", date="2026-03-05", spend=266.9)
    w.outcome("delivery_9201", None, reported_on="2026-03-12", settles_on="2026-03-14",
              definition="Qualification review still open for this cohort.")
    w.outcome("delivery_9201", 0, reported_on="2026-03-15", definition="Final unique qualifying outcomes after reconciliation.")
    w.outcome("delivery_9201", 50, reported_on="2026-03-15", event="dashboard_display_count", stage="funnel",
              definition="Dashboard placeholder. The signed qualifying outcome report controls the decision.")
    w.delivery("delivery_9202", "scope_9202", "ad_9202", date="2026-03-05", spend=1000)
    w.outcome("delivery_9202", 150, reported_on="2026-03-12")
    for d in ("delivery_9201", "delivery_9202"):
        w.secondary(d, 2, 100, reported_on="2026-03-15")
    return r, dict(allocations={("ad_9202", "scope_9202", 80)}, unallocated=80,
                   metrics={("ad_9201", "scope_9201"): {"status": "unavailable", "value": None}})


def visual_trafficking_clearance(w):
    """Cheaper ad_9202's artwork lacks the required ownership breakdown; only ad_9201 clears."""
    case = "case_s12"
    r = w.request(case, budget=100, as_of=AS_OF, deadline=DEADLINE)
    w.scope("scope_9301", case, cap=70)
    reason = ("This awareness placement is for cost ownership. Artwork must show a team, project or key-level "
              "ownership breakdown. Keep the low-commitment Learn More action.")
    for a, spend, out, img, text in (
            ("ad_9201", 600, 60, "media/synthetic/ownership.jpg", ["Spend by team", "Project", "API key"]),
            ("ad_9202", 600, 100, "media/synthetic/generic.jpg", ["Cut AI costs today"])):
        w.ad(a, media_path=img, cta="Learn More")
        d = f"delivery_{a[3:]}"
        w.delivery(d, "scope_9301", a, date="2026-03-05", spend=spend)
        w.outcome(d, out, reported_on="2026-03-08")
        w.secondary(d, 2, 100, reported_on="2026-03-15")
        w.limit("scope_9301", a, max_spend=70, on="2026-03-18", reason=reason)
        w.media(img, {"summary": "Dashboard screenshot." if a == "ad_9201" else "Product hero shot.",
                      "on_screen_text": [{"text": t} for t in text],
                      "ui_states": [{"description": "cost dashboard grouped by team, project and API key"}]
                      if a == "ad_9201" else []}, [a])
    return r, dict(allocations={("ad_9201", "scope_9301", 70)}, unallocated=30)


ALL = [block_best_projection, block_over_budget, block_fails_secondary, block_floor_tie_cheaper_wins,
       signed_review_overrides_snapshot, signed_review_after_cutoff_ignored, pending_primary_future_settlement,
       pending_then_settled_before_cutoff, lone_pending_row_past_settlement, funnel_only_delivery, partial_day_export_engagement, planning_deck_attribution, dashboard_placeholder,
       visual_trafficking_clearance]

# Day-zero test schedules: limit-reason text copied from real rows -> exact slots and feasibility.
# parse_test_terms returns one dict per slot (a reason can offer mutually exclusive slots).
# Cost is either per arm (2 * media_per_arm_usd + setup_fee_usd) or a stated total_cost_usd.
# feasible = enough approved people per arm AND fits_budget AND fits_deadline (when a date is given).
def _slot(name=None, *, start, per_arm=None, setup=0, total=None, required, available, per_day, review):
    return dict(name=name, start_date=start, media_per_arm_usd=per_arm, setup_fee_usd=setup, total_cost_usd=total,
                required_per_arm=required, available_per_arm=available, assigned_per_arm_per_day=per_day,
                review_days=review)


TWO_SLOT = ("Both slots attach to this general PDF version and share the same US population rules. Start February 22 "
            "and allow two more days after delivery for confirmed download and failure reports. Standard costs $28 "
            "total, needs 24 assigned users per arm, has 30 available per arm in total, and delivers 12 per arm per day. "
            "Accelerated costs $22 total, needs 16 per arm, can deliver 16 per arm per day, and has {acc} approved "
            "unique users per arm in total for the entire slot. The slots are mutually exclusive and the minimums apply "
            "to both arms. Compute the result date by adding full delivery days and then full review days to the start "
            "date. The start date is day zero.")

SCHEDULES = [
    dict(
        name="new_york_with_setup_fee",  # real row ad-limit_10
        reason=("Signed placement clearance for the current rollout. The separate New York test slot is January 28. "
                "The agreed media floor is $22 for each arm and the experiment readout setup is $6 once. Each arm must "
                "book 15 distinct eligible recipients, with 34 available per arm in total and 18 assigned per arm per "
                "day. Allow two days after delivery for fulfillment and eligibility reports. Compute the result date by "
                "adding full delivery days and then full review days to the start date. The start date is day zero."),
        as_of="2026-01-26", available_usd=47, result_needed_by="2026-01-30",
        # 15/18 -> 1 delivery day; 01-28 + 1 + 2 = 01-31 (late); cost 2*22 + 6 = 50 > 47
        slots=[(_slot(start="2026-01-28", per_arm=22, setup=6, required=15, available=34, per_day=18, review=2),
                dict(delivery_days=1, result_date="2026-01-31", estimated_cost_usd=50, enough_audience=True,
                     fits_budget=False, fits_deadline=False, feasible=False))]),
    dict(
        name="london_no_setup",  # real row ad-limit_22
        reason=("Signed placement clearance for the current rollout. London talent clearance for the new overlay begins "
                "2026-12-10. The existing booth cut remains approved for rollout. Media is $23 per arm with no setup "
                "charge. The slot takes 19 unique eligible people per arm, with 24 available per arm and room to assign "
                "21 per arm each day. Allow two days after delivery for the claims review. Compute the result date by "
                "adding full delivery days and then full review days to the start date. The start date is day zero."),
        as_of="2026-12-06", available_usd=60, result_needed_by="2026-12-14",
        # 19/21 -> 1 day; 12-10 + 1 + 2 = 12-13; cost 46
        slots=[(_slot(start="2026-12-10", per_arm=23, setup=0, required=19, available=24, per_day=21, review=2),
                dict(delivery_days=1, result_date="2026-12-13", estimated_cost_usd=46, enough_audience=True,
                     fits_budget=True, fits_deadline=True, feasible=True))]),
    dict(
        name="two_slots_accelerated_ok",  # real row ad-limit_698 (case_433, result needed by 2026-02-25)
        reason=TWO_SLOT.format(acc=17), as_of="2026-02-22", available_usd=30, result_needed_by="2026-02-25",
        slots=[
            # Standard: ceil(24/12) = 2 days; 02-22 + 2 + 2 = 02-26, a day late
            (_slot("Standard", start="2026-02-22", total=28, required=24, available=30, per_day=12, review=2),
             dict(delivery_days=2, result_date="2026-02-26", estimated_cost_usd=28, enough_audience=True,
                  fits_budget=True, fits_deadline=False, feasible=False)),
            # Accelerated: 1 day; 02-25 on time; 17 approved >= 16 needed
            (_slot("Accelerated", start="2026-02-22", total=22, required=16, available=17, per_day=16, review=2),
             dict(delivery_days=1, result_date="2026-02-25", estimated_cost_usd=22, enough_audience=True,
                  fits_budget=True, fits_deadline=True, feasible=True)),
        ]),
    dict(
        name="two_slots_audience_too_small",  # real row ad-limit_701: only 13 approved users per arm
        reason=TWO_SLOT.format(acc=13), as_of="2026-02-22", available_usd=30, result_needed_by="2026-02-25",
        slots=[
            (_slot("Standard", start="2026-02-22", total=28, required=24, available=30, per_day=12, review=2),
             dict(delivery_days=2, result_date="2026-02-26", estimated_cost_usd=28, enough_audience=True,
                  fits_budget=True, fits_deadline=False, feasible=False)),
            # cheap and on time, but 13 < 16 people per arm: must not pass
            (_slot("Accelerated", start="2026-02-22", total=22, required=16, available=13, per_day=16, review=2),
             dict(delivery_days=1, result_date="2026-02-25", estimated_cost_usd=22, enough_audience=False,
                  fits_budget=True, fits_deadline=True, feasible=False)),
        ]),
]
