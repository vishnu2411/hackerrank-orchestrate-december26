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


def _two_blocks(w: World, case: str, budget: float, sec_a=(2, 50)):
    r = w.request(case, budget=budget, as_of=AS_OF, deadline=DEADLINE, objective="max_confirmed_outcomes",
                  question=BLOCK_Q)
    for s, a, spend, out, price, sec in (("scope_9101", "ad_9101", 400, 40, 131, sec_a),
                                         ("scope_9102", "ad_9102", 300, 45, 62, (1, 50))):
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
    """A pending row followed by a settled count before as_of is confirmed: CPO 500/100 = 5."""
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


ALL = [block_best_projection, block_over_budget, block_fails_secondary, signed_review_overrides_snapshot,
       signed_review_after_cutoff_ignored, pending_primary_future_settlement, pending_then_settled_before_cutoff,
       funnel_only_delivery, partial_day_export_engagement, planning_deck_attribution, dashboard_placeholder,
       visual_trafficking_clearance]

# Day-zero test schedules: limit-reason text from the real data -> exact terms and feasibility.
SCHEDULES = [
    dict(
        name="new_york_with_setup_fee",
        reason=("Signed placement clearance for the current rollout. The separate New York test slot is January 28. "
                "The agreed media floor is $22 for each arm and the experiment readout setup is $6 once. Each arm must "
                "book 15 distinct eligible recipients, with 34 available per arm in total and 18 assigned per arm per "
                "day. Allow two days after delivery for fulfillment and eligibility reports. Compute the result date by "
                "adding full delivery days and then full review days to the start date. The start date is day zero."),
        as_of="2026-01-26", available_usd=47, result_needed_by="2026-01-30",
        terms=dict(start_date="2026-01-28", media_per_arm_usd=22, setup_fee_usd=6, required_per_arm=15,
                   available_per_arm=34, assigned_per_arm_per_day=18, review_days=2),
        # 15/18 -> 1 delivery day; 2026-01-28 + 1 + 2 = 2026-01-31; cost 2*22 + 6 = 50 > 47
        result=dict(delivery_days=1, result_date="2026-01-31", estimated_cost_usd=50,
                    fits_budget=False, fits_deadline=False, feasible_sample=True)),
    dict(
        name="london_no_setup",
        reason=("Signed placement clearance for the current rollout. London talent clearance for the new overlay begins "
                "2026-12-10. The existing booth cut remains approved for rollout. Media is $23 per arm with no setup "
                "charge. The slot takes 19 unique eligible people per arm, with 24 available per arm and room to assign "
                "21 per arm each day. Allow two days after delivery for the claims review. Compute the result date by "
                "adding full delivery days and then full review days to the start date. The start date is day zero."),
        as_of="2026-12-06", available_usd=60, result_needed_by="2026-12-14",
        terms=dict(start_date="2026-12-10", media_per_arm_usd=23, setup_fee_usd=0, required_per_arm=19,
                   available_per_arm=24, assigned_per_arm_per_day=21, review_days=2),
        # 19/21 -> 1 day; 12-10 + 1 + 2 = 12-13 <= 12-14; cost 46 <= 60
        result=dict(delivery_days=1, result_date="2026-12-13", estimated_cost_usd=46,
                    fits_budget=True, fits_deadline=True, feasible_sample=True)),
    dict(
        name="multi_day_delivery",
        reason=("Signed placement clearance for the current rollout. The separate Chicago test slot is March 3. Media "
                "is $30 per arm and the readout setup is $10 once. Each arm must book 40 distinct eligible recipients, "
                "with 45 available per arm in total and 15 assigned per arm per day. Allow three days after delivery "
                "for the claims review. Compute the result date by adding full delivery days and then full review days "
                "to the start date. The start date is day zero."),
        as_of="2026-02-27", available_usd=80, result_needed_by="2026-03-09",
        terms=dict(start_date="2026-03-03", media_per_arm_usd=30, setup_fee_usd=10, required_per_arm=40,
                   available_per_arm=45, assigned_per_arm_per_day=15, review_days=3),
        # ceil(40/15) = 3 days; 03-03 + 3 + 3 = 03-09 (on the deadline counts); cost 70 <= 80
        result=dict(delivery_days=3, result_date="2026-03-09", estimated_cost_usd=70,
                    fits_budget=True, fits_deadline=True, feasible_sample=True)),
]
