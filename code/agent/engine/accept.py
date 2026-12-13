"""Acceptance policy: bounded self-repair, then deterministic fallbacks, then quarantine.

    plan, audit = gated_plan(ds, request, media, interpreter, dossier, index, max_corrections=2)

1. model plan (when an interpreter is configured), audited by the five-point gate
2. on failure: up to ``max_corrections`` targeted correction turns; each sends the
   exact list of broken assertions back to the same model (one API request each)
3. rules-only plan (no API call)            -- skipped when ``rules_fallback=False``
   (the LLM pipeline runs with rules_fallback=False: no rule-based fallback at all)
4. rules plan with failing placements held back and unknown citations dropped
5. nothing passed: ``audit["accepted"] == "quarantined"`` and ``plan`` is the last
   rejected plan, for the review queue only; it must never reach output.csv

Every attempt and its broken assertions are recorded in ``audit["attempts"]``.
"""
from __future__ import annotations

from .gate import GATE_VERSION, audit_plan, repair_plan
from .plan import plan_case
from .rules import rule_interpretation
from .verify import verify_plan

MAX_CORRECTIONS = 2


def _attempt(name, plan, d, index, **extra):
    errs = verify_plan(plan, d, index)
    return {"attempt": name, "passed": not errs, "failures": errs, **extra}


def gated_plan(ds, request, media=None, interpreter=None, dossier=None, index=None,
               max_corrections: int = MAX_CORRECTIONS, rules_fallback: bool = True):
    d = dossier
    attempts, last = [], None
    if interpreter is not None:
        plan = plan_case(ds, request, media, interpreter=interpreter, dossier=d)
        model = getattr(interpreter, "last_model", "callable")
        a = _attempt("model", plan, d, index, model=model)
        if not model:  # every model failed to answer: the plan is only the rule defaults
            a = {**a, "passed": False, "failures": ["no model answered (all models failed)"] + a["failures"]}
        attempts.append(a)
        last = plan
        if a["passed"]:
            return plan, _audit(request, "model", attempts)
        correct = getattr(interpreter, "correct", None)
        if model and correct is not None:
            defaults = rule_interpretation(d)
            for i in range(1, max_corrections + 1):
                fixed = correct(d, defaults, a["failures"])  # may raise QuotaExhausted
                if fixed is None:
                    attempts.append({"attempt": f"correction_{i}", "passed": False,
                                     "failures": ["no usable correction (invalid or truncated reply, or per-case request budget spent)"], "model": model})
                    continue
                plan = plan_case(ds, request, media, interpreter=lambda _d, _i, f=fixed: f, dossier=d)
                a = _attempt(f"correction_{i}", plan, d, index, model=model)
                attempts.append(a)
                last = plan
                if a["passed"]:
                    return plan, _audit(request, "model_corrected", attempts)
    if rules_fallback or interpreter is None:
        rules = plan_case(ds, request, media, interpreter=None, dossier=d)
        a = _attempt("rules", rules, d, index)
        attempts.append(a)
        last = rules
        if a["passed"]:
            return rules, _audit(request, "rules", attempts)
        fixed = repair_plan(rules, d, audit_plan(rules, d, index))
        a = _attempt("rules_repaired", fixed, d, index)
        attempts.append(a)
        if a["passed"]:
            return fixed, _audit(request, "rules_repaired", attempts)
    return last, _audit(request, "quarantined", attempts)


def _audit(request, accepted, attempts):
    return {"case_id": request["case_id"], "gate_version": GATE_VERSION, "accepted": accepted,
            "model_rejected": any(x["attempt"] != "rules" and x["attempt"] != "rules_repaired" and not x["passed"]
                                  for x in attempts) and accepted not in ("model", "model_corrected"),
            "corrections_used": sum(1 for x in attempts if x["attempt"].startswith("correction_")),
            "attempts": attempts}
