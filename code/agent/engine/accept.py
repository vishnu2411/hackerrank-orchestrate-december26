"""Acceptance policy: nothing leaves the engine without passing the five-point gate.

    plan, audit = gated_plan(ds, request, media, interpreter, dossier, index)

Order of attempts, first one that passes wins:
  1. the model-assisted plan (when an interpreter is configured)
  2. the rules-only plan (the model's output is rejected as a whole)
  3. the rules-only plan with failing placements held back and unknown
     citations dropped (``repair_plan``), audited again
If all three fail, the rules plan is returned with ``accepted = "unverified"``
so the runner can report it; it is never cached as verified.
"""
from __future__ import annotations

from .gate import GATE_VERSION, repair_plan
from .plan import plan_case
from .verify import verify_plan


def _attempt(name, plan, d, index):
    errs = verify_plan(plan, d, index)
    return {"attempt": name, "passed": not errs, "failures": errs}


def gated_plan(ds, request, media=None, interpreter=None, dossier=None, index=None):
    d = dossier
    attempts = []
    if interpreter is not None:
        plan = plan_case(ds, request, media, interpreter=interpreter, dossier=d)
        a = _attempt("model", plan, d, index)
        attempts.append(a)
        if a["passed"]:
            return plan, _audit(request, "model", attempts)
    rules = plan_case(ds, request, media, interpreter=None, dossier=d)
    a = _attempt("rules", rules, d, index)
    attempts.append(a)
    if a["passed"]:
        return rules, _audit(request, "rules", attempts)
    from .gate import audit_plan
    fixed = repair_plan(rules, d, audit_plan(rules, d, index))
    a = _attempt("rules_repaired", fixed, d, index)
    attempts.append(a)
    if a["passed"]:
        return fixed, _audit(request, "rules_repaired", attempts)
    return rules, _audit(request, "unverified", attempts)


def _audit(request, accepted, attempts):
    return {"case_id": request["case_id"], "gate_version": GATE_VERSION, "accepted": accepted, "attempts": attempts}
