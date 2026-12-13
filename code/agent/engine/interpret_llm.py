"""Model interpretation: the model reads prose and corrects the rule defaults; it never does math.

One chat call per case (free OpenRouter models through the gateway). Its
answer is validated against the dossier: unknown IDs are dropped, and the
model cannot switch on a placement that a hard gate removed (ineligible,
unconfirmed, failing or unsettled guardrail, zero cap). It can exclude a
placement, pick a different governing limit, rule on creative clearance,
describe A/B confounding, propose tests, recommend creative changes and
add evidence notes and rationale prose.
"""
from __future__ import annotations

import json
import os
import re

from pydantic import ValidationError

from ..data import DataStore
from ..llm.gateway import DeadlineExceeded, OpenRouterGateway, QuotaExhausted, RequestRejected, provider_name
from .contract import response_format
from .schema import Interpretation

PROMPT_VERSION = "interp-v6-basis"
# gemma-4 is left out: no free endpoint serves strict json_schema for it (404, then 429s).
DEFAULT_MODELS = ["meta/muse-ember-1.1:free", "nvidia/nemotron-3.5-super-vl:free"]  # provider=openrouter
META_MODELS = ["muse-ember-1.1"]  # provider=meta (Meta Model API); "muse-amber" returns 404
SCHEMA_NAME = "case_decision"
REASONING_EFFORTS = ("minimal", "low", "medium", "high", "xhigh", "max")


def reasoning_effort() -> str:
    """Meta reasoning_effort: AGENT_REASONING_EFFORT or "high" (Meta's own default is "max")."""
    e = (os.getenv("AGENT_REASONING_EFFORT") or "high").strip().lower()
    if e not in REASONING_EFFORTS:
        raise ValueError(f"AGENT_REASONING_EFFORT={e!r}: use one of {', '.join(REASONING_EFFORTS)}"
                         " (Ember always reasons, so 'none' returns HTTP 400)")
    return e
MAX_REQUESTS_PER_CASE = 3  # answered requests per case: first answer (any model) + correction turns
EXAMPLE_CASES = ["case_01", "case_35", "case_636"]
HARD_GATES = ("ineligible", "no delivery history", "primary outcome not confirmed", "zero qualifying",
              "guardrail not met", "zero cap")

SYSTEM = """You are the rules analyst for a marketing agency's budget review.
You receive one client request and a dossier of records visible at the request's cutoff (as_of).
Later records were removed on purpose. Code has already computed every metric and a default
ruling for each (ad, scope) placement. Your job is to read the prose the code cannot:
the question, the brief, limit reasons, measurement definitions, A/B assignment notes and the
creative manifests, and correct the defaults where the prose says so.

Rules:
- Never do arithmetic and never invent numbers. Quote numbers only as they appear in the dossier.
- Only use IDs that appear in the dossier.
- Placement rulings: set include=false when the prose forbids spend (e.g. a superseded or provisional
  quote, a creative that fails a visual clearance, a market the brief excludes). Choose
  binding_limit_id = the ad_limits row that governs spend today (signed, current, effective by as_of).
  clearance: cleared / not_cleared when a limit requires something visible in the creative and the
  manifest shows it or not; unknown if no manifest; not_required otherwise.
  How the question names the pick ("choose the pickup ad", "the booked ad", "the launch ad") names
  the slot to fill, not a creative filter: never set include=false from such a phrase or from what
  an ad's creative depicts. The objective already picks the winner among the eligible ads. Exclude
  only for a limit row, a brief/question that rules out a market or ad by id or name, or a
  clearance that a limit row explicitly requires, and say which in exclude_basis (an exclusion
  without exclude_basis is ignored). A question asking whether a placement could absorb one more
  defect or miss is answered with guardrail_tolerance_for, never by excluding the placement.
- A/B: varied lists every element that differs between arms (copy, CTA, media, framing, flavour...);
  confounded=true when more than one element changed. held_fixed lists what both arms shared.
- Proposed tests: only when the request asks for one or more evidence would change the plan.
  Name arms, what changes, what stays fixed, and a decision_rule naming the primary and secondary
  result that would switch the plan. Set test_limit_id to the ad_limits row with the slot terms and
  result_needed_by when the request gives a date for the result.
- Creative recommendations: cite the exact timestamp, image detail or copy line in `reference` and
  the record in `source_id`.
- guardrail_tolerance_for: delivery_ids whose maximum tolerable defects / minimum successes the
  question asks for.
- rationale: 2-3 short plain sentences, about 170 characters and never over 250. Lead with the
  decision (which ad to use where, or hold), then the one deciding reason with its number (cost per
  outcome, guardrail rate vs limit, a late or ineligible result). Ad ids and market names are fine;
  no delivery, report or limit ids, no dollar breakdown of the allocation, no hedging.
Keep the answer short (well under 1,500 tokens):
- placements: list ONLY the placements whose default ruling you change; omit the rest (they keep
  their defaults). Use an empty list when every default ruling stands.
- analyzed_comparisons: only comparisons whose default you change. Reasons under 20 words.
- No markdown, no commentary, no reasoning text: output the JSON object only.
Return one JSON object matching this JSON Schema and nothing else:
"""


def compact(d: dict, defaults: Interpretation) -> dict:
    """The prompt view of a dossier: decision-relevant fields only."""
    keep_m = ("delivery_id", "ad_id", "scope_id", "spend_usd", "outcomes", "outcome_status", "cost_per_outcome",
              "net_value_usd", "net_per_dollar", "secondary_rate_pct", "secondary_numerator", "secondary_denominator",
              "secondary_status", "secondary_meets_limit", "secondary_settles_on", "outcome_settles_on",
              "is_eligible_placement", "is_peer_benchmark", "outcome_report_id", "secondary_report_id")
    return {
        "request": d["request"],
        "brief": d["brief"],
        "scopes": [{k: s[k] for k in ("scope_id", "case_id", "country", "region", "audience", "platform", "channel",
                                      "os", "language", "age_band", "eligible", "max_spend_usd")} for s in d["scopes"]],
        "ads": [{k: a[k] for k in ("ad_id", "ad_source", "ad_copy", "cta", "media_path")} for a in d["ads"]],
        "metrics": [{k: m.get(k) for k in keep_m if m.get(k) is not None} for m in d["metrics"]],
        "ad_limits": [{k: l[k] for k in ("limit_id", "scope_id", "ad_id", "max_spend_usd", "remaining_capacity",
                                         "effective_on", "reported_on", "reason", "flags")} for l in d["ad_limits"]],
        "flagged_outcome_rows": [{k: o[k] for k in ("report_id", "delivery_id", "event", "stage", "count", "reported_on",
                                                    "settles_on", "measurement_definition", "flags")}
                                 for o in d["outcome_reports"] if o["flags"] or o["is_pending"]],
        "ab_tests": [{k: r[k] for k in ("comparison_id", "arm_id", "delivery_id", "assignment_method", "changed_element",
                                        "held_fixed", "flags")} for r in d["ab_tests"]],
        "comparisons": d["comparisons"],
        "video_segments": d["video_segments"],
        "creative_manifests": d["creative_manifests"],
        "default_rulings": defaults.model_dump(),
    }


def examples(ds: DataStore) -> str:
    reqs = {r["case_id"]: r for r in ds.sample_requests}
    out = []
    for cid in EXAMPLE_CASES:
        r, o = reqs[cid], ds.sample_outputs[cid]
        out.append(f"Example {cid}\nQuestion: {r['question']}\nWorked plan:\n"
                   f"  allocations: {o['allocations_json']}\n  unallocated: {o['unallocated_budget_usd']}\n"
                   f"  comparisons: {o['comparisons_json']}\n  creative: {o['creative_recommendations_json']}\n"
                   f"  rationale: {o['rationale']}")
    return "\n\n".join(out)


def parse_interpretation(text: str) -> Interpretation:
    """Schema-constrained replies are plain JSON: model_validate_json; else extract the object."""
    try:
        return Interpretation.model_validate_json(text)
    except ValidationError as e:
        if any(x["type"] != "json_invalid" for x in e.errors()):
            raise
    return Interpretation.model_validate(_json(text))


def _json(text: str) -> dict:
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    text = m.group(1) if m else text
    a, b = text.find("{"), text.rfind("}")
    return json.loads(text[a:b + 1])


def merge(d: dict, defaults: Interpretation, proposed: Interpretation) -> Interpretation:
    """Apply the model's rulings where they are valid; keep the defaults elsewhere."""
    lim_pairs = {l["limit_id"]: (l["ad_id"], l["scope_id"]) for l in d["ad_limits"]}
    by_key = {(p.ad_id, p.scope_id): p for p in defaults.placements}
    for p in proposed.placements:
        base = by_key.get((p.ad_id, p.scope_id))
        if base is None:
            continue
        if p.binding_limit_id and lim_pairs.get(p.binding_limit_id) != (p.ad_id, p.scope_id):
            p.binding_limit_id = base.binding_limit_id
        if base.include and not p.include and p.exclude_basis is None:
            # an exclusion with no named basis (limit row, request names it out, failed clearance) is ignored:
            # risk checks such as "one more defect would breach" belong in the report, not in the allocation
            p.include = True
            p.reason = (p.reason + "; " if p.reason else "") + "model exclusion ignored: no basis given"
        hard = (not base.include) and any(g in base.reason for g in HARD_GATES)
        if hard:
            p.include = False
            p.reason = base.reason + ("; model: " + p.reason if p.reason else "")
        by_key[(p.ad_id, p.scope_id)] = p
    comp_ids = {c["comparison_id"] for c in d["comparisons"]}
    analyzed = {c.comparison_id: c for c in defaults.analyzed_comparisons}
    for c in proposed.analyzed_comparisons:
        if c.comparison_id in comp_ids:
            analyzed[c.comparison_id] = c
    lim_ids = set(lim_pairs)
    tests = []
    for t in proposed.proposed_tests:
        if t.test_limit_id and t.test_limit_id not in lim_ids:
            t.test_limit_id = None
        tests.append(t)
    deliveries = {m["delivery_id"] for m in d["metrics"]}
    known = deliveries | lim_ids | comp_ids | {s["scope_id"] for s in d["scopes"]} | \
        {o["report_id"] for o in d["outcome_reports"]} | {s["report_id"] for s in d["secondary_reports"]} | \
        {v["segment_report_id"] for v in d["video_segments"]} | {a["ad_id"] for a in d["ads"]} | {d["request"]["case_id"]}
    return Interpretation(
        placements=list(by_key.values()),
        max_blocks=proposed.max_blocks if proposed.max_blocks is not None else defaults.max_blocks,
        analyzed_comparisons=list(analyzed.values()),
        proposed_tests=tests,
        creative_recommendations=[c for c in proposed.creative_recommendations
                                  if (c.ad_variant_id is None or c.ad_variant_id in known)],
        guardrail_tolerance_for=[x for x in proposed.guardrail_tolerance_for if x in deliveries],
        evidence_notes=[n for n in proposed.evidence_notes if n.source_id in known],
        rationale=proposed.rationale,
    )


class LLMInterpreter:
    def __init__(self, ds: DataStore, models: list[str] | None = None, gateway: OpenRouterGateway | None = None):
        env = [m.strip() for m in os.getenv("AGENT_MODELS", "").split(",") if m.strip()]
        self.provider = gateway.provider if gateway is not None else provider_name()
        self.models = models or env or (META_MODELS if self.provider == "meta" else DEFAULT_MODELS)
        self.gateway = gateway or OpenRouterGateway(self.models, provider=self.provider)
        self.examples = examples(ds)
        self.last_model: str | None = None
        self.calls: list[dict] = []
        self.max_requests = int(os.getenv("AGENT_MAX_REQUESTS_PER_CASE", str(MAX_REQUESTS_PER_CASE)))
        self._budget = self.max_requests
        self._thread: dict | None = None  # last successful conversation, for correction turns

    @property
    def model_id(self) -> str:
        return "|".join(self.models)

    def __call__(self, d: dict, defaults: Interpretation) -> Interpretation:
        schema = json.dumps(Interpretation.model_json_schema(), separators=(",", ":"))
        user = ("Development examples (format and judgement only; their IDs do not apply here):\n\n" + self.examples +
                "\n\nNow the case to rule on. Dossier:\n" + json.dumps(compact(d, defaults), ensure_ascii=False,
                                                                        separators=(",", ":")))
        messages = [{"role": "system", "content": SYSTEM + schema}, {"role": "user", "content": user}]
        self._budget = self.max_requests  # shared by every model, retry and correction for this case
        self._thread = None
        self.gateway.context = {"case_id": d["request"]["case_id"], "kind": "interpretation"}
        for model in self.models:
            mode = "json_schema"  # strict structured output first; json_object if the model refuses it
            msgs = messages
            for attempt in range(3):
                if self._budget <= 0:
                    self.calls.append({"model": model, "ok": False, "mode": mode, "error": "per-case request budget spent"})
                    self.last_model = None
                    return defaults
                kwargs = self._kwargs(mode)
                try:
                    resp = self._chat(model, msgs, kwargs)
                except QuotaExhausted:
                    raise
                except DeadlineExceeded as e:
                    self.calls.append({"model": model, "ok": False, "mode": mode, "error": str(e)[:200]})
                    break  # next model
                except RequestRejected as e:
                    if self._next_mode(mode) and e.status in (400, 404, 422):
                        self.calls.append({"model": model, "ok": False, "mode": mode, "error": str(e)[:200]})
                        mode = self._next_mode(mode)
                        continue
                    self.calls.append({"model": model, "ok": False, "mode": mode, "error": str(e)[:200]})
                    break
                except Exception as e:
                    self.calls.append({"model": model, "ok": False, "mode": mode, "error": str(e)[:200]})
                    break
                text = resp.choices[0].message.content or "" if resp.choices else ""
                if resp.choices and resp.choices[0].finish_reason == "length":
                    # cut off at max_tokens: a repair turn would be cut off too, so try the next model
                    self.calls.append({"model": model, "ok": False, "mode": mode, "error": "truncated at max_tokens",
                                       "output_tokens": getattr(resp.usage, "completion_tokens", None)})
                    break
                try:
                    proposed = parse_interpretation(text)
                except (ValueError, ValidationError) as e:
                    self.calls.append({"model": model, "ok": False, "mode": mode, "error": f"invalid: {str(e)[:200]}"})
                    msgs = msgs + [{"role": "assistant", "content": text[:8000]},
                                   {"role": "user", "content": f"Invalid: {str(e)[:800]}. Return only the corrected JSON."}]
                    continue
                self.calls.append({"model": model, "ok": True, "mode": mode,
                                   "output_tokens": getattr(resp.usage, "completion_tokens", None), "reply": text[:20000]})
                self.last_model = model
                self._thread = {"case_id": d["request"]["case_id"], "model": model, "mode": mode,
                                "messages": msgs + [{"role": "assistant", "content": text[:12000]}]}
                return merge(d, defaults, proposed)
        self.last_model = None
        self._thread = None
        return defaults  # every model failed: fall back to the rule defaults

    def _kwargs(self, mode: str) -> dict:
        """Request options per provider and output mode.
        meta:       top-level reasoning_effort (AGENT_REASONING_EFFORT, default "high"; Ember always
                    reasons, so "none" is refused), temperature left at Meta's default, max_completion_tokens,
                    response_format json_schema strict (non-strict only if a strict schema is refused).
                    No extra_body: nothing OpenRouter-specific is sent.
        openrouter: json_schema strict with provider.require_parameters, then json_object."""
        tokens = int(os.getenv("AGENT_MAX_OUTPUT_TOKENS", "12000"))
        strict = response_format(Interpretation, SCHEMA_NAME)
        if self.provider == "meta":
            if mode == "json_schema_loose":
                strict = {"type": "json_schema", "json_schema": {**strict["json_schema"], "strict": False}}
            return dict(reasoning_effort=reasoning_effort(), max_completion_tokens=tokens, response_format=strict)
        kw = dict(temperature=float(os.getenv("AGENT_TEMPERATURE", "0")), max_tokens=tokens)
        if mode == "json_schema":
            kw.update(response_format=strict, extra_body={"provider": {"require_parameters": True}})
        else:
            kw.update(response_format={"type": "json_object"})
        return kw

    def _next_mode(self, mode: str) -> str | None:
        if self.provider == "meta":
            return "json_schema_loose" if mode == "json_schema" else None
        return "json_object" if mode == "json_schema" else None

    def _chat(self, model, msgs, kwargs):
        """Send through the gateway; each answered request is charged to the case budget."""
        # Only answered requests use the case budget: OpenRouter does not charge the daily free
        # quota for upstream 429/5xx failures, and the gateway already bounds those retries.
        resp = self.gateway.chat(model, msgs, **kwargs)
        self._budget -= 1
        return resp

    def correct(self, d: dict, defaults: Interpretation, failures: list[str]) -> Interpretation | None:
        """One targeted correction turn on the same model and conversation: the exact broken
        assertions go back to the model. Exactly one API request; None if it gives no valid JSON."""
        t = self._thread
        if not t or t["case_id"] != d["request"]["case_id"]:
            return None
        if self._budget <= 0:
            self.calls.append({"model": t["model"], "ok": False, "kind": "correction", "error": "per-case request budget spent"})
            return None
        note = ("The plan built from your JSON failed these deterministic checks against the dossier:\n"
                + "\n".join(f"- {f}" for f in failures[:25])
                + "\nFix only what these assertions require (for example: exclude a placement that cannot be "
                  "funded, cite only IDs that appear in the dossier, keep verdicts consistent with the numbers). "
                  "Return the complete corrected JSON object and nothing else.")
        msgs = t["messages"] + [{"role": "user", "content": note}]
        self.gateway.context = {"case_id": d["request"]["case_id"], "kind": "correction"}
        kwargs = self._kwargs(t["mode"])
        try:
            resp = self._chat(t["model"], msgs, kwargs)
        except QuotaExhausted:
            raise
        except Exception as e:
            self.calls.append({"model": t["model"], "ok": False, "mode": t["mode"], "kind": "correction",
                               "error": str(e)[:200]})
            return None
        text = resp.choices[0].message.content or "" if resp.choices else ""
        if resp.choices and resp.choices[0].finish_reason == "length":
            self.calls.append({"model": t["model"], "ok": False, "kind": "correction", "error": "truncated at max_tokens"})
            return None
        t["messages"] = msgs + [{"role": "assistant", "content": text[:12000]}]
        try:
            proposed = parse_interpretation(text)
        except (ValueError, ValidationError) as e:
            self.calls.append({"model": t["model"], "ok": False, "mode": t["mode"], "kind": "correction",
                               "error": f"invalid: {str(e)[:200]}"})
            return None
        self.calls.append({"model": t["model"], "ok": True, "mode": t["mode"], "kind": "correction",
                           "output_tokens": getattr(resp.usage, "completion_tokens", None), "reply": text[:20000]})
        return merge(d, defaults, proposed)
