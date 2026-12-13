# Campaign budget agent: "Are the Campaigns Working?"

This agent reads each marketing request together with the dataset records visible at the request's `as_of` cutoff. For each request it recommends ads, scopes and amounts, reports the supporting metrics, compares the A/B tests, cites evidence and writes a short rationale. It writes one row per request to `output.csv`.

The language model reads the prose that code can't: questions, briefs, limit reasons, A/B notes and creative manifests. All arithmetic, the allocation and the checks are done in deterministic code.

## Setup

These steps assume the challenge repository checkout, with `dataset/` in place.

1. Put the contents of this ZIP in `code/` at the repo root.
2. Install the dependencies:
   ```bash
   python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r code/requirements.txt
   ```
3. Copy `code/.env.example` to `.env` at the repo root and fill in `MODEL_API_KEY`.
   - This is the key for the Meta Model API, `https://api.meta.ai/v1`, with model `muse-ember-1.1`.
   - Optionally set `LLM_INPUT_COST_PER_MTOK` and `LLM_OUTPUT_COST_PER_MTOK` so the usage report can show costs.
   - Keys stay in `.env` and never go in any submitted file.

The media index (`code/data/media_index.json`) ships with the code, so the scored run makes no media model calls. `python -m agent.media.indexer` rebuilds it. Rebuilding needs an OpenRouter key, ffmpeg and faster-whisper.

## Reproduce `output.csv`

Run this from the repo root:

```bash
python code/main.py --workers 4
```

- **Inputs and output.** The run reads all 500 rows of `dataset/marketing_requests.csv` and writes `output.csv` at the repo root, in request order.
- **Workers.** `--workers 4` keeps 4 cases in flight, each in its own process. Only the parent process writes the CSV, the cache and the audit trace.
- **Resuming.** `--resume` continues an interrupted run.
- **Rules-only mode.** `--no-llm` is a rules-only diagnostic and is not the submission mode.

### The submitted run

The submitted `output.csv` came from the full run of 2026-12-13, 11:17–11:39 UTC. All 500 cases were answered by the model: 499 accepted on the first answer and 1 after one gate correction. No case fell back to rules and none was quarantined.

That run used commit `df13739`, split into 5 parallel shards of `main.py --cases ...` that were merged in request order. The same code later gained the built-in `--workers` option and a test-price fallback (a named slot row with no price now takes the price from the question). Those changes can alter a few proposed-test cost fields.

`evaluation/usage_report.md` and `evaluation/traces/full_run_audit.jsonl` cover that run.

## Reproduce the evaluator results and usage report

```bash
cd code
python evaluation/main.py --run ../output.csv --audit "evaluation/traces/*.jsonl"   # -> evaluation/evaluation.md
python tools/usage_report.py --run full-500 --cases-from ../output.csv --out evaluation/usage_report.md
python -m pytest -q tests                                                      # unit tests and synthetic trap suite
python -m eval.evaluate --split dev                                            # sample-based scoring (dev split)
```

The usage report reads the call log, filtered by the run tag `LLM_RUN_TAG=full-500`. Use `--since <ISO time>` instead if the run was untagged.

## How a case is decided

1. **Dossier** (`agent/dossier.py`, `agent/data.py`). The 8 SQLite sources are opened read-only, and every query is filtered at `as_of` in SQL.
   - **Outcome reports:** the latest snapshot reported by `as_of` is used. A count still pending at the cutoff stays pending.
   - **Funnel rows:** only `stage=outcome` rows for the request's `success_event` count. Decoy funnel rows are ignored.
   - **Ad limits:** the governing row is the latest one that is signed, current, approved and effective by `as_of`.
   - **Per-ad contribution:** for net-value cases it comes from the request column, then the signed finance limit, then the question text.
   - **Creative facts:** taken from the media index, which holds labelled frames, the transcript and image details.
2. **Default ruling** (`agent/engine/rules.py`). For each (ad, scope) placement, code rules on eligibility, delivery history, confirmed primary outcome and the secondary-limit verdict. The verdict is computed exactly with fractions.
3. **Model interpretation** (`agent/engine/interpret_llm.py`).
   - **Call format:** one call per case returns a strict JSON-schema delta, which may contain:
     - placement rulings the prose changes;
     - which limit row binds;
     - A/B readings (what varied, what was held fixed, whether the test was confounded);
     - proposed tests;
     - creative recommendations with timestamps;
     - evidence notes and a rationale.
   - **Constraints on the model:**
     - It cannot reopen a hard gate.
     - Any exclusion of a placement must name a basis: a limit row, the request ruling the placement out, or a failed clearance. Otherwise it is ignored.
     - It never supplies numbers.
4. **Plan** (`agent/engine/plan.py`, `allocation.py`). A MILP maximises the request's objective within the budget, scope caps and active limits.
   - Signed indivisible bookings are funded as whole blocks.
   - The leftover budget becomes `unallocated_budget_usd`.
   - Metrics are reported for eligible placements.
5. **Gate and acceptance** (`agent/engine/gate.py`, `accept.py`). Five checks run on every plan:
   - **G1** budget to the cent;
   - **G2** eligibility;
   - **G3** caps and limits;
   - **G4** secondary-limit verdicts;
   - **G5** every cited ID exists before the cutoff.

   A plan that fails gets at most 2 correction turns that quote the exact failures. If it still fails, the case goes to a review queue (`.cache/decisions.sqlite`) instead of being written. The model pipeline has no silent rule fallback.

   Verified plans are cached by a fingerprint of the dossier, the prompt version and the model.

### How comparisons are used

- **Completed A/B tests.** Each test in `ab_tests.sqlite` that is visible by `as_of` is analysed arm by arm, using spend, qualifying outcomes, cost per outcome and the secondary rate with its limit verdict.
  - The model lists every element that differs between the arms and what both arms shared.
  - When more than one element changed, the test is marked confounded. The result then credits the whole ad, never a single element.
  - Arms that leaked outside the roster are flagged as not comparable.
  - Today's allocation uses only the outcome metrics. Comparisons explain the decision or propose what to test next.
- **Proposed tests.** These name the arms, what changes, what stays fixed and the decision rule on the primary and secondary metrics.
  - When the request or a slot limit gives prices, code adds up both arms and any setup fee. It compares that to the budget left after the rollout (`fits_budget`) and checks the audience size.
  - When a result date is given, code adds delivery days plus review days (`fits_deadline`).

## How the evaluator reviews decisions (`evaluation/main.py`)

For every scored case the evaluator rebuilds the evidence available at the cutoff and reviews the submitted row in four steps:

1. **Contract:** columns, JSON arrays and field types.
2. **Gate:** G1–G5 are re-run independently of the agent's own acceptance.
3. **Reasoning:** each reported metric is recomputed from the raw reports.
4. **Decision review:**
   - The allocation is compared with the deterministic default ruling. A difference is marked REVIEW, with the model's stated reason.
   - Asked-for content is checked: an analysed A/B test when the case has one, and a test proposal when the question asks for one.

Each case gets a verdict: PASS, REVIEW or FAIL. The relevant steps come from the agent's audit trace (`evaluation/traces/*.jsonl`): model calls, gate attempts, corrections and the accepted path.

Separately, `eval/evaluate.py` scores the 37 worked samples, split into 9 dev cases and 28 locked held-out cases. It checks exact allocations, metric accuracy and the synthetic trap suite in `tests/`.

## Cost and nondeterminism

- **Model and cost.** The model is `muse-ember-1.1` on the Meta Model API, with `reasoning_effort=high`. Each case takes about 11.5k tokens (8.6k in, 3k out) and about 15 s per call. The full run makes about 500 calls and costs roughly $0.80 at $0.07/M input and $0.35/M output tokens. `evaluation/usage_report.md` has the exact figures.
- **Temperature.** Temperature is left unset (the provider default), so a rerun can return different placement rulings, test wording or rationale for the same case. Code limits the effect:
  - every number is computed in code;
  - the gate rejects any plan that breaks budget, eligibility, limits, guardrails or evidence;
  - model exclusions without a named basis are ignored.
- **Reruns and the cache.** A verified plan is cached. Rerunning with the same data, prompt version and model returns the cached plan unless `.cache/` is cleared.
- **Measured stability.** Across repeated held-out runs, exact allocation stayed at 27/28 or better, with every metric matching.

## Layout

| Path | Role |
|---|---|
| `main.py` | Batch entry point: produces `output.csv` |
| `agent/` | Data access, dossier, limits, media lookup, model gateway, engine (rules, allocation, plan, gate, acceptance) |
| `agent/llm/gateway.py` | The single route for model calls: deadline, retries, quota, per-call usage log |
| `evaluation/main.py` | Full-run evaluator: writes `evaluation/evaluation.md` |
| `evaluation/usage_report.md` | Token and cost report for the run that produced `output.csv` |
| `evaluation/traces/` | Scored agent traces (one audit record per case, including its model calls) |
| `eval/` | Sample-based scoring (dev and held-out splits) and output comparison |
| `tools/` | Usage report, cache audit, data checks |
| `tests/` | Unit tests and the synthetic trap suite |
