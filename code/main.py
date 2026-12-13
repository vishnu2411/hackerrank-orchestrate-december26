"""Generate output.csv for every scored request.

    python code/main.py                 # all 500 requests, model interpretation on
    python code/main.py --no-llm        # rules only (no API calls)
    python code/main.py --resume        # keep rows already in output.csv, do the rest
    python code/main.py --cases case_36 case_37 --out /tmp/x.csv
    python code/main.py --workers 4     # 4 cases in flight at once (separate processes)
    python code/main.py --split dev --out code/eval/runs/dev.csv   # labelled sample cases

With the model on, there is no rule-based fallback: a case whose model plan
still fails after the corrections (or that no model answered) goes to the
review queue, and an exhausted daily quota stops the run (finish with --resume).

Per case: cache hit (re-gated) or gated_plan() -> model plan, up to two targeted
correction turns with the exact broken assertions, rules fallback, quarantine.
Only verified rows are cached and appended (pandas, one row at a time) to the
output CSV; every case gets a JSON-lines audit record; cases nothing could
verify go to the review_queue table in code/.cache/decisions.sqlite instead.
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))

from agent.cache import DecisionCache, fingerprint  # noqa: E402
from agent.data import DataStore  # noqa: E402
from agent.dossier import build_dossier  # noqa: E402
from agent.engine.accept import MAX_CORRECTIONS, gated_plan  # noqa: E402
from agent.engine.gate import GATE_VERSION, IdIndex  # noqa: E402
from agent.engine.verify import COLUMNS, verify_plan  # noqa: E402
from agent.llm.gateway import QuotaExhausted  # noqa: E402
from agent.media.lookup import MediaLookup  # noqa: E402

RULES_VERSION = f"rules-v3+{GATE_VERSION}"


def to_row(plan: dict) -> dict:
    return {c: json.dumps(plan[c], ensure_ascii=False) if c.endswith("_json") else plan[c] for c in COLUMNS}


def append_row(path: Path, plan: dict) -> None:
    """Append one verified row; the header is written with the first row."""
    new = not path.exists() or path.stat().st_size == 0
    pd.DataFrame([to_row(plan)], columns=COLUMNS).to_csv(path, mode="a", header=new, index=False,
                                                         encoding="utf-8", lineterminator="\n")


def main(argv=None) -> int:
    try:
        from dotenv import load_dotenv
        load_dotenv(CODE.parent / ".env")
    except ImportError:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--out", default=str(CODE.parent / "output.csv"))
    ap.add_argument("--audit", default=str(CODE / ".cache" / "audit_trace.jsonl"))
    ap.add_argument("--resume", action="store_true", help="keep rows already in --out and skip those cases")
    ap.add_argument("--max-corrections", type=int, default=MAX_CORRECTIONS)
    ap.add_argument("--workers", type=int, default=1, help="cases in flight at once (model mode)")
    ap.add_argument("--split", choices=["dev", "holdout"], help="run labelled sample cases instead of the scored set")
    a = ap.parse_args(argv)

    ds = DataStore()
    media = MediaLookup(ds)
    if a.split:
        from eval.splits import load_split
        ids = set(load_split(a.split))  # holdout needs HOLDOUT_UNLOCK=1
        pool = [r for r in ds.sample_requests if r["case_id"] in ids]
    else:
        pool = ds.requests
    reqs = [r for r in pool if not a.cases or r["case_id"] in a.cases]
    out, audit_path = Path(a.out), Path(a.audit)
    done = set()
    if a.resume and out.exists() and out.stat().st_size:
        done = set(pd.read_csv(out, usecols=["case_id"], dtype=str).case_id)
    elif out.exists():
        out.unlink()  # a fresh run starts a fresh file; rows are appended as they verify
    audit_path.parent.mkdir(parents=True, exist_ok=True)

    interp = None
    if not a.no_llm:
        from agent.engine.interpret_llm import PROMPT_VERSION, LLMInterpreter
        interp = LLMInterpreter(ds)
        version, model = f"{RULES_VERSION}+{PROMPT_VERSION}", interp.model_id
    else:
        version, model = RULES_VERSION, "none"
    cache = DecisionCache()
    index = IdIndex(ds)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    stats = {k: 0 for k in ("resumed", "cached", "model", "model_corrected", "rules", "rules_repaired",
                            "quarantined", "model_rejected", "no_model_answer", "corrections")}
    quota_hit = False

    def record(cid, fp, plan, audit, use, used_model, calls):
        """Book one finished case: stats, cache, audit line, CSV row (main process only)."""
        if use and not used_model:
            stats["no_model_answer"] += 1
        if interp:
            audit["llm_calls"] = calls
        stats[audit["accepted"]] += 1
        stats["model_rejected"] += bool(audit.get("model_rejected"))
        stats["corrections"] += audit.get("corrections_used", 0)
        for att in audit["attempts"]:
            if not att["passed"] and (use or audit["accepted"] != "rules"):
                print(f"[gate] {cid} {att['attempt']} rejected: {att['failures'][:3]}", file=sys.stderr)
        if audit["accepted"] == "quarantined":
            cache.quarantine(fp, cid, run_id, audit, {k: v for k, v in (plan or {}).items() if k != "_trace"})
        elif not interp or used_model:
            # only cache what the configured pipeline produced, and only once it verified
            plan.pop("_trace", None)
            cache.put(fp, cid, version, model, plan, verified=True)
        finish(cid, fp, plan, audit)

    def finish(cid, fp, plan, audit):
        audit.update(run_id=run_id, fingerprint=fp, at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        with open(audit_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(audit, ensure_ascii=False, default=str) + "\n")
        if audit["accepted"] != "quarantined":
            plan.pop("_trace", None)
            append_row(out, plan)
            cache.resolve(cid)

    todo = []  # (request, fingerprint) pairs that need the pipeline
    for r in reqs:
        cid = r["case_id"]
        if cid in done:
            stats["resumed"] += 1
            continue
        d = build_dossier(ds, r, media)
        fp = fingerprint(d, version, model)
        plan = cache.get(fp)
        if plan is not None and not verify_plan(plan, d, index):  # cached plans are re-gated too
            stats["cached"] += 1
            finish(cid, fp, plan, {"case_id": cid, "accepted": "cached", "attempts": []})
        else:
            todo.append((r, fp, d))

    finished = 0
    if a.workers > 1 and todo:
        # N cases in flight at once; each worker process has its own data store and model client,
        # and only this process writes the CSV, cache and audit trace.
        from concurrent.futures import ProcessPoolExecutor, as_completed
        from agent.parallel import init_worker, run_case
        with ProcessPoolExecutor(max_workers=a.workers, initializer=init_worker,
                                 initargs=(interp is not None,)) as ex:
            futs = {ex.submit(run_case, r, a.max_corrections): (r, fp) for r, fp, _ in todo}
            for fut in as_completed(futs):
                r, fp = futs[fut]
                res = fut.result()
                if res.get("quota"):
                    if not quota_hit:
                        print(f"[quota] {res['quota']}; stopping: rerun with --resume when quota resets", file=sys.stderr)
                        quota_hit = True
                        for f in futs:
                            f.cancel()
                    continue
                record(r["case_id"], fp, res["plan"], res["audit"], interp, res["used_model"], res["calls"])
                finished += 1
                if finished % 25 == 0:
                    print(f"{finished}/{len(todo)} {stats}", file=sys.stderr, flush=True)
    else:
        for i, (r, fp, d) in enumerate(todo, 1):
            use = interp if (interp and not quota_hit) else None
            calls_before = len(interp.calls) if interp else 0
            try:
                plan, audit = gated_plan(ds, r, media, interpreter=use, dossier=d, index=index,
                                         max_corrections=a.max_corrections, rules_fallback=use is None)
            except QuotaExhausted as e:
                print(f"[quota] {e}; stopping. {len(todo) - i + 1} case(s) left: rerun with --resume when quota resets",
                      file=sys.stderr)
                quota_hit = True
                break
            used_model = bool(use) and interp.last_model is not None
            record(r["case_id"], fp, plan, audit, use, used_model, interp.calls[calls_before:] if interp else [])
            if i % 50 == 0:
                print(f"{i}/{len(todo)} {stats}", file=sys.stderr)

    if out.exists() and out.stat().st_size:
        # rows land in completion order; rewrite them in request order
        order = {r["case_id"]: k for k, r in enumerate(pool)}
        df = pd.read_csv(out, dtype=str, keep_default_na=False)
        df = df.drop_duplicates("case_id", keep="last")
        df.sort_values("case_id", key=lambda c: c.map(order)).to_csv(out, index=False, encoding="utf-8",
                                                                        lineterminator="\n")
    written = len(pd.read_csv(out, usecols=["case_id"])) if out.exists() and out.stat().st_size else 0
    print(f"wrote {written}/{len(reqs)} rows to {out} {stats}", file=sys.stderr)
    if stats["quarantined"]:
        print(f"{stats['quarantined']} case(s) in review_queue: "
              f"{[q['case_id'] for q in cache.review_queue()]}", file=sys.stderr)
    return 2 if quota_hit else 0


if __name__ == "__main__":
    sys.exit(main())
