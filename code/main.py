"""Generate output.csv for every scored request.

    python code/main.py                 # all 500 requests, model interpretation on
    python code/main.py --no-llm        # rules only (no API calls)
    python code/main.py --cases case_36 case_37 --out /tmp/x.csv

Plans are cached by (dossier fingerprint, prompt version, model chain); a
verified cached plan costs no API call. Rows are written in request order.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))

from agent.cache import DecisionCache, fingerprint  # noqa: E402
from agent.data import DataStore  # noqa: E402
from agent.dossier import build_dossier  # noqa: E402
from agent.engine import plan_case  # noqa: E402
from agent.engine.verify import COLUMNS, verify_plan  # noqa: E402
from agent.llm.gateway import QuotaExhausted  # noqa: E402
from agent.media.lookup import MediaLookup  # noqa: E402

RULES_VERSION = "rules-v1"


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
    a = ap.parse_args(argv)

    ds = DataStore()
    media = MediaLookup(ds)
    reqs = [r for r in ds.requests if not a.cases or r["case_id"] in a.cases]
    interp = None
    if not a.no_llm:
        from agent.engine.interpret_llm import PROMPT_VERSION, LLMInterpreter
        interp = LLMInterpreter(ds)
        version, model = f"{RULES_VERSION}+{PROMPT_VERSION}", interp.model_id
    else:
        version, model = RULES_VERSION, "none"
    cache = DecisionCache()
    rows, stats = [], {"cached": 0, "computed": 0, "unverified": 0, "fallback_rules": 0}
    quota_hit = False
    for i, r in enumerate(reqs, 1):
        d = build_dossier(ds, r, media)
        fp = fingerprint(d, version, model)
        plan = cache.get(fp)
        if plan is not None:
            stats["cached"] += 1
        else:
            use = interp if (interp and not quota_hit) else None
            try:
                plan = plan_case(ds, r, media, interpreter=use, dossier=d)
            except QuotaExhausted as e:
                print(f"[quota] {e}; remaining cases use rules only and are not cached as model plans", file=sys.stderr)
                quota_hit = True
                plan = plan_case(ds, r, media, interpreter=None, dossier=d)
            used_model = bool(use) and interp.last_model is not None
            if use and not used_model:
                stats["fallback_rules"] += 1
            errs = verify_plan(plan, d)
            if errs:
                stats["unverified"] += 1
                print(f"[verify] {r['case_id']}: {errs}", file=sys.stderr)
            plan.pop("_trace", None)
            stats["computed"] += 1
            # only cache what the configured pipeline actually produced
            if not quota_hit and (not interp or used_model):
                cache.put(fp, r["case_id"], version, model, plan, verified=not errs)
        rows.append(plan)
        if i % 50 == 0:
            print(f"{i}/{len(reqs)} {stats}", file=sys.stderr)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for p in rows:
            w.writerow([p["case_id"]] + [json.dumps(p[c], ensure_ascii=False) if c.endswith("_json") else p[c]
                                         for c in COLUMNS[1:]])
    print(f"wrote {len(rows)} rows to {a.out} {stats}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
