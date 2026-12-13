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
from agent.engine.accept import gated_plan  # noqa: E402
from agent.engine.gate import GATE_VERSION, IdIndex  # noqa: E402
from agent.engine.verify import COLUMNS, verify_plan  # noqa: E402
from agent.llm.gateway import QuotaExhausted  # noqa: E402
from agent.media.lookup import MediaLookup  # noqa: E402

RULES_VERSION = f"rules-v1+{GATE_VERSION}"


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
    ap.add_argument("--audit", default=str(CODE / ".cache" / "gate_audit.jsonl"))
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
    index = IdIndex(ds)
    rows, audits = [], []
    stats = {"cached": 0, "model": 0, "rules": 0, "rules_repaired": 0, "unverified": 0, "fallback_rules": 0}
    quota_hit = False
    for i, r in enumerate(reqs, 1):
        d = build_dossier(ds, r, media)
        fp = fingerprint(d, version, model)
        plan = cache.get(fp)
        if plan is not None and not verify_plan(plan, d, index):  # cached plans are re-gated too
            stats["cached"] += 1
            audits.append({"case_id": r["case_id"], "accepted": "cached", "attempts": []})
            rows.append(plan)
            continue
        use = interp if (interp and not quota_hit) else None
        try:
            plan, audit = gated_plan(ds, r, media, interpreter=use, dossier=d, index=index)
        except QuotaExhausted as e:
            print(f"[quota] {e}; remaining cases use rules only and are not cached as model plans", file=sys.stderr)
            quota_hit, use = True, None
            plan, audit = gated_plan(ds, r, media, interpreter=None, dossier=d, index=index)
        used_model = bool(use) and interp.last_model is not None
        if use and not used_model:
            stats["fallback_rules"] += 1
        stats[audit["accepted"]] += 1
        if audit["accepted"] != "model" and use:
            for att in audit["attempts"]:
                if not att["passed"]:
                    print(f"[gate] {r['case_id']} {att['attempt']} rejected: {att['failures'][:3]}", file=sys.stderr)
        elif audit["accepted"] == "unverified" or audit["accepted"] == "rules_repaired":
            print(f"[gate] {r['case_id']} {audit['accepted']}: {audit['attempts'][0]['failures'][:3]}", file=sys.stderr)
        audits.append(audit)
        plan.pop("_trace", None)
        # only cache what the configured pipeline actually produced, and only if it passed the gate
        if not quota_hit and (not interp or used_model):
            cache.put(fp, r["case_id"], version, model, plan, verified=audit["accepted"] != "unverified")
        rows.append(plan)
        if i % 50 == 0:
            print(f"{i}/{len(reqs)} {stats}", file=sys.stderr)
    Path(a.audit).parent.mkdir(parents=True, exist_ok=True)
    with open(a.audit, "w", encoding="utf-8") as f:
        for x in audits:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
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
