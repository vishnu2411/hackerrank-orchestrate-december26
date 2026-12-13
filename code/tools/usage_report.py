"""Token and cost report from code/.cache/llm_calls.jsonl (one line per model call).

    python tools/usage_report.py --run holdout_llm_20261213T101500Z --out evaluation/test-llm-usage.md
    python tools/usage_report.py --since 2026-12-13T10:00:00+00:00 --out ...
    python tools/usage_report.py --run full-500 --cases-from ../output.csv --out evaluation/usage_report.md

Lists every call (case, kind, model, status, HTTP requests incl. retries, input /
output / reasoning tokens, seconds) and the totals the problem statement asks for:
providers and models, number of model calls, input and output tokens, total and
average tokens per request, estimated total cost and cost per request.
Cost uses LLM_INPUT_COST_PER_MTOK / LLM_OUTPUT_COST_PER_MTOK (USD per million tokens).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

CODE = Path(__file__).resolve().parents[1]
LOG = CODE / ".cache" / "llm_calls.jsonl"


def load(run: str | None = None, since: str | None = None, path: Path = LOG) -> pd.DataFrame:
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for c, v in (("run", None), ("provider", None), ("case_id", None), ("kind", None), ("http_requests", 1),
                 ("reasoning_tokens", None)):
        if c not in df:
            df[c] = v
    # older lines have no provider: OpenRouter model IDs end in ":free", everything else went to Meta
    guess = df["model"].map(lambda m: "openrouter" if str(m).endswith(":free") or "/" in str(m) else "meta")
    df["provider"] = df["provider"].fillna(guess)
    if run:
        df = df[df["run"] == run]
    if since:
        df = df[df["at"] >= since]
    return df.reset_index(drop=True)


def _rate(name: str) -> float | None:
    v = os.getenv(name)
    try:
        return float(v) if v not in (None, "") else None
    except ValueError:
        return None


def render(df: pd.DataFrame, title: str, requests: int | None = None) -> str:
    if df.empty:
        return f"# {title}\n\nNo model calls recorded for this run.\n"
    cin, cout = _rate("LLM_INPUT_COST_PER_MTOK"), _rate("LLM_OUTPUT_COST_PER_MTOK")
    df = df.copy()
    df["total_tokens"] = df.input_tokens + df.output_tokens
    have_cost = cin is not None and cout is not None
    if have_cost:
        df["cost_usd"] = df.input_tokens / 1e6 * cin + df.output_tokens / 1e6 * cout
    calls, reqs = len(df), int(df.http_requests.fillna(1).sum())
    tin, tout = int(df.input_tokens.sum()), int(df.output_tokens.sum())
    ok = int((df.status == "ok").sum())
    lines = [f"# {title}", "",
             f"Period: {df['at'].min()} to {df['at'].max()} (UTC)", "",
             "## Summary", "",
             "| Item | Value |", "|---|---|",
             f"| Providers | {', '.join(sorted(df.provider.dropna().unique()))} |",
             f"| Models | {', '.join(sorted(df.model.unique()))} |",
             f"| Model calls | {calls} ({ok} answered, {calls - ok} failed) |",
             f"| HTTP requests (incl. retries) | {reqs} |",
             f"| Cases with calls | {df.case_id.nunique()} |",
             f"| Input tokens | {tin:,} |", f"| Output tokens | {tout:,} |",
             f"| Total tokens | {tin + tout:,} |",
             f"| Requests in the run | {requests or calls} |",
             f"| Average tokens per request | {(tin + tout) / (requests or calls):,.0f} (input {tin / (requests or calls):,.0f}, "
             f"output {tout / (requests or calls):,.0f}) |",
             f"| Average tokens per model call | {(tin + tout) / calls:,.0f} |",
             f"| Average seconds per call | {df.seconds.mean():.1f} |"]
    if df.reasoning_tokens.notna().any():
        lines.append(f"| Reasoning tokens (within output) | {int(df.reasoning_tokens.fillna(0).sum()):,} |")
    if have_cost:
        lines += [f"| Estimated total cost | ${df.cost_usd.sum():.4f} (input ${cin}/M, output ${cout}/M tokens) |",
                  f"| Estimated cost per request | ${df.cost_usd.sum() / (requests or calls):.5f} |"]
    else:
        lines += ["| Estimated cost | not computed: set LLM_INPUT_COST_PER_MTOK and LLM_OUTPUT_COST_PER_MTOK |"]
    lines += ["", "## By model", "", "| Model | Calls | Answered | Input tokens | Output tokens |", "|---|---|---|---|---|"]
    for m, g in df.groupby("model"):
        lines.append(f"| {m} | {len(g)} | {int((g.status == 'ok').sum())} | {int(g.input_tokens.sum()):,} | {int(g.output_tokens.sum()):,} |")
    lines += ["", "## Per call", "",
              "| # | Time (UTC) | Case | Kind | Model | Status | HTTP req | Input | Output | Reasoning | Seconds |"
              + (" Cost USD |" if have_cost else ""),
              "|---|---|---|---|---|---|---|---|---|---|---|" + ("---|" if have_cost else "")]
    for i, r in df.iterrows():
        status = str(r.status).replace("|", "/")[:60]
        rt = "" if pd.isna(r.reasoning_tokens) else int(r.reasoning_tokens)
        lines.append(f"| {i + 1} | {r['at']} | {r.case_id or ''} | {r.kind or ''} | {r.model} | {status} | "
                     f"{int(r.http_requests or 1)} | {int(r.input_tokens):,} | {int(r.output_tokens):,} | {rt} | {r.seconds} |"
                     + (f" {r.cost_usd:.5f} |" if have_cost else ""))
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--since")
    ap.add_argument("--cases-from", help="CSV whose case_id column limits the report (e.g. ../output.csv)")
    ap.add_argument("--requests", type=int, help="requests in the run (per-request averages); default = rows in --cases-from")
    ap.add_argument("--title", default="Model usage")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        from dotenv import load_dotenv
        load_dotenv(CODE.parent / ".env")
    except ImportError:
        pass
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = load(a.run, a.since)
    keep = set()
    if a.cases_from:
        keep = set(pd.read_csv(a.cases_from, usecols=["case_id"], dtype=str).case_id)
    if a.cases_from and not df.empty:
        keep = set(pd.read_csv(a.cases_from, usecols=["case_id"], dtype=str).case_id)
        df = df[df["case_id"].isin(keep)].reset_index(drop=True)
    n = a.requests or (len(keep) if a.cases_from else None)
    out.write_text(render(df, a.title, n), encoding="utf-8", newline="\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
