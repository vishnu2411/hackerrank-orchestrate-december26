"""Development / held-out split of the 37 labelled sample cases.

    python -m eval.splits          # (re)write data/splits.json and print a summary

The 9 development cases may be read freely (few-shot examples, rule tuning).
The 28 held-out cases stay untouched until a final check: ``load_split("holdout")``
refuses unless HOLDOUT_UNLOCK=1 is set, and the file stores a hash of the
held-out IDs so any edit to the list is detected.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = CODE_DIR.parent / "dataset"
SPLITS_PATH = CODE_DIR / "data" / "splits.json"

# case_id -> the sample pattern it stands for (chosen by Vishnu, 2026-12-13)
DEV_CASES: dict[str, str] = {
    "case_01": "Completed A/B with a pending guardrail, plus a video opening recommendation",
    "case_02": "Ineligible audience decoy (city name alone gives the wrong scope)",
    "case_03": "Outcome maximisation with an integer defect tolerance under the limit",
    "case_11": "Reverse >= guardrail operator (floor instead of ceiling)",
    "case_12": "Net value per dollar and booking order",
    "case_13": "Zero allocation: nothing can be committed today",
    "case_32": "Confounded two-variable A/B test (credit the full ad, not one element)",
    "case_35": "Zero-cap operational limit, money left unallocated",
    "case_636": "Proposed test: per-arm cost against budget left after rollout",
}


def _hash(ids: list[str]) -> str:
    return hashlib.sha256(",".join(sorted(ids)).encode()).hexdigest()


def build() -> dict:
    req = pd.read_csv(DATASET_DIR / "sample_marketing_requests.csv")
    out = pd.read_csv(DATASET_DIR / "sample_output.csv")
    ids = req["case_id"].tolist()
    if set(ids) != set(out["case_id"]):
        raise ValueError("sample requests and worked plans do not cover the same case IDs")
    missing = set(DEV_CASES) - set(ids)
    if missing:
        raise ValueError(f"dev cases not in samples: {sorted(missing)}")
    holdout = [c for c in ids if c not in DEV_CASES]
    dev = req[req.case_id.isin(DEV_CASES)]
    return {
        "dev": [{"case_id": c, "pattern": DEV_CASES[c]} for c in ids if c in DEV_CASES],
        "holdout": holdout,
        "holdout_sha256": _hash(holdout),
        "summary": {
            "dev_objectives": dev.objective.value_counts().to_dict(),
            "holdout_objectives": req[req.case_id.isin(holdout)].objective.value_counts().to_dict(),
        },
    }


def write(path: Path = SPLITS_PATH) -> dict:
    data = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    return data


def load_split(name: str, path: Path = SPLITS_PATH) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if name == "dev":
        return [d["case_id"] for d in data["dev"]]
    if name == "holdout":
        if _hash(data["holdout"]) != data["holdout_sha256"]:
            raise RuntimeError("held-out list was edited; regenerate with python -m eval.splits")
        if os.getenv("HOLDOUT_UNLOCK") != "1":
            raise PermissionError("held-out cases are locked; set HOLDOUT_UNLOCK=1 for the final check only")
        return list(data["holdout"])
    raise KeyError(name)


if __name__ == "__main__":
    d = write()
    print(f"dev {len(d['dev'])}: {', '.join(x['case_id'] for x in d['dev'])}")
    print(f"holdout {len(d['holdout'])} (locked), sha256 {d['holdout_sha256'][:12]}")
    print(json.dumps(d["summary"]))
    sys.exit(0)
