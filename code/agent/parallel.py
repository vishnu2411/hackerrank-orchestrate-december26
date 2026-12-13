"""Worker side of `main.py --workers N`: one data store and model client per process."""
from __future__ import annotations

_S: dict = {}


def init_worker(use_llm: bool = True) -> None:
    try:
        from dotenv import load_dotenv
        from pathlib import Path
        load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    except ImportError:
        pass
    from agent.data import DataStore
    from agent.engine.gate import IdIndex
    from agent.engine.interpret_llm import LLMInterpreter
    from agent.media.lookup import MediaLookup
    ds = DataStore()
    _S.update(ds=ds, media=MediaLookup(ds), interp=LLMInterpreter(ds) if use_llm else None, index=IdIndex(ds))


def run_case(request: dict, max_corrections: int) -> dict:
    """Run one case through the gated model pipeline; return what the parent needs to book it."""
    from agent.dossier import build_dossier
    from agent.engine.accept import gated_plan
    from agent.llm.gateway import QuotaExhausted
    ds, media, interp, index = _S["ds"], _S["media"], _S["interp"], _S["index"]
    d = build_dossier(ds, request, media)
    before = len(interp.calls) if interp else 0
    try:
        plan, audit = gated_plan(ds, request, media, interpreter=interp, dossier=d, index=index,
                                 max_corrections=max_corrections, rules_fallback=interp is None)
    except QuotaExhausted as e:
        return {"quota": str(e)}
    return {"plan": plan, "audit": audit, "used_model": bool(interp) and interp.last_model is not None,
            "calls": interp.calls[before:] if interp else []}
