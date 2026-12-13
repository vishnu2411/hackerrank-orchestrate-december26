"""OpenRouter gateway that stays on the free tier.

* Free-only: every model must be a ``:free`` variant (and, when /models
  metadata is available, priced at 0). A paid ID raises before any call.
  No server-side ``models`` fallback list is ever sent, so OpenRouter
  cannot route to a paid model on its own.
* Daily quota: before each request, GET /api/v1/key (httpx) and read
  ``data.free_model_daily_requests`` (used / limit / remaining). If that
  field is missing, fall back to 50/day (``is_free_tier``) or 1,000/day
  and a local per-UTC-day counter. Stops with QuotaExhausted when
  remaining <= OPENROUTER_DAILY_RESERVE.
* Pacing: at least OPENROUTER_MIN_INTERVAL_S (default 3.1 s) between
  requests and never more than 20 in any 60 s window.
* Retries: tenacity, exponential backoff with jitter (honours Retry-After)
  for 408/409/425/429-per-minute/5xx and network errors. 402, other 4xx and
  the daily-limit 429 are not retried.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential_jitter

CODE_DIR = Path(__file__).resolve().parents[2]
STATE_PATH = CODE_DIR / ".cache" / "openrouter_state.sqlite"
USAGE_LOG = CODE_DIR / ".cache" / "llm_calls.jsonl"
FREE_SUFFIX = ":free"
try:  # tenacity >= 9.1 renamed initial -> multiplier
    _BACKOFF = wait_exponential_jitter(multiplier=4, max=60)
except TypeError:
    _BACKOFF = wait_exponential_jitter(initial=4, max=60)
RETRYABLE = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}
META_BASE_URL = "https://api.meta.ai/v1"


def provider_name() -> str:
    """LLM_PROVIDER: "meta" (Meta Model API, the default) or "openrouter" (free tier)."""
    p = (os.getenv("LLM_PROVIDER") or "meta").strip().lower()
    if p not in ("meta", "openrouter"):
        raise ValueError(f"LLM_PROVIDER={p!r}: use 'meta' (Meta Model API) or 'openrouter'")
    return p


class PaidModelError(ValueError):
    """A non-free model ID was configured."""


class QuotaExhausted(RuntimeError):
    """No free requests left today (or the reserve was reached)."""


class TransientError(RuntimeError):
    def __init__(self, msg: str, status: int | None = None, retry_after: float | None = None):
        super().__init__(msg)
        self.status, self.retry_after = status, retry_after


class DeadlineExceeded(RuntimeError):
    """The call ran past OPENROUTER_TIMEOUT_S of wall-clock time. Not retried: the request
    already counted against the daily quota, and the caller moves on."""


class RequestRejected(RuntimeError):
    """Permanent failure for this model (bad input, unsupported content, 402...)."""
    def __init__(self, msg: str, status: int | None = None):
        super().__init__(msg)
        self.status = status


@dataclass
class QuotaStatus:
    used: int
    limit: int
    remaining: int
    is_free_tier: bool | None
    source: str  # key_endpoint | key_endpoint+local | local


def assert_free(models: list[str], meta: dict[str, dict] | None = None) -> None:
    bad = [m for m in models if not m.endswith(FREE_SUFFIX)]
    for m in models:
        price = ((meta or {}).get(m) or {}).get("pricing") or {}
        if any(float(price.get(k) or 0) > 0 for k in ("prompt", "completion", "request", "image")):
            bad.append(m)
    if bad:
        raise PaidModelError(f"non-free model IDs configured: {sorted(set(bad))}")


def _today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


class OpenRouterGateway:
    """Chat gateway. provider="openrouter": free-tier rules below. provider="meta": the Meta
    Model API (OpenAI-compatible, https://api.meta.ai/v1, MODEL_API_KEY); pay-as-you-go, so
    there is no free-tier guard or daily key quota, only an optional local LLM_DAILY_LIMIT;
    402 (out of credit) stops the run like an exhausted quota."""

    def __init__(self, models: list[str], *, api_key: str | None = None, base_url: str | None = None,
                 provider: str | None = None,
                 http: httpx.Client | None = None, models_meta: dict | None = None,
                 min_interval_s: float | None = None, per_minute: int = 20, reserve: int | None = None,
                 max_attempts: int | None = None, sleep=time.sleep, clock=time.monotonic,
                 state_path: Path = STATE_PATH, usage_log: Path | None = USAGE_LOG):
        self.provider = (provider or provider_name())
        if self.provider == "meta":
            self.api_key = api_key or os.getenv("MODEL_API_KEY")
            if not self.api_key:
                raise RuntimeError("MODEL_API_KEY is not set (see .env.example)")
            self.base_url = (base_url or os.getenv("META_BASE_URL") or META_BASE_URL).rstrip("/")
        else:
            self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
            if not self.api_key:
                raise RuntimeError("OPENROUTER_API_KEY is not set (see .env.example)")
            self.base_url = (base_url or os.getenv("OPENROUTER_BASE_URL") or "https://openrouter.ai/api/v1").rstrip("/")
            assert_free(models, models_meta)
        self.models = list(models)
        self.http = http or httpx.Client(timeout=30)
        self.timeout_s = float(os.getenv("LLM_TIMEOUT_S") or os.getenv("OPENROUTER_TIMEOUT_S") or "180")
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url, max_retries=0, http_client=self.http,
                             timeout=self.timeout_s)
        self.sends = 0  # every request actually sent (each one counts against the daily quota)
        self.context: dict = {}  # set by callers (case_id, kind); written to the usage log
        if self.provider == "meta":
            # Meta: no client-side sleep between calls (429s are retried with backoff and Retry-After);
            # LLM_MIN_INTERVAL_S / LLM_PER_MINUTE can still add pacing if a limit is ever hit.
            self.min_interval = float(min_interval_s if min_interval_s is not None else os.getenv("LLM_MIN_INTERVAL_S") or 0)
            self.per_minute = int(os.getenv("LLM_PER_MINUTE") or 10**9)
        else:
            self.min_interval = float(min_interval_s if min_interval_s is not None
                                      else os.getenv("OPENROUTER_MIN_INTERVAL_S") or "3.1")
            self.per_minute = per_minute
        self.reserve = int(reserve if reserve is not None else os.getenv("OPENROUTER_DAILY_RESERVE", "0"))
        self.max_attempts = int(max_attempts or os.getenv("OPENROUTER_MAX_ATTEMPTS", "5"))
        self._sleep, self._clock = sleep, clock
        self._lock = threading.Lock()
        self._last: float | None = None
        self._window: deque[float] = deque()
        self.usage_log = usage_log
        state_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(state_path, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS daily (day TEXT PRIMARY KEY, requests INTEGER NOT NULL)")
        self._db.commit()

    # ---------------------------------------------------------------- quota --
    def _local_used(self) -> int:
        row = self._db.execute("SELECT requests FROM daily WHERE day = ?", (_today(),)).fetchone()
        return row[0] if row else 0

    def _count_request(self) -> None:
        self._db.execute("INSERT INTO daily VALUES (?, 1) ON CONFLICT(day) DO UPDATE SET requests = requests + 1",
                         (_today(),))
        self._db.commit()

    def quota(self) -> QuotaStatus:
        if self.provider == "meta":  # no quota endpoint: optional local daily cap
            limit = int(os.getenv("LLM_DAILY_LIMIT") or 10**9)
            used = self._local_used()
            return QuotaStatus(used, limit, limit - used, None, "local")
        r = self.http.get(f"{self.base_url}/key", headers={"Authorization": f"Bearer {self.api_key}"})
        r.raise_for_status()
        data = r.json().get("data") or {}
        free = data.get("free_model_daily_requests")
        if isinstance(free, dict) and free.get("limit") is not None:
            used, limit = int(free.get("used") or 0), int(free["limit"])
            remaining = int(free["remaining"]) if free.get("remaining") is not None else limit - used
            return QuotaStatus(used, limit, remaining, data.get("is_free_tier"), "key_endpoint")
        tier = data.get("is_free_tier")
        limit = 50 if tier in (True, None) else 1000  # unknown tier: assume the smaller quota
        used = self._local_used()
        return QuotaStatus(used, limit, limit - used, tier, "key_endpoint+local")

    def check_quota(self) -> QuotaStatus:
        q = self.quota()
        if q.remaining <= self.reserve:
            raise QuotaExhausted(f"free requests left today: {q.remaining} (limit {q.limit}, reserve {self.reserve})")
        return q

    # --------------------------------------------------------------- pacing --
    def _pace(self) -> None:
        with self._lock:
            now = self._clock()
            waits = []
            if self._last is not None:
                waits.append(self._last + self.min_interval - now)
            while self._window and now - self._window[0] >= 60:
                self._window.popleft()
            if len(self._window) >= self.per_minute:
                waits.append(self._window[0] + 60 - now)
            wait = max([0.0, *waits])
            if wait > 0:
                self._sleep(wait)
            now = self._clock()
            self._last = now
            self._window.append(now)

    # ---------------------------------------------------------------- calls --
    def _send(self, model: str, messages: list, kwargs: dict):
        self._pace()
        self._count_request()
        self.sends += 1
        try:
            return self._with_deadline(lambda: self.client.chat.completions.create(model=model, messages=messages, **kwargs))
        except (APIConnectionError, APITimeoutError) as e:
            raise TransientError(f"network: {e}") from e
        except APIStatusError as e:
            status = e.status_code
            body = (e.response.text if e.response is not None else str(e))[:500]
            if status == 429 and ("per-day" in body or "per day" in body.lower() or "free-models-per-day" in body):
                raise QuotaExhausted(f"daily free limit reached: {body}") from e
            if status == 402 and self.provider == "meta":
                raise QuotaExhausted(f"out of credit: {body}") from e
            if status in RETRYABLE:
                ra = e.response.headers.get("retry-after") if e.response is not None else None
                raise TransientError(f"{status}: {body}", status, float(ra) if ra and ra.replace('.', '', 1).isdigit() else None) from e
            raise RequestRejected(f"{status}: {body}", status) from e

    def _with_deadline(self, fn):
        """Run ``fn`` with a hard wall-clock limit. httpx read timeouts reset on every byte, and
        OpenRouter streams keep-alive comments while a slow free model works, so a call can
        otherwise hang far past the timeout. The worker is a daemon thread and is abandoned."""
        box: dict = {}

        def run():
            try:
                box["result"] = fn()
            except BaseException as e:  # noqa: BLE001 - re-raised in the caller's thread
                box["error"] = e

        t = threading.Thread(target=run, daemon=True)
        t.start()
        t.join(self.timeout_s)
        if t.is_alive():
            raise DeadlineExceeded(f"no answer within {self.timeout_s:.0f} s")
        if "error" in box:
            raise box["error"]
        return box["result"]

    def _wait(self, retry_state) -> float:
        base = _BACKOFF(retry_state)
        exc = retry_state.outcome.exception() if retry_state.outcome else None
        ra = getattr(exc, "retry_after", None)
        return max(base, ra or 0)

    def chat(self, model: str, messages: list, max_sends: int | None = None, **kwargs):
        """One chat completion on a free model, with quota check, pacing and retries.
        ``max_sends`` caps the requests this call may send, retries included."""
        if model not in self.models and self.provider != "meta":
            assert_free([model])
        self.check_quota()
        started = time.time()
        status, usage, sends0 = "ok", None, self.sends
        try:
            for attempt in Retrying(retry=retry_if_exception_type(TransientError), wait=self._wait,
                                    stop=stop_after_attempt(min(self.max_attempts, max_sends or self.max_attempts)),
                                    sleep=self._sleep, reraise=True):
                with attempt:
                    resp = self._send(model, messages, kwargs)
            usage = resp.usage
            return resp
        except Exception as e:
            status = f"{type(e).__name__}: {str(e)[:200]}"
            raise
        finally:
            self._log(model, status, usage, time.time() - started, self.sends - sends0)

    def _log(self, model, status, usage, seconds, sends=1) -> None:
        if not self.usage_log:
            return
        self.usage_log.parent.mkdir(parents=True, exist_ok=True)
        details = getattr(usage, "completion_tokens_details", None)
        rec = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "run": os.getenv("LLM_RUN_TAG") or None,
               "provider": self.provider, "model": model, "status": status, **self.context,
               "http_requests": sends,
               "input_tokens": getattr(usage, "prompt_tokens", 0) or 0,
               "output_tokens": getattr(usage, "completion_tokens", 0) or 0,
               "reasoning_tokens": getattr(details, "reasoning_tokens", None) if details else None,
               "seconds": round(seconds, 2)}
        with open(self.usage_log, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
