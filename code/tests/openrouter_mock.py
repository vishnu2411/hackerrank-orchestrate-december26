"""A scripted, in-process OpenRouter for tests (httpx.MockTransport)."""
from __future__ import annotations

import json

import httpx


class FakeClock:
    def __init__(self):
        self.t = 1000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s


class MockOpenRouter:
    """``script`` is a list of chat responses, consumed in order:
    a dict (JSON body to put in the message content), a str (raw content),
    or (status, body, headers) for an error."""

    def __init__(self, *, used=0, limit=50, is_free_tier=True, free_field=True, models=None):
        self.used, self.limit, self.is_free_tier, self.free_field = used, limit, is_free_tier, free_field
        self.models = models or {}
        self.script: list = []
        self.chat_calls: list[dict] = []
        self.key_calls = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/key"):
            self.key_calls += 1
            data = {"label": "test", "is_free_tier": self.is_free_tier, "usage": 0}
            if self.free_field:
                data["free_model_daily_requests"] = {"used": self.used, "limit": self.limit,
                                                     "remaining": max(0, self.limit - self.used)}
            return httpx.Response(200, json={"data": data})
        if path.endswith("/models"):
            return httpx.Response(200, json={"object": "list", "data": [
                {"id": k, "object": "model", "created": 0, "owned_by": "x", **v} for k, v in self.models.items()]})
        if path.endswith("/chat/completions"):
            body = json.loads(request.content)
            self.chat_calls.append(body)
            self.used += 1
            item = self.script.pop(0)
            if isinstance(item, tuple):
                status, err, headers = item
                return httpx.Response(status, json={"error": {"message": err, "code": status}}, headers=headers)
            finish = "stop"
            if isinstance(item, dict) and "__finish__" in item:
                item = dict(item)
                finish = item.pop("__finish__")
                item = item.pop("__content__", item)
            if isinstance(item, dict) and "__sleep__" in item:
                import time
                time.sleep(item["__sleep__"])
                item = {}
            content = item if isinstance(item, str) else json.dumps(item)
            return httpx.Response(200, json={
                "id": "gen-1", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": finish,
                             "message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}})
        return httpx.Response(404)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler))
