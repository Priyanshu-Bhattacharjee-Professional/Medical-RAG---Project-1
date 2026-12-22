"""Minimal Ollama chat client (local, open-weight models; no paid API)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from medrag.config import Settings


class LLMError(RuntimeError):
    pass


@dataclass
class ChatResult:
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    duration_ms: float


@dataclass
class Usage:
    """Per-request record of LLM calls (local models: tokens and time, no money)."""

    calls: list[dict[str, Any]] = field(default_factory=list)

    def add(self, stage: str, r: ChatResult) -> None:
        self.calls.append(
            {
                "stage": stage,
                "model": r.model,
                "prompt_tokens": r.prompt_tokens,
                "completion_tokens": r.completion_tokens,
                "duration_ms": round(r.duration_ms, 1),
                "tokens_per_s": round(r.completion_tokens / (r.duration_ms / 1000), 1)
                if r.duration_ms
                else None,
            }
        )


class OllamaClient:
    def __init__(self, settings: Settings):
        self.s = settings
        self.http = httpx.Client(base_url=settings.ollama_url, timeout=settings.llm_timeout_s)

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        json_schema: dict | None = None,
        max_tokens: int | None = None,
    ) -> ChatResult:
        body: dict[str, Any] = {
            "model": model or self.s.llm_model,
            "messages": messages,
            "stream": False,
            "keep_alive": self.s.llm_keep_alive,
            "options": {"temperature": self.s.llm_temperature, "num_ctx": self.s.llm_num_ctx},
        }
        if max_tokens:
            body["options"]["num_predict"] = max_tokens
        if self.s.llm_think is not None:
            body["think"] = self.s.llm_think
        if json_schema:
            body["format"] = json_schema  # constrained decoding to the JSON schema

        t = time.perf_counter()
        try:
            resp = self.http.post("/api/chat", json=body)
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama unreachable at {self.s.ollama_url}: {exc}") from exc
        if resp.status_code != 200:
            raise LLMError(f"Ollama error {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        return ChatResult(
            content=(data.get("message") or {}).get("content", ""),
            model=data.get("model", body["model"]),
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
            duration_ms=(time.perf_counter() - t) * 1000,
        )

    def ping(self) -> bool:
        try:
            return self.http.get("/api/version", timeout=5).status_code == 200
        except httpx.HTTPError:
            return False

    def has_model(self, name: str) -> bool:
        try:
            tags = self.http.get("/api/tags", timeout=10).json().get("models", [])
        except httpx.HTTPError:
            return False
        return any(m.get("name") == name or m.get("model") == name for m in tags)


_CLIENTS: dict[int, OllamaClient] = {}
_CLIENTS_LOCK = threading.Lock()


def get_llm(settings: Settings) -> OllamaClient:
    """One pooled HTTP client per Settings object (Settings is not hashable, so no lru_cache)."""
    with _CLIENTS_LOCK:
        client = _CLIENTS.get(id(settings))
        if client is None:
            client = _CLIENTS[id(settings)] = OllamaClient(settings)
        return client
