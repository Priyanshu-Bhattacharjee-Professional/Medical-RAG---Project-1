"""Structured JSON logging and Prometheus metrics."""

from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar

from prometheus_client import Counter, Histogram

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        rid = request_id_var.get()
        if rid:
            payload["request_id"] = rid
        extra = getattr(record, "fields", None)
        if isinstance(extra, dict):
            payload.update(extra)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO", json_logs: bool = True) -> None:
    handler = logging.StreamHandler(sys.stdout)
    if json_logs:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)
    for noisy in ("httpx", "httpcore", "urllib3", "sentence_transformers", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


ASK_REQUESTS = Counter("medrag_ask_requests_total", "Questions processed", ["status", "category"])
STAGE_LATENCY = Histogram(
    "medrag_stage_latency_seconds",
    "Latency per pipeline stage",
    ["stage"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256),
)
LLM_TOKENS = Counter("medrag_llm_tokens_total", "LLM tokens", ["stage", "direction"])
INVALID_CITATIONS = Counter(
    "medrag_invalid_citations_total", "Citations to passage numbers that were never provided"
)
DEGRADED = Counter("medrag_degraded_total", "Requests served in a degraded mode", ["reason"])
CITATION_COVERAGE = Histogram(
    "medrag_citation_coverage",
    "Share of answer text that carries a citation",
    buckets=(0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 1.0),
)
