"""HTTP API.

POST /v1/ask      {"question": "..."} -> AskResponse
GET  /healthz     liveness
GET  /readyz      readiness (database reachable + indexed, LLM model available)
GET  /metrics     Prometheus
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from medrag.config import get_settings
from medrag.generation.ollama import get_llm
from medrag.observability import configure_logging, request_id_var
from medrag.pipeline import AskResponse, MedRAG
from medrag.safety.rules import MAX_QUESTION_CHARS, validate_question

log = logging.getLogger("medrag.api")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level, settings.json_logs)
    t = time.perf_counter()
    app.state.settings = settings
    app.state.rag = MedRAG(settings)
    app.state.llm = get_llm(settings)
    # Warm up local models so the first user request is not slow. A failure here (e.g. an empty
    # database before the first ingest) must not crash-loop the container: /readyz reports it.
    try:
        app.state.rag.retriever.retrieve(["warm up"], rerank=True)
    except Exception as exc:
        log.warning(
            "warm-up failed; service starts unready", extra={"fields": {"error": repr(exc)}}
        )
    log.info("pipeline ready", extra={"fields": {"startup_s": round(time.perf_counter() - t, 1)}})
    yield


app = FastAPI(title="MedRAG", version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex
    token = request_id_var.set(rid)
    t = time.perf_counter()
    try:
        response = await call_next(request)
    finally:
        request_id_var.reset(token)
    response.headers["x-request-id"] = rid
    log.info(
        "http request",
        extra={
            "fields": {
                "request_id": rid,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "ms": round((time.perf_counter() - t) * 1000, 1),
            }
        },
    )
    return response


@app.post("/v1/ask", response_model=AskResponse)
def ask(body: AskRequest, request: Request) -> AskResponse:
    if err := validate_question(body.question):
        raise HTTPException(status_code=422, detail=err)
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex
    token = request_id_var.set(rid)  # sync endpoints run in a worker thread
    try:
        return request.app.state.rag.ask(body.question, request_id=rid)
    finally:
        request_id_var.reset(token)


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.get("/readyz")
def readyz(request: Request) -> dict:
    rag = getattr(request.app.state, "rag", None)
    if rag is None:
        raise HTTPException(status_code=503, detail="pipeline not loaded")
    checks: dict[str, object] = {}
    try:
        checks["index"] = rag.retriever.store.stats()
        checks["database"] = checks["index"]["chunks"] > 0
    except Exception as exc:
        checks["database"] = False
        checks["database_error"] = type(exc).__name__
    model = request.app.state.settings.llm_model
    checks["llm"] = request.app.state.llm.has_model(model)
    checks["llm_model"] = model
    if not (checks["database"] and checks["llm"]):
        raise HTTPException(status_code=503, detail=checks)
    return {"status": "ready", **checks}


@app.get("/metrics")
def metrics() -> PlainTextResponse:
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)
