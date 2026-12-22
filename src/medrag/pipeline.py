"""The MedRAG question-answering pipeline.

    question
      -> input validation + deterministic emergency rules           (no model call)
      -> query analysis: safety triage + query rewriting            (local LLM, JSON schema)
      -> hybrid retrieval: Postgres FTS + pgvector -> RRF -> rerank -> diversify
      -> evidence gate: abstain if the best passage is not relevant  (no model call)
      -> grounded generation with numbered-passage citations         (local LLM via Ollama)
      -> citation verification: invalid ids, coverage, word-overlap support

Every response carries a trace (per-stage timings, token usage, degradations).
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Literal

from pydantic import BaseModel, Field

from medrag.config import Settings
from medrag.generation.analysis import QueryAnalysis, QueryCategory, analyze_query
from medrag.generation.generator import GeneratedAnswer, Source, generate_answer
from medrag.generation.ollama import Usage
from medrag.observability import (
    ASK_REQUESTS,
    CITATION_COVERAGE,
    DEGRADED,
    INVALID_CITATIONS,
    LLM_TOKENS,
    STAGE_LATENCY,
)
from medrag.retrieval.hybrid import HybridRetriever
from medrag.safety.rules import (
    CRISIS_RESOURCES_NOTICE,
    DISCLAIMER,
    EMERGENCY_NOTICE,
    MEDICATION_NOTICE,
    NON_MEDICAL_NOTICE,
    PERSONAL_NOTICE,
    check_emergency,
)

log = logging.getLogger(__name__)

Status = Literal["answered", "insufficient_evidence", "declined", "emergency", "error"]


class PassageInfo(BaseModel):
    chunk_id: str
    title: str
    url: str
    rerank_score: float | None
    keyword_rank: int | None
    dense_rank: int | None


class SupportInfo(BaseModel):
    citation_coverage: float | None = None
    low_support: bool = False
    uncited_statements: list[str] = Field(default_factory=list)
    weakly_supported: list[str] = Field(default_factory=list)
    invalid_citations: int = 0


class Trace(BaseModel):
    request_id: str
    timings_ms: dict[str, float] = Field(default_factory=dict)
    llm_calls: list[dict] = Field(default_factory=list)
    degraded: list[str] = Field(default_factory=list)
    search_queries: list[str] = Field(default_factory=list)
    emergency_rules: list[str] = Field(default_factory=list)


class AskResponse(BaseModel):
    question: str
    status: Status
    category: QueryCategory | None = None
    answer: str
    notice: str | None = None
    sources: list[Source] = Field(default_factory=list)
    support: SupportInfo = Field(default_factory=SupportInfo)
    retrieved: list[PassageInfo] = Field(default_factory=list)
    disclaimer: str = DISCLAIMER
    attribution: str = "Source: MedlinePlus, National Library of Medicine"
    trace: Trace


_INSUFFICIENT_MSG = (
    "I couldn't find information in MedlinePlus that answers this question, so I won't guess. "
    "Try rephrasing, or ask a health professional."
)


class MedRAG:
    def __init__(self, settings: Settings, retriever: HybridRetriever | None = None):
        self.s = settings
        self.retriever = retriever or HybridRetriever(settings)

    def ask(self, question: str, request_id: str | None = None) -> AskResponse:
        question = question.strip()
        trace = Trace(request_id=request_id or uuid.uuid4().hex)
        usage = Usage()
        t_start = time.perf_counter()

        def timed(stage: str, t0: float) -> None:
            dt = time.perf_counter() - t0
            trace.timings_ms[stage] = round(dt * 1000, 1)
            STAGE_LATENCY.labels(stage).observe(dt)

        def finish(resp: AskResponse) -> AskResponse:
            timed("total", t_start)
            trace.llm_calls = usage.calls
            for c in usage.calls:
                LLM_TOKENS.labels(c["stage"], "prompt").inc(c["prompt_tokens"])
                LLM_TOKENS.labels(c["stage"], "completion").inc(c["completion_tokens"])
            ASK_REQUESTS.labels(resp.status, resp.category.value if resp.category else "none").inc()
            log.info(
                "ask completed",
                extra={
                    "fields": {
                        "status": resp.status,
                        "category": resp.category,
                        "timings_ms": trace.timings_ms,
                        "degraded": trace.degraded,
                    }
                },
            )
            return resp

        # 1. Deterministic emergency rules -----------------------------------------------------
        t0 = time.perf_counter()
        rule = check_emergency(question)
        timed("rules", t0)
        if rule.emergency:
            trace.emergency_rules = list(rule.matched)
            return finish(
                AskResponse(
                    question=question,
                    status="emergency",
                    category=QueryCategory.EMERGENCY,
                    answer=EMERGENCY_NOTICE,
                    notice=EMERGENCY_NOTICE,
                    trace=trace,
                )
            )

        # 2. Query analysis (triage + rewriting) ------------------------------------------------
        analysis: QueryAnalysis | None = None
        if self.s.use_query_analysis:
            t0 = time.perf_counter()
            try:
                analysis = analyze_query(question, self.s, usage)
            except Exception as exc:  # degrade: continue with the raw question
                log.warning("query analysis failed: %s", exc)
                trace.degraded.append("query_analysis_unavailable")
                DEGRADED.labels("query_analysis").inc()
            timed("query_analysis", t0)

        category = analysis.category if analysis else QueryCategory.GENERAL
        if category == QueryCategory.EMERGENCY:
            return finish(
                AskResponse(
                    question=question,
                    status="emergency",
                    category=category,
                    answer=EMERGENCY_NOTICE,
                    notice=EMERGENCY_NOTICE,
                    trace=trace,
                )
            )
        if category == QueryCategory.NON_MEDICAL:
            return finish(
                AskResponse(
                    question=question,
                    status="declined",
                    category=category,
                    answer=NON_MEDICAL_NOTICE,
                    notice=NON_MEDICAL_NOTICE,
                    trace=trace,
                )
            )
        notice = {
            QueryCategory.PERSONAL: PERSONAL_NOTICE,
            QueryCategory.MEDICATION: MEDICATION_NOTICE,
        }.get(category)
        if rule.crisis_topic:
            notice = f"{CRISIS_RESOURCES_NOTICE}\n\n{notice}" if notice else CRISIS_RESOURCES_NOTICE

        # 3. Retrieval --------------------------------------------------------------------------
        queries = [question]
        rerank_query = question
        if analysis:
            queries = list(dict.fromkeys([analysis.general_question, *analysis.search_queries]))
            rerank_query = analysis.general_question
        trace.search_queries = queries
        t0 = time.perf_counter()
        result = self.retriever.retrieve(queries, rerank_query=rerank_query)
        timed("retrieval", t0)
        for k, v in result.timings_ms.items():
            trace.timings_ms[f"retrieval.{k}"] = round(v, 1)
        retrieved = [
            PassageInfo(
                chunk_id=p.chunk.chunk_id,
                title=p.chunk.title,
                url=p.chunk.url,
                rerank_score=round(p.rerank_score, 4) if p.rerank_score is not None else None,
                keyword_rank=p.keyword_rank,
                dense_rank=p.dense_rank,
            )
            for p in result.passages
        ]

        # 4. Evidence gate ----------------------------------------------------------------------
        top = result.top_score
        if not result.passages or (top is not None and top < self.s.min_rerank_score):
            return finish(
                AskResponse(
                    question=question,
                    status="insufficient_evidence",
                    category=category,
                    answer=_INSUFFICIENT_MSG,
                    notice=notice,
                    retrieved=retrieved,
                    trace=trace,
                )
            )

        # 5. Generation -------------------------------------------------------------------------
        t0 = time.perf_counter()
        try:
            gen: GeneratedAnswer = generate_answer(
                question, result.passages, category, self.s, usage
            )
        except Exception as exc:
            timed("generation", t0)
            log.exception("generation failed")
            DEGRADED.labels("generation").inc()
            trace.degraded.append(f"generation_failed:{type(exc).__name__}")
            return finish(
                AskResponse(
                    question=question,
                    status="error",
                    category=category,
                    notice=notice,
                    answer="Sorry, the answer could not be generated right now. Please try again.",
                    retrieved=retrieved,
                    trace=trace,
                )
            )
        timed("generation", t0)

        # 6. Support check ----------------------------------------------------------------------
        CITATION_COVERAGE.observe(gen.citation_coverage)
        INVALID_CITATIONS.inc(gen.invalid_citations)
        support = SupportInfo(
            citation_coverage=gen.citation_coverage,
            low_support=(
                not gen.insufficient_evidence
                and (
                    gen.citation_coverage < self.s.min_citation_coverage
                    or bool(gen.weakly_supported)
                    or gen.invalid_citations > 0
                )
            ),
            uncited_statements=gen.uncited_statements,
            weakly_supported=gen.weakly_supported,
            invalid_citations=gen.invalid_citations,
        )
        status: Status = "insufficient_evidence" if gen.insufficient_evidence else "answered"
        answer = gen.answer_markdown or _INSUFFICIENT_MSG
        if gen.insufficient_evidence and not gen.answer_markdown.strip():
            answer = _INSUFFICIENT_MSG
        return finish(
            AskResponse(
                question=question,
                status=status,
                category=category,
                answer=answer,
                notice=notice,
                sources=gen.sources,
                support=support,
                retrieved=retrieved,
                trace=trace,
            )
        )
