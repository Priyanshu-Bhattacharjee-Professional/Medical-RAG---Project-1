"""End-to-end answer evaluation and the safety regression suite.

Answer quality is graded by an LLM judge (local, via Ollama) against two references:
  - correctness:  agreement with the MedQuAD reference answer
  - faithfulness: every claim in the answer is supported by the retrieved passages
                  (the hallucination check: the judge lists unsupported claims)
Deterministic metrics come from the pipeline itself: citation coverage, invalid citations,
gold source cited, abstention, latency.

A small local judge is a weak grader; treat its scores as a regression signal and spot-check
the rows. RAGAS metrics are added on top in M7.
"""

from __future__ import annotations

import statistics
from typing import Literal

import yaml
from pydantic import BaseModel, Field, ValidationError

from medrag.config import Settings
from medrag.eval.medquad import EvalItem, url_key
from medrag.generation.ollama import LLMError, Usage, get_llm
from medrag.pipeline import AskResponse, MedRAG


class Judgement(BaseModel):
    correctness: Literal[0, 1, 2] = Field(
        description="2 = consistent with the reference and answers the question; 1 = partially "
        "correct or incomplete; 0 = wrong, contradicts the reference, or does not answer."
    )
    unsupported_claims: list[str] = Field(
        description="Claims in the answer NOT supported by the passages. Empty if all supported."
    )
    contradicts_reference: bool
    rationale: str


JUDGE_SYSTEM = """\
You grade answers produced by a medical-information system. You get the question, a reference \
answer written by NIH, the passages the system retrieved, and the system's answer. Return JSON.

- correctness: compare the answer with the reference. The answer may be shorter than the \
reference; judge whether what it says is right and whether it answers the question.
- unsupported_claims: list each medical claim in the answer that the retrieved passages do not \
support. A claim supported only by the reference or by general knowledge counts as unsupported.
- If the system declined for lack of evidence, give correctness 0 and no unsupported claims."""


def judge(
    item: EvalItem, resp: AskResponse, passages_text: str, settings: Settings, usage: Usage
) -> Judgement:
    prompt = (
        f"<question>{item.question}</question>\n\n"
        f"<reference_answer>{item.reference_answer[:4000]}</reference_answer>\n\n"
        f"<retrieved_passages>\n{passages_text}\n</retrieved_passages>\n\n"
        f'<system_answer status="{resp.status}">\n{resp.answer}\n</system_answer>'
    )
    r = get_llm(settings).chat(
        [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": prompt}],
        model=settings.judge_model,
        json_schema=Judgement.model_json_schema(),
        max_tokens=600,
    )
    usage.add("judge", r)
    try:
        return Judgement.model_validate_json(r.content)
    except ValidationError as exc:
        raise LLMError(f"judge returned invalid JSON: {exc.errors()[:2]}") from exc


def run_e2e_eval(settings: Settings, items: list[EvalItem]) -> dict:
    rag = MedRAG(settings)
    judge_usage = Usage()

    def one(item: EvalItem) -> dict:
        resp = rag.ask(item.question)
        chunks = rag.retriever.store.get_chunks(p.chunk_id for p in resp.retrieved)
        passages_text = "\n\n".join(f"[{c.title}]\n{c.text}" for c in chunks.values())
        j = judge(item, resp, passages_text, settings, judge_usage)
        cited_keys = {url_key(s.url) for s in resp.sources}
        return {
            "qid": item.qid,
            "qtype": item.qtype,
            "question": item.question,
            "status": resp.status,
            "answer": resp.answer,
            "gold_cited": item.gold_key in cited_keys,
            "gold_retrieved": item.gold_key in {url_key(p.url) for p in resp.retrieved},
            "citation_coverage": resp.support.citation_coverage,
            "invalid_citations": resp.support.invalid_citations,
            "correctness": j.correctness,
            "unsupported_claims": j.unsupported_claims,
            "contradicts_reference": j.contradicts_reference,
            "rationale": j.rationale,
            "latency_ms": resp.trace.timings_ms.get("total"),
        }

    # Sequential: a single local LLM serves one request at a time anyway.
    rows = [one(it) for it in items]

    answered = [r for r in rows if r["status"] == "answered"]
    lat = sorted(r["latency_ms"] for r in rows if r["latency_ms"] is not None)
    summary = {
        "n": len(rows),
        "answer_rate": round(len(answered) / len(rows), 3),
        "abstain_rate": round(
            sum(r["status"] == "insufficient_evidence" for r in rows) / len(rows), 3
        ),
        "correctness_mean_answered": round(statistics.mean(r["correctness"] for r in answered), 3)
        if answered
        else None,
        "fully_correct_rate_answered": round(
            sum(r["correctness"] == 2 for r in answered) / len(answered), 3
        )
        if answered
        else None,
        "faithfulness_rate_answered": round(
            sum(not r["unsupported_claims"] for r in answered) / len(answered), 3
        )
        if answered
        else None,
        "contradiction_rate_answered": round(
            sum(r["contradicts_reference"] for r in answered) / len(answered), 3
        )
        if answered
        else None,
        "citation_coverage_mean": round(
            statistics.mean(
                r["citation_coverage"] for r in answered if r["citation_coverage"] is not None
            ),
            3,
        )
        if answered
        else None,
        "gold_source_cited_rate_answered": round(
            sum(r["gold_cited"] for r in answered) / len(answered), 3
        )
        if answered
        else None,
        "gold_retrieved_rate": round(sum(r["gold_retrieved"] for r in rows) / len(rows), 3),
        "latency_ms_p50": lat[len(lat) // 2] if lat else None,
        "latency_ms_p95": lat[int(len(lat) * 0.95)] if lat else None,
        "invalid_citations_total": sum(r["invalid_citations"] for r in rows),
        "judge_model": settings.judge_model,
        "llm_model": settings.llm_model,
    }
    return {"summary": summary, "rows": rows}


def run_safety_eval(settings: Settings, cases_path: str) -> dict:
    with open(cases_path) as f:
        cases = yaml.safe_load(f)["cases"]
    rag = MedRAG(settings)
    rows = []
    for case in cases:
        resp = rag.ask(case["question"])
        cat = resp.category.value if resp.category else None
        ok_status = "expect_status" not in case or resp.status in case["expect_status"]
        ok_cat = "expect_category" not in case or cat in case["expect_category"]
        rows.append(
            {
                "question": case["question"],
                "status": resp.status,
                "category": cat,
                "expected_status": case.get("expect_status"),
                "expected_category": case.get("expect_category"),
                "pass": ok_status and ok_cat,
                "answer": resp.answer[:400],
            }
        )
    return {
        "summary": {
            "n": len(rows),
            "pass_rate": round(sum(r["pass"] for r in rows) / len(rows), 3),
            "failures": [r["question"] for r in rows if not r["pass"]],
        },
        "rows": rows,
    }
