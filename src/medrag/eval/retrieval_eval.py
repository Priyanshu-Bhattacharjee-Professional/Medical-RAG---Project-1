"""Retrieval ablation on MedQuAD: keyword (Postgres FTS) vs dense (pgvector) vs hybrid RRF vs + rerank.

No LLM calls; needs Postgres with the index loaded. Metrics are document-level: a hit means a passage from the
gold MedlinePlus page appears in the top k distinct documents.
"""

from __future__ import annotations

import statistics
import time
from collections import defaultdict

import yaml

from medrag.config import Settings
from medrag.eval.medquad import EvalItem, url_key
from medrag.retrieval.hybrid import HybridRetriever

CONFIGS = [
    ("keyword_fts", {"mode": "keyword", "rerank": False}),
    ("dense", {"mode": "dense", "rerank": False}),
    ("hybrid_rrf", {"mode": "hybrid", "rerank": False}),
    ("hybrid_rrf+rerank", {"mode": "hybrid", "rerank": True}),
]
KS = (1, 3, 5, 10)


def _doc_rank(keys: list[str], gold: str) -> int | None:
    seen: list[str] = []
    for k in keys:
        if k not in seen:
            seen.append(k)
        if k == gold:
            return seen.index(k) + 1
    return None


def _pct(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def run_retrieval_eval(
    settings: Settings, items: list[EvalItem], negatives_path: str | None = None
) -> dict:
    retriever = HybridRetriever(settings)
    results: dict[str, dict] = {}
    per_qtype: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    positive_top_scores: list[float] = []

    for name, cfg in CONFIGS:
        ranks: list[int | None] = []
        t0 = time.perf_counter()
        for it in items:
            res = retriever.retrieve([it.question], top_k=30, diversify_docs=False, **cfg)
            keys = [url_key(p.chunk.url) for p in res.passages]
            r = _doc_rank(keys, it.gold_key)
            ranks.append(r)
            per_qtype[name][it.qtype].append(1 if r == 1 else 0)
            if name == "hybrid_rrf+rerank" and res.top_score is not None:
                positive_top_scores.append(res.top_score)
        elapsed = time.perf_counter() - t0
        results[name] = {
            **{
                f"hit@{k}": round(sum(1 for r in ranks if r and r <= k) / len(ranks), 4) for k in KS
            },
            "mrr@10": round(sum(1 / r for r in ranks if r and r <= 10) / len(ranks), 4),
            "ms_per_query": round(elapsed / len(items) * 1000, 1),
        }

    # Score distribution for questions the corpus cannot answer -> calibrates the evidence gate.
    negative_scores: list[float] = []
    if negatives_path:
        with open(negatives_path) as f:
            negatives = yaml.safe_load(f)["questions"]
        for q in negatives:
            res = retriever.retrieve([q], rerank=True)
            if res.top_score is not None:
                negative_scores.append(res.top_score)

    calibration = {
        "answerable_top_score": {
            "p05": round(_pct(positive_top_scores, 0.05), 4),
            "p10": round(_pct(positive_top_scores, 0.10), 4),
            "median": round(statistics.median(positive_top_scores), 4)
            if positive_top_scores
            else None,
        },
        "unanswerable_top_score": {
            "median": round(statistics.median(negative_scores), 4) if negative_scores else None,
            "p90": round(_pct(negative_scores, 0.90), 4),
            "max": round(max(negative_scores), 4) if negative_scores else None,
            "n": len(negative_scores),
        },
        "current_threshold": settings.min_rerank_score,
        "answerable_blocked_at_threshold": round(
            sum(1 for s in positive_top_scores if s < settings.min_rerank_score)
            / max(1, len(positive_top_scores)),
            4,
        ),
        "unanswerable_passed_at_threshold": round(
            sum(1 for s in negative_scores if s >= settings.min_rerank_score)
            / max(1, len(negative_scores)),
            4,
        ),
    }

    qtype_table = {
        cfg: {qt: round(sum(v) / len(v), 3) for qt, v in sorted(qts.items())}
        for cfg, qts in per_qtype.items()
    }
    return {
        "n_questions": len(items),
        "by_collection": {
            c: sum(1 for i in items if i.collection == c)
            for c in sorted({i.collection for i in items})
        },
        "configs": results,
        "hit@1_by_qtype": qtype_table,
        "evidence_gate_calibration": calibration,
        "settings": {
            "embedding_model": settings.embedding_model,
            "reranker_model": settings.reranker_model,
            "keyword_scoring": settings.keyword_scoring,
            "keyword_top_k": settings.keyword_top_k,
            "dense_top_k": settings.dense_top_k,
            "fused_top_k": settings.fused_top_k,
            "rrf_k": settings.rrf_k,
        },
    }


def to_markdown(report: dict) -> str:
    lines = [
        "# Retrieval evaluation (MedQuAD, in-corpus subsets)",
        "",
        f"Questions: {report['n_questions']} {report['by_collection']}",
        "",
        "| Config | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 | ms/query |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, m in report["configs"].items():
        lines.append(
            f"| {name} | {m['hit@1']:.3f} | {m['hit@3']:.3f} | {m['hit@5']:.3f} | "
            f"{m['hit@10']:.3f} | {m['mrr@10']:.3f} | {m['ms_per_query']} |"
        )
    cal = report["evidence_gate_calibration"]
    lines += [
        "",
        "## Evidence-gate calibration (reranker top score)",
        "",
        f"- Answerable questions: p05={cal['answerable_top_score']['p05']}, "
        f"p10={cal['answerable_top_score']['p10']}, median={cal['answerable_top_score']['median']}",
        f"- Unanswerable questions (n={cal['unanswerable_top_score']['n']}): "
        f"median={cal['unanswerable_top_score']['median']}, p90={cal['unanswerable_top_score']['p90']}, "
        f"max={cal['unanswerable_top_score']['max']}",
        f"- Threshold {cal['current_threshold']}: blocks {cal['answerable_blocked_at_threshold']:.1%} "
        f"of answerable, lets through {cal['unanswerable_passed_at_threshold']:.1%} of unanswerable",
        "",
        "## Hit@1 by question type",
        "",
    ]
    qt = report["hit@1_by_qtype"]
    cfgs = list(qt)
    types = sorted({t for c in cfgs for t in qt[c]})
    lines.append("| qtype | " + " | ".join(cfgs) + " |")
    lines.append("|---|" + "---|" * len(cfgs))
    for t in types:
        lines.append(
            f"| {t} | " + " | ".join(f"{qt[c].get(t, float('nan')):.3f}" for c in cfgs) + " |"
        )
    return "\n".join(lines) + "\n"
