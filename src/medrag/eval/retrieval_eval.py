"""Retrieval ablation: keyword (Postgres FTS, IDF or ts_rank) vs dense (pgvector) vs hybrid RRF vs
+ rerank, on two question sets:

- MedQuAD (in-corpus subsets): templated questions, large sample, comparable to the literature.
- The hard set (evals/hard_questions.yaml): abbreviations, lay wording, British spellings and
  misspellings, the way people actually type.

No LLM calls; needs Postgres with the index loaded. Metrics are document-level: a hit means a
passage from a gold MedlinePlus page appears in the top k distinct documents.
"""

from __future__ import annotations

import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import yaml
from pydantic import BaseModel

from medrag.config import Settings
from medrag.eval.medquad import EvalItem, url_key
from medrag.retrieval.hybrid import HybridRetriever

# The production pipeline is "hybrid_rrf+rerank" with the configured keyword scoring.
PRODUCTION_CONFIG = "hybrid_rrf+rerank"
CONFIGS = [
    ("keyword_idf", {"mode": "keyword", "rerank": False, "keyword_scoring": "idf"}),
    ("keyword_tsrank", {"mode": "keyword", "rerank": False, "keyword_scoring": "ts_rank"}),
    ("dense", {"mode": "dense", "rerank": False}),
    ("hybrid_rrf", {"mode": "hybrid", "rerank": False}),
    ("hybrid_rrf+rerank", {"mode": "hybrid", "rerank": True}),
]
KS = (1, 3, 5, 10)


class Query(BaseModel):
    """One retrieval question with every acceptable gold page (as url_key values)."""

    question: str
    gold_keys: list[str]
    group: str  # MedQuAD qtype, or the hard-set tag


def from_medquad(items: list[EvalItem]) -> list[Query]:
    return [Query(question=i.question, gold_keys=[i.gold_key], group=i.qtype) for i in items]


def load_hard_set(path: str | Path) -> list[Query]:
    with open(path) as f:
        rows = yaml.safe_load(f)["questions"]
    return [
        Query(question=r["q"], gold_keys=[url_key(u) for u in r["gold"]], group=r["tag"])
        for r in rows
    ]


def _doc_rank(keys: list[str], gold: set[str]) -> int | None:
    """1-based rank of the first gold document among distinct documents, or None."""
    seen: list[str] = []
    for k in keys:
        if k not in seen:
            seen.append(k)
            if k in gold:
                return len(seen)
    return None


def _pct(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def _metrics(ranks: list[int | None]) -> dict[str, float]:
    n = max(1, len(ranks))
    return {
        **{f"hit@{k}": round(sum(1 for r in ranks if r and r <= k) / n, 4) for k in KS},
        "mrr@10": round(sum(1 / r for r in ranks if r and r <= 10) / n, 4),
    }


def _progress(msg: str) -> None:
    """Progress on stderr, so a slow or cut-off CI run shows where the time went."""
    print(f"[retrieval eval] {msg}", file=sys.stderr, flush=True)


def _evaluate_set(
    retriever: HybridRetriever, queries: list[Query], label: str
) -> tuple[dict, dict, list]:
    """Run every config over one question set. Returns (metrics, hit@5 by group, top scores)."""
    configs: dict[str, dict] = {}
    by_group: dict[str, dict[str, float]] = {}
    top_scores: list[float] = []
    for name, cfg in CONFIGS:
        ranks: list[int | None] = []
        groups: dict[str, list[int]] = defaultdict(list)
        t0 = time.perf_counter()
        for q in queries:
            res = retriever.retrieve([q.question], top_k=30, diversify_docs=False, **cfg)
            r = _doc_rank([url_key(p.chunk.url) for p in res.passages], set(q.gold_keys))
            ranks.append(r)
            groups[q.group].append(1 if r and r <= 5 else 0)
            if name == PRODUCTION_CONFIG and res.top_score is not None:
                top_scores.append(res.top_score)
        elapsed = time.perf_counter() - t0
        configs[name] = {
            **_metrics(ranks),
            "ms_per_query": round(elapsed / max(1, len(queries)) * 1000, 1),
        }
        _progress(f"{label} / {name}: {len(queries)} questions in {elapsed:.0f} s")
        by_group[name] = {g: round(sum(v) / len(v), 3) for g, v in sorted(groups.items())}
    return configs, by_group, top_scores


def run_retrieval_eval(
    settings: Settings,
    items: list[EvalItem],
    negatives_path: str | None = None,
    hard_path: str | None = None,
) -> dict:
    retriever = HybridRetriever(settings)

    medquad_cfgs, medquad_groups, positive_top_scores = _evaluate_set(
        retriever, from_medquad(items), "medquad"
    )
    hard: dict | None = None
    if hard_path:
        hard_queries = load_hard_set(hard_path)
        hard_cfgs, hard_groups, hard_scores = _evaluate_set(retriever, hard_queries, "hard")
        positive_top_scores += hard_scores
        hard = {
            "n_questions": len(hard_queries),
            "configs": hard_cfgs,
            "hit@5_by_tag": hard_groups,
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
        _progress(f"unanswerable: {len(negatives)} questions scored")

    threshold = settings.min_rerank_score
    calibration = {
        "answerable_top_score": {
            "p05": round(_pct(positive_top_scores, 0.05), 4),
            "p10": round(_pct(positive_top_scores, 0.10), 4),
            "median": round(statistics.median(positive_top_scores), 4)
            if positive_top_scores
            else None,
            "n": len(positive_top_scores),
        },
        "unanswerable_top_score": {
            "median": round(statistics.median(negative_scores), 4) if negative_scores else None,
            "p90": round(_pct(negative_scores, 0.90), 4),
            "max": round(max(negative_scores), 4) if negative_scores else None,
            "n": len(negative_scores),
        },
        "current_threshold": threshold,
        "answerable_blocked_at_threshold": round(
            sum(1 for s in positive_top_scores if s < threshold) / max(1, len(positive_top_scores)),
            4,
        ),
        "unanswerable_passed_at_threshold": round(
            sum(1 for s in negative_scores if s >= threshold) / max(1, len(negative_scores)), 4
        ),
    }

    return {
        "medquad": {
            "n_questions": len(items),
            "by_collection": {
                c: sum(1 for i in items if i.collection == c)
                for c in sorted({i.collection for i in items})
            },
            "configs": medquad_cfgs,
            "hit@5_by_qtype": medquad_groups,
        },
        "hard": hard,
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


# --------------------------------------------------------------------------------------------
# Quality gate (CI): fail the build when retrieval quality drops below agreed floors.
# --------------------------------------------------------------------------------------------


def check_gate(report: dict, gate_path: str | Path) -> list[str]:
    """Return the list of violated thresholds (empty when the gate passes).

    The gate file maps a question set ("medquad" / "hard") to minimum metric values for the
    production config, e.g. `medquad: {hit@5: 0.95, mrr@10: 0.85}`.
    """
    with open(gate_path) as f:
        gate = yaml.safe_load(f)
    failures: list[str] = []
    for set_name, floors in gate.items():
        section = report.get(set_name)
        if not section:
            failures.append(f"{set_name}: not evaluated")
            continue
        got = section["configs"][PRODUCTION_CONFIG]
        for metric, floor in floors.items():
            if got[metric] < floor:
                failures.append(f"{set_name} {metric} = {got[metric]:.3f} < {floor}")
    return failures


# --------------------------------------------------------------------------------------------
# Markdown report
# --------------------------------------------------------------------------------------------


def _config_table(configs: dict) -> list[str]:
    lines = [
        "| Config | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 | ms/query |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, m in configs.items():
        lines.append(
            f"| {name} | {m['hit@1']:.3f} | {m['hit@3']:.3f} | {m['hit@5']:.3f} | "
            f"{m['hit@10']:.3f} | {m['mrr@10']:.3f} | {m['ms_per_query']} |"
        )
    return lines


def _group_table(groups: dict, label: str) -> list[str]:
    cfgs = list(groups)
    names = sorted({g for c in cfgs for g in groups[c]})
    lines = [f"| {label} | " + " | ".join(cfgs) + " |", "|---|" + "---|" * len(cfgs)]
    for g in names:
        lines.append(
            f"| {g} | " + " | ".join(f"{groups[c].get(g, float('nan')):.3f}" for c in cfgs) + " |"
        )
    return lines


def to_markdown(report: dict, gate_failures: list[str] | None = None) -> str:
    mq = report["medquad"]
    lines = [
        "# Retrieval evaluation",
        "",
        f"## MedQuAD (in-corpus subsets): {mq['n_questions']} questions {mq['by_collection']}",
        "",
        *_config_table(mq["configs"]),
        "",
        "Hit@5 by question type:",
        "",
        *_group_table(mq["hit@5_by_qtype"], "qtype"),
    ]
    if report.get("hard"):
        hard = report["hard"]
        lines += [
            "",
            f"## Hard set (lay wording, abbreviations, spellings): {hard['n_questions']} questions",
            "",
            *_config_table(hard["configs"]),
            "",
            "Hit@5 by tag:",
            "",
            *_group_table(hard["hit@5_by_tag"], "tag"),
        ]
    cal = report["evidence_gate_calibration"]
    lines += [
        "",
        "## Evidence-gate calibration (reranker top score)",
        "",
        f"- Answerable questions (n={cal['answerable_top_score']['n']}): "
        f"p05={cal['answerable_top_score']['p05']}, p10={cal['answerable_top_score']['p10']}, "
        f"median={cal['answerable_top_score']['median']}",
        f"- Unanswerable questions (n={cal['unanswerable_top_score']['n']}): "
        f"median={cal['unanswerable_top_score']['median']}, "
        f"p90={cal['unanswerable_top_score']['p90']}, max={cal['unanswerable_top_score']['max']}",
        f"- Threshold {cal['current_threshold']}: blocks "
        f"{cal['answerable_blocked_at_threshold']:.1%} of answerable, lets through "
        f"{cal['unanswerable_passed_at_threshold']:.1%} of unanswerable",
    ]
    if gate_failures is not None:
        lines += ["", "## Quality gate", ""]
        lines += [f"- FAILED: {f}" for f in gate_failures] if gate_failures else ["- Passed"]
    return "\n".join(lines) + "\n"
