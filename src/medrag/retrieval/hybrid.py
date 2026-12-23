"""Hybrid retrieval: Postgres full-text + pgvector -> Reciprocal Rank Fusion -> rerank -> diversify.

Every stage can be switched off, which is how `medrag eval retrieval` measures each stage's
contribution (ablation) on the same question set.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Literal

from medrag.config import KeywordScoring, Settings
from medrag.index.models import Embedder, Reranker
from medrag.index.store import PgStore
from medrag.models import RetrievedPassage

log = logging.getLogger(__name__)

Mode = Literal["keyword", "dense", "hybrid"]


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """RRF: score(d) = sum over rankings of 1 / (k + rank(d)), rank 1-based.

    Rank-based, so it needs no score normalisation between keyword and vector scores.
    """
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


def diversify(
    passages: list[RetrievedPassage], max_per_doc: int, top_k: int
) -> list[RetrievedPassage]:
    """Keep at most `max_per_doc` chunks per document so one page cannot crowd out the rest."""
    out: list[RetrievedPassage] = []
    per_doc: dict[str, int] = defaultdict(int)
    for p in passages:
        if per_doc[p.chunk.doc_id] >= max_per_doc:
            continue
        per_doc[p.chunk.doc_id] += 1
        out.append(p)
        if len(out) == top_k:
            break
    return out


@dataclass
class RetrievalResult:
    passages: list[RetrievedPassage]
    timings_ms: dict[str, float] = field(default_factory=dict)
    candidates: int = 0

    @property
    def top_score(self) -> float | None:
        scores = [p.rerank_score for p in self.passages if p.rerank_score is not None]
        return max(scores) if scores else None


class HybridRetriever:
    def __init__(
        self, settings: Settings, store: PgStore | None = None, load_reranker: bool = True
    ):
        self.s = settings
        self.store = store or PgStore(settings)
        self.embedder = Embedder(
            settings.embedding_model, settings.embedding_query_prefix, settings.device
        )
        self.reranker = (
            Reranker(settings.reranker_model, settings.device)
            if load_reranker and settings.use_reranker
            else None
        )
        # Local torch models are not safe to drive from several threads at once; serialise
        # model inference per process and scale out with more workers/replicas.
        self._model_lock = threading.Lock()

    def retrieve(
        self,
        queries: list[str],
        *,
        rerank_query: str | None = None,
        mode: Mode = "hybrid",
        rerank: bool = True,
        top_k: int | None = None,
        diversify_docs: bool = True,
        keyword_scoring: KeywordScoring | None = None,
    ) -> RetrievalResult:
        """Retrieve passages for one user question.

        `queries` may hold several reformulations of the question (from query analysis); each
        is searched and all rankings are fused. `rerank_query` is what the cross-encoder scores
        passages against (defaults to the first query).
        """
        s = self.s
        top_k = top_k or s.final_top_k
        timings: dict[str, float] = {}
        rankings: list[list[str]] = []
        kw_ranks: dict[str, int] = {}
        dense_ranks: dict[str, int] = {}

        if mode in ("keyword", "hybrid"):
            t = time.perf_counter()
            for q in queries:
                hits = [
                    cid for cid, _ in self.store.keyword_search(q, s.keyword_top_k, keyword_scoring)
                ]
                rankings.append(hits)
                for r, cid in enumerate(hits, 1):
                    kw_ranks[cid] = min(r, kw_ranks.get(cid, r))
            timings["keyword_ms"] = (time.perf_counter() - t) * 1000

        if mode in ("dense", "hybrid"):
            t = time.perf_counter()
            with self._model_lock:
                vectors = self.embedder.embed_queries(queries)
            for v in vectors:
                hits = [cid for cid, _ in self.store.dense_search(v, s.dense_top_k)]
                rankings.append(hits)
                for r, cid in enumerate(hits, 1):
                    dense_ranks[cid] = min(r, dense_ranks.get(cid, r))
            timings["dense_ms"] = (time.perf_counter() - t) * 1000

        fused = reciprocal_rank_fusion(rankings, k=s.rrf_k)[: s.fused_top_k]
        chunks = self.store.get_chunks(cid for cid, _ in fused)
        passages = [
            RetrievedPassage(
                chunk=chunks[cid],
                keyword_rank=kw_ranks.get(cid),
                dense_rank=dense_ranks.get(cid),
                fused_score=score,
            )
            for cid, score in fused
            if cid in chunks
        ]
        candidates = len(passages)

        if rerank and self.reranker and passages:
            t = time.perf_counter()
            with self._model_lock:
                scores = self.reranker.score(
                    rerank_query or queries[0], [p.chunk.index_text for p in passages]
                )
            for p, sc in zip(passages, scores, strict=True):
                p.rerank_score = float(sc)
            passages.sort(key=lambda p: p.rerank_score or 0.0, reverse=True)
            timings["rerank_ms"] = (time.perf_counter() - t) * 1000

        if diversify_docs:
            passages = diversify(passages, s.max_chunks_per_doc, top_k)
        else:
            passages = passages[:top_k]
        return RetrievalResult(passages=passages, timings_ms=timings, candidates=candidates)
