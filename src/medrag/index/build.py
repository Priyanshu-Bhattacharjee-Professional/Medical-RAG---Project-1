"""Load processed documents/chunks into Postgres (embeddings computed only for changed docs)."""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from datetime import UTC, datetime

from medrag.config import Settings
from medrag.index.models import Embedder
from medrag.index.store import PgStore
from medrag.ingest.pipeline import load_chunks, load_documents

log = logging.getLogger(__name__)


def build_index(settings: Settings) -> dict:
    t0 = time.perf_counter()
    docs = load_documents(settings.documents_path)
    chunks_by_doc = defaultdict(list)
    for c in load_chunks(settings.chunks_path):
        chunks_by_doc[c.doc_id].append(c)

    embedder = Embedder(settings.embedding_model, settings.embedding_query_prefix, settings.device)
    if embedder.dim != settings.embedding_dim:
        raise ValueError(
            f"{settings.embedding_model} produces {embedder.dim}-d vectors but "
            f"MEDRAG_EMBEDDING_DIM={settings.embedding_dim}; fix the config (and re-create the table)."
        )

    store = PgStore(settings)
    store.init_schema()
    result = store.sync(docs, chunks_by_doc, embedder.embed_documents)
    meta = {
        **result,
        **store.stats(),
        "embedding_model": settings.embedding_model,
        "built_at": datetime.now(UTC).isoformat(),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    store.set_meta("last_index_build", meta)
    store.close()
    return meta
