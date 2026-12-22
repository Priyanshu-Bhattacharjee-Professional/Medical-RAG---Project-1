"""raw XML -> documents.jsonl -> chunks.jsonl"""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path

from medrag.config import Settings
from medrag.ingest.chunking import chunk_documents
from medrag.ingest.parsers import parse_genetics, parse_health_topics
from medrag.models import Chunk, SourceDocument

log = logging.getLogger(__name__)


def _write_jsonl(path: Path, items) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w") as f:
        for item in items:
            f.write(item.model_dump_json() + "\n")
            n += 1
    return n


def load_documents(path: Path) -> list[SourceDocument]:
    with path.open() as f:
        return [SourceDocument.model_validate_json(line) for line in f]


def load_chunks(path: Path) -> list[Chunk]:
    with path.open() as f:
        return [Chunk.model_validate_json(line) for line in f]


def run_ingest(settings: Settings) -> dict:
    docs: list[SourceDocument] = []
    docs += parse_health_topics(settings.raw_dir / "mplus_topics.xml")
    docs += parse_genetics(settings.raw_dir / "ghr_summaries.xml")

    # de-duplicate by URL (should be a no-op, but feeds occasionally repeat entries)
    seen: set[str] = set()
    unique = [d for d in docs if not (d.url in seen or seen.add(d.url))]

    chunks = list(chunk_documents(unique, settings.chunk_max_chars, settings.chunk_min_chars))
    _write_jsonl(settings.documents_path, unique)
    _write_jsonl(settings.chunks_path, chunks)

    lengths = sorted(len(c.text) for c in chunks)
    stats = {
        "documents": len(unique),
        "documents_by_source": dict(Counter(d.source.value for d in unique)),
        "chunks": len(chunks),
        "chunk_chars_p50": lengths[len(lengths) // 2],
        "chunk_chars_p95": lengths[int(len(lengths) * 0.95)],
        "chunk_chars_max": lengths[-1],
    }
    (settings.processed_dir / "ingest_stats.json").write_text(json.dumps(stats, indent=2))
    return stats
