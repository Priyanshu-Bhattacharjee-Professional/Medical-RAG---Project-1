"""PostgreSQL storage: documents, chunks, pgvector embeddings and full-text search.

Schema
  documents     one row per source page, with a content hash for incremental re-ingestion
  chunks        retrieval units: citable blocks (jsonb), embedding (pgvector, HNSW index),
                tsvector (GIN index; title/aliases weighted A, body weighted B)
  lexeme_stats  document frequency + IDF per lexeme, computed with ts_stat()

Keyword scoring
  Postgres' ts_rank/ts_rank_cd have no inverse-document-frequency term, so a common word
  ("symptoms") counts as much as a rare, decisive one ("HbA1c"). The default "idf" scorer sums
  the IDF of matched query lexemes (1.5x when the lexeme is in the title/aliases), a BM25-style
  score without term-frequency saturation. "ts_rank" keeps the stock ranking for comparison.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
from collections.abc import Callable, Iterable

import numpy as np
from pgvector.psycopg import register_vector
from psycopg import Connection
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from medrag.config import Settings
from medrag.models import Chunk, SourceDocument, SourceType

log = logging.getLogger(__name__)


def _schema(dim: int) -> str:
    return f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    doc_id        text PRIMARY KEY,
    source        text NOT NULL,
    title         text NOT NULL,
    url           text NOT NULL UNIQUE,
    aliases       text[] NOT NULL DEFAULT '{{}}',
    groups        text[] NOT NULL DEFAULT '{{}}',
    reviewed      text,
    content_hash  text NOT NULL,
    updated_at    timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id   text PRIMARY KEY,
    doc_id     text NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    position   int  NOT NULL,
    header     text NOT NULL,
    body       text NOT NULL,
    blocks     jsonb NOT NULL,
    embedding  vector({dim}) NOT NULL,
    tsv        tsvector GENERATED ALWAYS AS (
                   setweight(to_tsvector('english', header), 'A') ||
                   setweight(to_tsvector('english', body), 'B')
               ) STORED
);

CREATE INDEX IF NOT EXISTS chunks_doc_id_idx ON chunks (doc_id);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);

CREATE TABLE IF NOT EXISTS lexeme_stats (
    lexeme  text PRIMARY KEY,
    ndoc    int NOT NULL,
    idf     double precision NOT NULL
);

CREATE TABLE IF NOT EXISTS index_meta (
    key    text PRIMARY KEY,
    value  jsonb NOT NULL
);
"""


_KEYWORD_IDF_SQL = """
WITH w AS (
    SELECT s.idf,
           quote_literal(s.lexeme)::tsquery          AS tq,
           (quote_literal(s.lexeme) || ':A')::tsquery AS tq_title
    FROM (SELECT DISTINCT unnest(tsvector_to_array(to_tsvector('english', %(q)s))) AS lexeme) q
    JOIN lexeme_stats s USING (lexeme)
)
SELECT c.chunk_id,
       SUM(w.idf * CASE WHEN c.tsv @@ w.tq_title THEN 1.5 ELSE 1.0 END) AS score
FROM w
JOIN chunks c ON c.tsv @@ w.tq
GROUP BY c.chunk_id
ORDER BY score DESC
LIMIT %(k)s
"""

_KEYWORD_TSRANK_SQL = """
WITH q AS (
    SELECT NULLIF(replace(plainto_tsquery('english', %(q)s)::text, '&', '|'), '')::tsquery AS query
)
SELECT c.chunk_id, ts_rank_cd(c.tsv, q.query, 32) AS score
FROM chunks c, q
WHERE c.tsv @@ q.query
ORDER BY score DESC
LIMIT %(k)s
"""


def content_hash(doc: SourceDocument) -> str:
    payload = json.dumps(doc.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


class PgStore:
    def __init__(self, settings: Settings, pool: ConnectionPool | None = None):
        self.s = settings
        self.pool = pool or ConnectionPool(
            settings.database_url,
            min_size=settings.db_pool_min,
            max_size=settings.db_pool_max,
            kwargs={"autocommit": True},
            configure=self._configure,
            open=True,
        )

    @staticmethod
    def _configure(conn: Connection) -> None:
        # fails harmlessly before the extension exists (first run, before init_schema)
        with contextlib.suppress(Exception):
            register_vector(conn)

    def close(self) -> None:
        self.pool.close()

    # ---------------------------------------------------------------------------------------
    # Schema + ingestion
    # ---------------------------------------------------------------------------------------

    def init_schema(self) -> None:
        with self.pool.connection() as conn:
            conn.execute(_schema(self.s.embedding_dim))
            register_vector(conn)
        # connections opened before the extension existed lack the vector adapter
        self.pool.close()
        self.pool = ConnectionPool(
            self.s.database_url,
            min_size=self.s.db_pool_min,
            max_size=self.s.db_pool_max,
            kwargs={"autocommit": True},
            configure=self._configure,
            open=True,
        )

    def existing_hashes(self) -> dict[str, str]:
        with self.pool.connection() as conn:
            rows = conn.execute("SELECT doc_id, content_hash FROM documents").fetchall()
        return {r[0]: r[1] for r in rows}

    def sync(
        self,
        docs: list[SourceDocument],
        chunks_by_doc: dict[str, list[Chunk]],
        embed: Callable[[list[str]], np.ndarray],
        batch_docs: int = 200,
    ) -> dict:
        """Incrementally sync the corpus: insert new, re-embed changed, delete removed docs."""
        existing = self.existing_hashes()
        hashes = {d.doc_id: content_hash(d) for d in docs}
        changed = [d for d in docs if existing.get(d.doc_id) != hashes[d.doc_id]]
        removed = sorted(set(existing) - set(hashes))

        with self.pool.connection() as conn:
            if removed:
                conn.execute("DELETE FROM documents WHERE doc_id = ANY(%s)", (removed,))

        for start in range(0, len(changed), batch_docs):
            batch = changed[start : start + batch_docs]
            batch_chunks = [c for d in batch for c in chunks_by_doc.get(d.doc_id, [])]
            vectors = embed([c.index_text for c in batch_chunks]) if batch_chunks else []
            with self.pool.connection() as conn, conn.transaction():
                ids = [d.doc_id for d in batch]
                conn.execute("DELETE FROM chunks WHERE doc_id = ANY(%s)", (ids,))
                with conn.cursor() as cur:
                    cur.executemany(
                        """
                        INSERT INTO documents (doc_id, source, title, url, aliases, groups,
                                               reviewed, content_hash, updated_at)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, now())
                        ON CONFLICT (doc_id) DO UPDATE SET
                            source = EXCLUDED.source, title = EXCLUDED.title, url = EXCLUDED.url,
                            aliases = EXCLUDED.aliases, groups = EXCLUDED.groups,
                            reviewed = EXCLUDED.reviewed, content_hash = EXCLUDED.content_hash,
                            updated_at = now()
                        """,
                        [
                            (
                                d.doc_id,
                                d.source.value,
                                d.title,
                                d.url,
                                d.aliases,
                                d.groups,
                                d.reviewed,
                                hashes[d.doc_id],
                            )
                            for d in batch
                        ],
                    )
                    cur.executemany(
                        """
                        INSERT INTO chunks (chunk_id, doc_id, position, header, body, blocks, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                        """,
                        [
                            (
                                c.chunk_id,
                                c.doc_id,
                                c.position,
                                c.context_header,
                                c.text,
                                json.dumps(c.blocks),
                                vectors[i],
                            )
                            for i, c in enumerate(batch_chunks)
                        ],
                    )
            log.info(
                "synced %d/%d changed documents",
                min(start + batch_docs, len(changed)),
                len(changed),
            )

        if changed or removed:
            self.refresh_lexeme_stats()
        return {
            "documents_total": len(docs),
            "documents_changed": len(changed),
            "documents_removed": len(removed),
        }

    def refresh_lexeme_stats(self) -> None:
        with self.pool.connection() as conn, conn.transaction():
            conn.execute("TRUNCATE lexeme_stats")
            conn.execute(
                """
                INSERT INTO lexeme_stats (lexeme, ndoc, idf)
                SELECT word, ndoc, ln(1 + (n.total - ndoc + 0.5) / (ndoc + 0.5))
                FROM ts_stat('SELECT tsv FROM chunks'), (SELECT count(*) AS total FROM chunks) n
                """
            )
            conn.execute("ANALYZE chunks")

    def set_meta(self, key: str, value: dict) -> None:
        with self.pool.connection() as conn:
            conn.execute(
                "INSERT INTO index_meta (key, value) VALUES (%s, %s) "
                "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
                (key, json.dumps(value)),
            )

    # ---------------------------------------------------------------------------------------
    # Search
    # ---------------------------------------------------------------------------------------

    def dense_search(self, vector: np.ndarray, k: int) -> list[tuple[str, float]]:
        with self.pool.connection() as conn, conn.transaction():
            conn.execute(f"SET LOCAL hnsw.ef_search = {int(self.s.hnsw_ef_search)}")
            rows = conn.execute(
                "SELECT chunk_id, 1 - (embedding <=> %s) AS score FROM chunks "
                "ORDER BY embedding <=> %s LIMIT %s",
                (vector, vector, k),
            ).fetchall()
        return [(r[0], float(r[1])) for r in rows]

    def keyword_search(
        self, query: str, k: int, scoring: str | None = None
    ) -> list[tuple[str, float]]:
        scoring = scoring or self.s.keyword_scoring
        sql = _KEYWORD_IDF_SQL if scoring == "idf" else _KEYWORD_TSRANK_SQL
        with self.pool.connection() as conn:
            rows = conn.execute(sql, {"q": query, "k": k}).fetchall()
        return [(r[0], float(r[1])) for r in rows]

    def get_chunks(self, chunk_ids: Iterable[str]) -> dict[str, Chunk]:
        ids = list(chunk_ids)
        if not ids:
            return {}
        with self.pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            rows = cur.execute(
                """
                SELECT c.chunk_id, c.doc_id, c.position, c.blocks,
                       d.source, d.title, d.url, d.aliases
                FROM chunks c JOIN documents d USING (doc_id)
                WHERE c.chunk_id = ANY(%s)
                """,
                (ids,),
            ).fetchall()
        return {
            r["chunk_id"]: Chunk(
                chunk_id=r["chunk_id"],
                doc_id=r["doc_id"],
                position=r["position"],
                blocks=r["blocks"],
                source=SourceType(r["source"]),
                title=r["title"],
                url=r["url"],
                aliases=r["aliases"],
            )
            for r in rows
        }

    def stats(self) -> dict:
        with self.pool.connection() as conn:
            docs = conn.execute("SELECT count(*) FROM documents").fetchone()[0]
            chunks = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
        return {"documents": docs, "chunks": chunks}

    def ping(self) -> bool:
        with self.pool.connection() as conn:
            return conn.execute("SELECT 1").fetchone()[0] == 1
