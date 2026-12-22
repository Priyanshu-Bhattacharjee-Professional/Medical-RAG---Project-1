"""Domain types shared across ingestion, retrieval, generation and the API."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class SourceType(StrEnum):
    MEDLINEPLUS_TOPIC = "medlineplus_topic"
    GENETICS_CONDITION = "medlineplus_genetics_condition"
    GENETICS_GENE = "medlineplus_genetics_gene"


SOURCE_LABELS = {
    SourceType.MEDLINEPLUS_TOPIC: "MedlinePlus Health Topic",
    SourceType.GENETICS_CONDITION: "MedlinePlus Genetics: Condition",
    SourceType.GENETICS_GENE: "MedlinePlus Genetics: Gene",
}


class SourceDocument(BaseModel):
    """One page of the knowledge base, already cleaned into citable text blocks."""

    doc_id: str
    source: SourceType
    title: str
    url: str
    aliases: list[str] = Field(default_factory=list)
    groups: list[str] = Field(default_factory=list)
    blocks: list[str]  # paragraphs / list blocks, in reading order
    reviewed: str | None = None
    attribution: str = "Source: MedlinePlus, National Library of Medicine"


class Chunk(BaseModel):
    """A retrieval unit. `blocks` stay separate so Claude can cite at block granularity."""

    chunk_id: str
    doc_id: str
    source: SourceType
    title: str
    url: str
    aliases: list[str] = Field(default_factory=list)
    blocks: list[str]
    position: int  # chunk index within the document

    @property
    def text(self) -> str:
        return "\n\n".join(self.blocks)

    @property
    def context_header(self) -> str:
        aka = f" (also called: {', '.join(self.aliases[:6])})" if self.aliases else ""
        return f"{self.title}{aka} | {SOURCE_LABELS[self.source]}"

    @property
    def index_text(self) -> str:
        """Text used for BM25 + embeddings: a contextual header plus the body."""
        return f"{self.context_header}\n\n{self.text}"


class RetrievedPassage(BaseModel):
    chunk: Chunk
    keyword_rank: int | None = None
    dense_rank: int | None = None
    fused_score: float = 0.0
    rerank_score: float | None = None
