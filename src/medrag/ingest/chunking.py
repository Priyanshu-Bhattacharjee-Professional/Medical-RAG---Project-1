"""Structure-aware chunking.

Chunks are built from whole blocks (paragraphs, lists, tables), never cutting mid-sentence.
A new chunk starts at a section heading once the current chunk is big enough, so a chunk
tends to cover one section ("Symptoms", "Causes", ...). Oversized blocks are split by sentence.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator

from medrag.models import Chunk, SourceDocument

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def _split_long_block(block: str, max_chars: int) -> list[str]:
    if len(block) <= max_chars:
        return [block]
    if "\n- " in block:  # a list: split between items
        parts, cur = [], ""
        for line in block.split("\n"):
            if cur and len(cur) + len(line) + 1 > max_chars:
                parts.append(cur)
                cur = line
            else:
                cur = f"{cur}\n{line}" if cur else line
        return parts + ([cur] if cur else [])
    parts, cur = [], ""
    for sent in _SENT_SPLIT.split(block):
        if cur and len(cur) + len(sent) + 1 > max_chars:
            parts.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}" if cur else sent
    return parts + ([cur] if cur else [])


def _starts_section(block: str) -> bool:
    first, _, rest = block.partition("\n")
    return bool(rest) and len(first) < 80 and not first.endswith(".")


def chunk_document(doc: SourceDocument, max_chars: int, min_chars: int) -> list[Chunk]:
    pieces = [p for b in doc.blocks for p in _split_long_block(b, max_chars)]
    groups: list[list[str]] = []
    cur: list[str] = []
    cur_len = 0
    for piece in pieces:
        boundary = _starts_section(piece) and cur_len >= min_chars
        if cur and (cur_len + len(piece) > max_chars or boundary):
            groups.append(cur)
            cur, cur_len = [], 0
        cur.append(piece)
        cur_len += len(piece)
    if cur:
        # merge a tiny tail into the previous chunk if it fits
        if (
            groups
            and cur_len < min_chars
            and sum(map(len, groups[-1])) + cur_len <= max_chars * 1.25
        ):
            groups[-1].extend(cur)
        else:
            groups.append(cur)

    return [
        Chunk(
            chunk_id=f"{doc.doc_id}#{i}",
            doc_id=doc.doc_id,
            source=doc.source,
            title=doc.title,
            url=doc.url,
            aliases=doc.aliases,
            blocks=g,
            position=i,
        )
        for i, g in enumerate(groups)
    ]


def chunk_documents(
    docs: Iterable[SourceDocument], max_chars: int, min_chars: int
) -> Iterator[Chunk]:
    for doc in docs:
        yield from chunk_document(doc, max_chars, min_chars)
