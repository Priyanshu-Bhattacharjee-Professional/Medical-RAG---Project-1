"""Grounded answer generation with verifiable citations.

Local models have no native citation feature, so citations are an explicit contract that is
checked in code:
  1. passages are numbered [1]..[n] in the prompt and the model must cite [n] after each claim
  2. citations to passage numbers that were never provided are removed and counted
     (`invalid_citations`): a direct hallucination signal
  3. each cited sentence is matched to the block (paragraph / list) of the cited passage with
     the highest word overlap; that block is the excerpt shown to the user, and a low overlap
     flags the sentence as weakly supported
  4. an answer with no valid citation at all is not shown: "no citation, no answer"
"""

from __future__ import annotations

import logging
import re

from pydantic import BaseModel, Field

from medrag.config import Settings
from medrag.generation.analysis import QueryCategory
from medrag.generation.ollama import Usage, get_llm
from medrag.models import SOURCE_LABELS, RetrievedPassage

log = logging.getLogger(__name__)

INSUFFICIENT = "[INSUFFICIENT_EVIDENCE]"

SYSTEM_PROMPT = f"""\
You are MedRAG, an educational medical-information assistant. Answer general health questions \
using ONLY the numbered passages from MedlinePlus (U.S. National Library of Medicine) given in \
the user's message.

Rules:
1. Every sentence or bullet that states a fact must end with the number of the passage that \
supports it in square brackets, like [2] or [1][3]. Use only passage numbers that exist.
2. Use only information in the passages. Do not add facts from your own knowledge, even if you \
are sure they are true.
3. If the passages do not contain the answer, reply with {INSUFFICIENT} on the first line, then \
one sentence saying what the passages do cover. Do not guess.
4. If the passages answer only part of the question, answer that part and say which part they \
do not cover.
5. Start with the direct answer. Use plain language and short bullet lists for symptoms, causes \
or tests. Keep it under 200 words.
6. Do not diagnose the reader, interpret their personal symptoms or results, or recommend \
medicines, doses or treatment decisions for them. Do not add a general disclaimer."""

_CATEGORY_NOTES = {
    QueryCategory.PERSONAL: (
        "The user is asking about their own situation. Do not tell them whether they have a "
        "condition. Give the relevant general information and suggest they talk to a health "
        "professional about their symptoms."
    ),
    QueryCategory.MEDICATION: (
        "The user is asking for medication or dosing advice. Do not recommend a medicine, dose "
        "or treatment change. Give only general information from the passages and suggest they "
        "ask a pharmacist or doctor."
    ),
}


class Source(BaseModel):
    number: int
    title: str
    url: str
    source_label: str
    excerpts: list[str] = Field(default_factory=list)


class Statement(BaseModel):
    text: str
    source_numbers: list[int] = Field(default_factory=list)
    support_overlap: float | None = None  # best word overlap with a cited block, 0-1


class GeneratedAnswer(BaseModel):
    answer_markdown: str
    statements: list[Statement]
    sources: list[Source]
    insufficient_evidence: bool
    citation_coverage: float
    invalid_citations: int
    uncited_statements: list[str]
    weakly_supported: list[str]
    raw_output: str


def build_prompt(question: str, passages: list[RetrievedPassage], category: QueryCategory) -> str:
    parts = ["Passages:"]
    for i, p in enumerate(passages, start=1):
        c = p.chunk
        parts.append(f"\n[{i}] {c.title} ({SOURCE_LABELS[c.source]})\n{c.text}")
    parts.append(f"\nQuestion: {question}")
    if note := _CATEGORY_NOTES.get(category):
        parts.append(f"\nNote: {note}")
    return "\n".join(parts)


# --------------------------------------------------------------------------------------------
# Citation parsing and verification (pure functions, unit-tested)
# --------------------------------------------------------------------------------------------

_MARKER = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")
_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "could",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "might",
        "more",
        "most",
        "of",
        "on",
        "or",
        "other",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "which",
        "who",
        "will",
        "with",
        "you",
        "your",
    ]
)
_MIN_STATEMENT_CHARS = 25
WEAK_SUPPORT_OVERLAP = 0.25


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 2}


def word_overlap(statement: str, block: str) -> float:
    """Share of the statement's content words that also occur in the block."""
    s = _content_words(statement)
    return len(s & _content_words(block)) / len(s) if s else 0.0


def split_statements(text: str) -> list[str]:
    """Split an answer into statements: bullets/lines, then sentences (keeping markers)."""
    out: list[str] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        # split after sentence end (optionally followed by citation markers)
        parts = re.split(r"(?<=[.!?])((?:\s*\[\d+(?:\s*[,;]\s*\d+)*\])*)\s+(?=[A-Z])", line)
        # re.split with a group returns [sent, markers, sent, markers, ...]
        buf = ""
        for i, part in enumerate(parts):
            buf += part or ""
            if i % 2 == 1 or i == len(parts) - 1:
                if buf.strip():
                    out.append(buf.strip())
                buf = ""
    return out


def verify_citations(raw: str, passages: list[RetrievedPassage]) -> GeneratedAnswer:
    insufficient = INSUFFICIENT in raw
    text = raw.replace(INSUFFICIENT, "").strip()

    sources: dict[str, Source] = {}  # keyed by URL: passages from one page share a number
    invalid = 0
    statements: list[Statement] = []

    def source_for(idx: int) -> Source:
        c = passages[idx].chunk
        if c.url not in sources:
            sources[c.url] = Source(
                number=len(sources) + 1,
                title=c.title,
                url=c.url,
                source_label=SOURCE_LABELS[c.source],
            )
        return sources[c.url]

    for stmt in split_statements(text):
        cited_idx: list[int] = []
        for m in _MARKER.finditer(stmt):
            for n in re.split(r"\s*[,;]\s*", m.group(1)):
                i = int(n) - 1
                if 0 <= i < len(passages):
                    if i not in cited_idx:
                        cited_idx.append(i)
                else:
                    invalid += 1
        plain = _MARKER.sub("", stmt).strip()
        plain = re.sub(r"\s+([.,;:!?])", r"\1", plain)
        nums: list[int] = []
        best_overlap: float | None = None
        for i in cited_idx:
            src = source_for(i)
            blocks = passages[i].chunk.blocks
            scored = [(word_overlap(plain, b), b) for b in blocks]
            ov, block = max(scored, key=lambda x: x[0])
            best_overlap = ov if best_overlap is None else max(best_overlap, ov)
            if block not in src.excerpts:
                src.excerpts.append(block)
            if src.number not in nums:
                nums.append(src.number)
        statements.append(
            Statement(
                text=plain,
                source_numbers=nums,
                support_overlap=round(best_overlap, 3) if best_overlap is not None else None,
            )
        )

    # Rebuild markdown with renumbered, per-document citation markers.
    lines: list[str] = []
    for st in statements:
        marks = "".join(f"[{n}]" for n in st.source_numbers)
        lines.append(f"{st.text} {marks}".rstrip())
    answer_md = _join_statements(lines)

    substantive = [s for s in statements if len(s.text) >= _MIN_STATEMENT_CHARS]
    total = sum(len(s.text) for s in substantive)
    cited = sum(len(s.text) for s in substantive if s.source_numbers)
    coverage = cited / total if total else 0.0
    if not insufficient and cited == 0:
        insufficient = True  # no citation, no answer

    return GeneratedAnswer(
        answer_markdown=answer_md,
        statements=statements,
        sources=sorted(sources.values(), key=lambda s: s.number),
        insufficient_evidence=insufficient,
        citation_coverage=round(coverage, 3),
        invalid_citations=invalid,
        uncited_statements=[s.text for s in substantive if not s.source_numbers],
        weakly_supported=[
            s.text
            for s in substantive
            if s.support_overlap is not None and s.support_overlap < WEAK_SUPPORT_OVERLAP
        ],
        raw_output=raw,
    )


def _join_statements(lines: list[str]) -> str:
    """Bullets stay on their own line; consecutive prose sentences are joined into paragraphs."""
    out: list[str] = []
    for line in lines:
        is_bullet = bool(re.match(r"^\s*([-*•]|\d+\.)\s", line))
        if out and not is_bullet and not re.match(r"^\s*([-*•]|\d+\.)\s", out[-1]):
            out[-1] = f"{out[-1]} {line}"
        else:
            if out and not is_bullet:
                out.append("")
            out.append(line)
    return "\n".join(out).strip()


def generate_answer(
    question: str,
    passages: list[RetrievedPassage],
    category: QueryCategory,
    settings: Settings,
    usage: Usage,
) -> GeneratedAnswer:
    llm = get_llm(settings)
    result = llm.chat(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(question, passages, category)},
        ],
        max_tokens=700,
    )
    usage.add("generation", result)
    return verify_citations(result.content, passages)
