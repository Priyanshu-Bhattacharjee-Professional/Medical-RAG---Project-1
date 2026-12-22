from medrag.generation.generator import (
    INSUFFICIENT,
    split_statements,
    verify_citations,
    word_overlap,
)
from medrag.models import Chunk, RetrievedPassage, SourceType


def _passage(doc, url, blocks):
    return RetrievedPassage(
        chunk=Chunk(
            chunk_id=f"{doc}#0",
            doc_id=doc,
            source=SourceType.MEDLINEPLUS_TOPIC,
            title=doc.title(),
            url=url,
            blocks=blocks,
            position=0,
        )
    )


PASSAGES = [
    _passage(
        "anemia",
        "https://medlineplus.gov/anemia.html",
        [
            "If you have anemia, your blood does not carry enough oxygen to the rest of your body.",
            "Anemia can make you feel tired, cold, dizzy, and irritable. You may be short of breath.",
        ],
    ),
    _passage(
        "iron",
        "https://medlineplus.gov/iron.html",
        [
            "Iron deficiency anemia can cause fatigue, shortness of breath, and trouble with memory.",
        ],
    ),
    # second chunk of the same page as passage 1 -> must share source number 1
    _passage(
        "anemia",
        "https://medlineplus.gov/anemia.html",
        ["Treatment depends on the kind of anemia."],
    ),
]


def test_valid_citations_are_renumbered_per_document_with_excerpts():
    raw = (
        "Anemia means your blood does not carry enough oxygen [1]. "
        "It can make you feel tired and dizzy [1][2].\n"
        "- Trouble with memory [2]\n- Treatment depends on the type [3]"
    )
    ans = verify_citations(raw, PASSAGES)
    assert not ans.insufficient_evidence
    assert ans.invalid_citations == 0
    assert [s.url for s in ans.sources] == [
        "https://medlineplus.gov/anemia.html",
        "https://medlineplus.gov/iron.html",
    ]
    # passage 3 is the anemia page again -> cited as [1]
    assert ans.answer_markdown.endswith("- Treatment depends on the type [1]")
    # excerpt is the block that best matches the statement
    assert any("tired, cold, dizzy" in e for e in ans.sources[0].excerpts)
    assert ans.citation_coverage == 1.0


def test_out_of_range_citation_is_counted_and_removed():
    ans = verify_citations("Anemia causes tiredness and dizziness [7].", PASSAGES)
    assert ans.invalid_citations == 1
    assert "[7]" not in ans.answer_markdown
    assert ans.insufficient_evidence  # nothing valid cited -> no citation, no answer


def test_uncited_statement_lowers_coverage():
    raw = "Anemia can make you feel tired and dizzy [1]. It is usually caused by eating too much candy."
    ans = verify_citations(raw, PASSAGES)
    assert 0 < ans.citation_coverage < 1
    assert ans.uncited_statements == ["It is usually caused by eating too much candy."]


def test_insufficient_sentinel():
    ans = verify_citations(f"{INSUFFICIENT}\nThe passages do not cover drug doses.", PASSAGES)
    assert ans.insufficient_evidence
    assert INSUFFICIENT not in ans.answer_markdown


def test_weak_support_flagged_when_cited_block_does_not_match():
    ans = verify_citations("Vitamin C megadoses cure leukemia within days [2].", PASSAGES)
    assert ans.weakly_supported


def test_split_statements_keeps_markers_with_sentence():
    parts = split_statements("First fact here [1]. Second fact [2][3]. Third.")
    assert parts == ["First fact here [1].", "Second fact [2][3].", "Third."]


def test_word_overlap():
    assert word_overlap("tired dizzy", "You may feel tired and dizzy") == 1.0
    assert word_overlap("", "anything") == 0.0
