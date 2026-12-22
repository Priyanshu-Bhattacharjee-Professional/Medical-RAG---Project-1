from medrag.ingest.chunking import chunk_document
from medrag.ingest.parsers import html_to_blocks
from medrag.models import SourceDocument, SourceType


def test_html_to_blocks_paragraphs_lists_and_headings():
    html = """
    <h3>What is anemia?</h3><p>Anemia means low <a href="x">hemoglobin</a> .</p>
    <p>Symptoms include:</p><ul><li>Fatigue</li><li>Pale skin<ul><li>nested</li></ul></li></ul>
    <p>NIH: National Heart, Lung, and Blood Institute</p>
    """
    blocks = html_to_blocks(html)
    # heading is attached to the first block of its section; no space before punctuation
    assert blocks[0] == "What is anemia?\nAnemia means low hemoglobin."
    # an intro line ending in ':' is merged with the following list; nested items kept
    assert blocks[1].startswith("Symptoms include:\n- Fatigue\n- Pale skin")
    assert "- nested" in blocks[1]
    # trailing agency attribution line is dropped
    assert not any(b.startswith("NIH:") for b in blocks)


def test_html_to_blocks_table():
    blocks = html_to_blocks(
        "<table><tr><th>Test</th><th>Range</th></tr><tr><td>A1C</td><td>&lt;5.7%</td></tr></table>"
    )
    assert blocks == ["Test | Range\nA1C | <5.7%"]


def _doc(blocks):
    return SourceDocument(
        doc_id="d1",
        source=SourceType.MEDLINEPLUS_TOPIC,
        title="T",
        url="https://medlineplus.gov/t.html",
        blocks=blocks,
    )


def test_chunking_respects_max_size_and_keeps_all_text():
    blocks = [f"Paragraph {i}. " + "word " * 60 for i in range(10)]
    chunks = chunk_document(_doc(blocks), max_chars=800, min_chars=200)
    assert len(chunks) > 1
    assert all(len(c.text) <= 800 * 1.25 for c in chunks)
    joined = "\n\n".join(c.text for c in chunks)
    for b in blocks:
        assert b in joined
    assert [c.position for c in chunks] == list(range(len(chunks)))
    assert chunks[0].chunk_id == "d1#0"


def test_chunking_starts_new_chunk_at_section_heading():
    blocks = [
        "Intro text. " * 25,
        "Symptoms\n" + "Fever and cough are common. " * 10,
        "Causes\n" + "A virus causes it. " * 15,
    ]
    chunks = chunk_document(_doc(blocks), max_chars=1200, min_chars=200)
    assert [c.blocks[0].split("\n")[0] for c in chunks] == [
        "Intro text. " * 25,
        "Symptoms",
        "Causes",
    ]


def test_tiny_trailing_section_is_merged_not_left_alone():
    blocks = ["Intro text. " * 25, "Symptoms\nFever."]
    chunks = chunk_document(_doc(blocks), max_chars=1200, min_chars=200)
    assert len(chunks) == 1


def test_long_block_split_by_sentence():
    block = " ".join(f"Sentence number {i} is here." for i in range(100))
    chunks = chunk_document(_doc([block]), max_chars=300, min_chars=50)
    assert all(len(c.text) <= 300 * 1.25 for c in chunks)
    assert all(c.text.endswith(".") for c in chunks)
