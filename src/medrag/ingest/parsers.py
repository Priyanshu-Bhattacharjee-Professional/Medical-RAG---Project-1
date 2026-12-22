"""Parse the MedlinePlus XML feeds into clean `SourceDocument`s.

Licensing: only NLM-authored, public-domain content is ingested (health-topic summaries and
MedlinePlus Genetics summaries). Linked third-party pages (A.D.A.M. encyclopedia, drug and
herb monographs, external sites) are copyrighted and deliberately excluded.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag

from medrag.models import SourceDocument, SourceType

_WS = re.compile(r"[ \t\r\f\v]+")
_SPACE_BEFORE_PUNCT = re.compile(r" +([.,;:!?)])")
# Trailing "NIH: National Heart, Lung, and Blood Institute"-style attribution lines.
_AGENCY_LINE = re.compile(r"^[A-Z][A-Za-z&]{1,10}( [A-Z][A-Za-z]{1,10})?: [^.]{3,120}$")


def _clean(text: str) -> str:
    text = _WS.sub(" ", text.replace("\xa0", " "))
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


def _text(tag: Tag) -> str:
    for br in tag.find_all("br"):
        br.replace_with("\n")
    return tag.get_text("")


def _list_lines(lst: Tag, depth: int = 0) -> list[str]:
    """Render a (possibly nested) list as indented "- item" lines."""
    lines: list[str] = []
    for li in lst.find_all("li", recursive=False):
        nested = [n.extract() for n in li.find_all(["ul", "ol"], recursive=False)]
        own = _clean(_text(li)).replace("\n", " ")
        if own:
            lines.append(f"{'  ' * depth}- {own}")
        for n in nested:
            lines.extend(_list_lines(n, depth + 1))
    return lines


def html_to_blocks(html: str) -> list[str]:
    """Convert summary HTML to citable blocks.

    - each <p> becomes a block
    - each <ul>/<ol> becomes one block of "- item" lines
    - each <table> becomes one block of " | "-joined rows
    - an <h3>/<h4> heading is prepended to the first block of its section so that a cited
      block keeps its context ("Symptoms ...")
    """
    soup = BeautifulSoup(html, "html.parser")
    blocks: list[str] = []
    pending_heading: str | None = None

    def emit(text: str) -> None:
        nonlocal pending_heading
        text = _clean(text)
        if not text:
            return
        if pending_heading:
            text = f"{pending_heading}\n{text}"
            pending_heading = None
        # keep an intro sentence ("Symptoms include:") together with the list that follows
        if text.lstrip().startswith("- ") and blocks and blocks[-1].endswith(":"):
            blocks[-1] = f"{blocks[-1]}\n{text}"
            return
        blocks.append(text)

    def walk(node: Tag) -> None:
        nonlocal pending_heading
        for child in node.children:
            if isinstance(child, NavigableString):
                if child.strip():
                    emit(str(child))
                continue
            if not isinstance(child, Tag):
                continue
            name = child.name.lower()
            if name in {"h2", "h3", "h4"}:
                heading = _clean(child.get_text(" "))
                if pending_heading:  # heading with no body: keep it as its own line
                    blocks.append(pending_heading)
                pending_heading = heading or None
            elif name == "p":
                emit(_text(child))
            elif name in {"ul", "ol"}:
                emit("\n".join(_list_lines(child)))
            elif name == "table":
                rows = []
                for tr in child.find_all("tr"):
                    cells = [_clean(_text(c)) for c in tr.find_all(["td", "th"])]
                    rows.append(" | ".join(c for c in cells if c))
                emit("\n".join(r for r in rows if r))
            elif name in {"div", "section", "span", "body", "html"}:
                walk(child)
            elif name in {"img", "br"}:
                continue
            else:
                emit(_text(child))

    walk(soup)
    if pending_heading:
        blocks.append(pending_heading)
    while blocks and _AGENCY_LINE.match(blocks[-1]):
        blocks.pop()
    return blocks


# --------------------------------------------------------------------------------------------
# MedlinePlus health topics
# --------------------------------------------------------------------------------------------


def parse_health_topics(path: Path, language: str = "English") -> Iterator[SourceDocument]:
    root = ET.parse(path).getroot()
    for topic in root.findall("health-topic"):
        if topic.get("language") != language:
            continue
        summary = topic.findtext("full-summary") or ""
        blocks = html_to_blocks(summary)
        if not blocks:
            continue
        yield SourceDocument(
            doc_id=f"mplus-topic-{topic.get('id')}",
            source=SourceType.MEDLINEPLUS_TOPIC,
            title=topic.get("title", "").strip(),
            url=topic.get("url", "").strip(),
            aliases=[a.text.strip() for a in topic.findall("also-called") if a.text],
            groups=[g.text.strip() for g in topic.findall("group") if g.text],
            blocks=blocks,
            reviewed=topic.get("date-created"),
        )


# --------------------------------------------------------------------------------------------
# MedlinePlus Genetics (conditions + genes)
# --------------------------------------------------------------------------------------------


def _ns(root: ET.Element) -> str:
    return root.tag.split("}")[0] + "}" if root.tag.startswith("{") else ""


def _genetics_blocks(elem: ET.Element, ns: str) -> list[str]:
    blocks: list[str] = []
    for text in elem.iter(f"{ns}text"):
        html = text.find(f"{ns}html")
        if html is None:
            continue
        for child in html:
            if child.tag.split("}")[-1] == "p":
                t = _clean("".join(child.itertext()))
                if t:
                    blocks.append(t)
    return blocks


def parse_genetics(path: Path) -> Iterator[SourceDocument]:
    root = ET.parse(path).getroot()
    ns = _ns(root)

    for cond in root.findall(f"{ns}health-condition-summary"):
        blocks = _genetics_blocks(cond, ns)
        patterns = [
            p.findtext(f"{ns}memo")
            for p in cond.iter(f"{ns}inheritance-pattern")
            if p.findtext(f"{ns}memo")
        ]
        name = (cond.findtext(f"{ns}name") or "").strip()
        if patterns:
            blocks.append(f"Inheritance pattern of {name}: {'; '.join(patterns)}.")
        if not blocks:
            continue
        yield SourceDocument(
            doc_id=f"genetics-condition-{cond.get('id')}",
            source=SourceType.GENETICS_CONDITION,
            title=name,
            url=(cond.findtext(f"{ns}ghr-page") or "").strip(),
            aliases=[s.text.strip() for s in cond.iter(f"{ns}synonym") if s.text],
            blocks=blocks,
            reviewed=cond.findtext(f"{ns}reviewed"),
        )

    for gene in root.findall(f"{ns}gene-summary"):
        blocks = _genetics_blocks(gene, ns)
        if not blocks:
            continue
        symbol = (gene.findtext(f"{ns}gene-symbol") or "").strip()
        name = (gene.findtext(f"{ns}name") or "").strip()
        yield SourceDocument(
            doc_id=f"genetics-gene-{symbol.lower()}",
            source=SourceType.GENETICS_GENE,
            title=f"{symbol} gene ({name})" if name else f"{symbol} gene",
            url=(gene.findtext(f"{ns}ghr-page") or "").strip(),
            aliases=[s.text.strip() for s in gene.iter(f"{ns}synonym") if s.text][:10],
            blocks=blocks,
            reviewed=gene.findtext(f"{ns}reviewed"),
        )
