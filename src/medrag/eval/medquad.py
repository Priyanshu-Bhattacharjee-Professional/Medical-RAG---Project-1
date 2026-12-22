"""Build evaluation items from MedQuAD (Ben Abacha & Demner-Fushman, 2019; CC BY 4.0).

Only the MedQuAD collections drawn from the same sources as our corpus are used, so every item
has a gold page that exists in the index:
  - 4_MPlus_Health_Topics_QA  -> MedlinePlus health topics
  - 3_GHR_QA                  -> Genetics Home Reference, now MedlinePlus Genetics

MedQuAD dates from 2017-2019; pages renamed since then no longer match and are dropped
(the loader reports how many).
"""

from __future__ import annotations

import random
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path

from pydantic import BaseModel

IN_CORPUS_COLLECTIONS = ("3_GHR_QA", "4_MPlus_Health_Topics_QA")


class EvalItem(BaseModel):
    qid: str
    question: str
    reference_answer: str
    qtype: str
    collection: str
    gold_key: str
    gold_url: str
    focus: str


def url_key(url: str) -> str:
    """Normalise old and new MedlinePlus / GHR URLs to a comparable key."""
    u = url.strip().lower().split("?")[0].split("#")[0].rstrip("/")
    u = re.sub(r"^https?://(www\.)?", "", u)
    u = re.sub(r"\.html?$", "", u)
    for prefix in ("ghr.nlm.nih.gov/", "medlineplus.gov/genetics/"):
        if u.startswith(prefix):
            return "genetics:" + u[len(prefix) :]
    for prefix in ("nlm.nih.gov/medlineplus/", "medlineplus.gov/"):
        if u.startswith(prefix):
            return "mplus:" + u[len(prefix) :]
    return u


def load_medquad(zip_path: Path, corpus_keys: set[str]) -> tuple[list[EvalItem], dict]:
    items: list[EvalItem] = []
    stats: dict[str, int] = defaultdict(int)
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            parts = name.split("/")
            if (
                len(parts) < 3
                or parts[-2] not in IN_CORPUS_COLLECTIONS
                or not name.endswith(".xml")
            ):
                continue
            collection = parts[-2]
            root = ET.fromstring(zf.read(name))
            url = root.get("url", "")
            key = url_key(url)
            focus = root.findtext("Focus") or ""
            for pair in root.iter("QAPair"):
                q = pair.find("Question")
                answer = (pair.findtext("Answer") or "").strip()
                if q is None or not (q.text or "").strip() or not answer:
                    stats["skipped_empty"] += 1
                    continue
                stats[f"{collection}_total"] += 1
                if key not in corpus_keys:
                    stats[f"{collection}_gold_missing"] += 1
                    continue
                items.append(
                    EvalItem(
                        qid=q.get("qid", ""),
                        question=re.sub(r"\s+", " ", q.text).strip().replace(" ?", "?"),
                        reference_answer=re.sub(r"\s+", " ", answer),
                        qtype=q.get("qtype", "unknown"),
                        collection=collection,
                        gold_key=key,
                        gold_url=url,
                        focus=focus,
                    )
                )
    stats["usable"] = len(items)
    return items, dict(stats)


def stratified_sample(items: list[EvalItem], n: int, seed: int = 13) -> list[EvalItem]:
    """Sample across (collection, qtype) strata so frequent question types do not dominate."""
    rng = random.Random(seed)
    strata: dict[tuple[str, str], list[EvalItem]] = defaultdict(list)
    for it in items:
        strata[(it.collection, it.qtype)].append(it)
    for bucket in strata.values():
        rng.shuffle(bucket)
    out: list[EvalItem] = []
    keys = sorted(strata)
    while len(out) < n and any(strata[k] for k in keys):
        for k in keys:
            if strata[k] and len(out) < n:
                out.append(strata[k].pop())
    rng.shuffle(out)
    return out
