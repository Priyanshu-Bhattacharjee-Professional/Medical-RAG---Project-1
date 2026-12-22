"""Download raw source data with a provenance manifest (URL, timestamp, SHA-256) for reproducibility."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import UTC, datetime
from pathlib import Path

import httpx

log = logging.getLogger(__name__)

MEDLINEPLUS_XML_INDEX = "https://medlineplus.gov/xml.html"
GENETICS_SUMMARIES_URL = "https://medlineplus.gov/download/ghr-summaries.xml"
MEDQUAD_ZIP_URL = "https://github.com/abachaa/MedQuAD/archive/refs/heads/master.zip"

USER_AGENT = "medrag-ingest/0.1 (educational research project)"


def _client() -> httpx.Client:
    return httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=120.0, follow_redirects=True)


def latest_topics_url(client: httpx.Client) -> str:
    """MedlinePlus publishes a dated health-topics XML file each weekday; pick the newest."""
    page = client.get(MEDLINEPLUS_XML_INDEX).raise_for_status().text
    files = sorted(set(re.findall(r"mplus_topics_(\d{4}-\d{2}-\d{2})\.xml", page)))
    if not files:
        raise RuntimeError("Could not find a mplus_topics_<date>.xml link on the MedlinePlus page")
    return f"https://medlineplus.gov/xml/mplus_topics_{files[-1]}.xml"


def _fetch(client: httpx.Client, url: str, dest: Path) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256()
    with client.stream("GET", url) as r, dest.open("wb") as f:
        r.raise_for_status()
        for part in r.iter_bytes():
            f.write(part)
            sha.update(part)
    log.info("downloaded %s -> %s", url, dest)
    return {
        "url": url,
        "path": str(dest),
        "sha256": sha.hexdigest(),
        "bytes": dest.stat().st_size,
        "downloaded_at": datetime.now(UTC).isoformat(),
    }


def download_all(raw_dir: Path, include_medquad: bool = True) -> dict:
    manifest: dict[str, dict] = {}
    with _client() as client:
        topics_url = latest_topics_url(client)
        manifest["medlineplus_topics"] = _fetch(client, topics_url, raw_dir / "mplus_topics.xml")
        manifest["medlineplus_genetics"] = _fetch(
            client, GENETICS_SUMMARIES_URL, raw_dir / "ghr_summaries.xml"
        )
        if include_medquad:
            manifest["medquad"] = _fetch(client, MEDQUAD_ZIP_URL, raw_dir / "medquad.zip")
    (raw_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
