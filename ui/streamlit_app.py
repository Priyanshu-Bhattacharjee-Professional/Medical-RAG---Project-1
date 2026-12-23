"""MedRAG Streamlit UI: a thin client of the FastAPI service (no model code in the UI image)."""

from __future__ import annotations

import hmac
import os
import re
import time

import httpx
import streamlit as st

API_URL = os.environ.get("MEDRAG_API_URL", "http://localhost:8000")
TIMEOUT_S = float(os.environ.get("MEDRAG_UI_TIMEOUT_S", "300"))
# When set, the UI asks for this password before anything else (public deployments).
UI_PASSWORD = os.environ.get("MEDRAG_UI_PASSWORD", "")

EXAMPLES = [
    "What are the common symptoms of iron deficiency anaemia?",
    "What is HbA1c?",
    "How is cystic fibrosis inherited?",
    "What are the warning signs of a stroke?",
]

st.set_page_config(page_title="MedRAG", page_icon="🩺", layout="centered")
st.title("MedRAG")
st.caption(
    "General health information grounded in MedlinePlus, with a citation for every statement. "
    "Educational only, not medical advice."
)


def require_password() -> None:
    """Simple shared-password gate. No-op when MEDRAG_UI_PASSWORD is unset (local use)."""
    if not UI_PASSWORD or st.session_state.get("authenticated"):
        return
    with st.form("login"):
        attempt = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Enter")
    if submitted:
        if hmac.compare_digest(attempt.encode(), UI_PASSWORD.encode()):
            st.session_state["authenticated"] = True
            st.rerun()
        time.sleep(2)  # slow down guessing
        st.error("Wrong password.")
    st.stop()


require_password()


@st.cache_data(ttl=30)
def api_ready() -> tuple[bool, dict]:
    try:
        r = httpx.get(f"{API_URL}/readyz", timeout=10)
        return r.status_code == 200, r.json()
    except httpx.HTTPError as exc:
        return False, {"error": str(exc)}


def ask(question: str) -> dict:
    r = httpx.post(f"{API_URL}/v1/ask", json={"question": question}, timeout=TIMEOUT_S)
    r.raise_for_status()
    return r.json()


def link_citations(md: str) -> str:
    """Render [n] markers as superscript-style references."""
    return re.sub(r"\[(\d+)\]", r"<sup>[\1]</sup>", md)


ready, info = api_ready()
if not ready:
    st.warning(f"The backend is not ready yet: {info}")

cols = st.columns(len(EXAMPLES))
for col, ex in zip(cols, EXAMPLES, strict=True):
    if col.button(ex, use_container_width=True):
        st.session_state["q"] = ex

question = st.text_input("Ask a health question", key="q", max_chars=2000)

if question:
    with st.spinner(
        "Searching MedlinePlus and writing a cited answer (a local CPU model can take up to a minute)…"
    ):
        try:
            data = ask(question)
        except httpx.HTTPError as exc:
            st.error(f"Request failed: {exc}")
            st.stop()

    status = data["status"]
    if status == "emergency":
        st.error(data["notice"])
        st.stop()
    if data.get("notice"):
        st.info(data["notice"])
    if status == "declined":
        st.stop()

    badge = {
        "answered": "✅ Answered from sources",
        "insufficient_evidence": "⚠️ Not enough evidence",
        "error": "❌ Error",
    }.get(status, status)
    if data["support"].get("low_support"):
        badge += " · some statements are weakly supported"
    st.markdown(f"**{badge}**")
    st.markdown(link_citations(data["answer"]), unsafe_allow_html=True)

    if data["sources"]:
        st.subheader("Sources")
        for s in data["sources"]:
            st.markdown(f"**[{s['number']}]** [{s['title']}]({s['url']}) · {s['source_label']}")
            for ex in s["excerpts"]:
                st.markdown("> " + ex.replace("\n", "\n> "))

    with st.expander(f"Trace · {data['trace']['timings_ms'].get('total', 0) / 1000:.1f} s"):
        st.json({k: data[k] for k in ("category", "support", "retrieved", "trace")})

st.divider()
st.caption(
    "Source: MedlinePlus, National Library of Medicine. MedRAG is an independent project and is "
    "not affiliated with or endorsed by NLM. " + "This information cannot diagnose a condition or "
    "replace a health professional."
)
