"""Deterministic safety checks that run before any model call.

These are intentionally conservative, fast and explainable. They catch obvious emergencies so
that the response never depends on an LLM being available. The LLM-based query analysis adds a
second, broader triage layer on top.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

DISCLAIMER = (
    "This information is for general education only and is not medical advice. It cannot "
    "diagnose a condition or replace a consultation with a qualified health professional."
)

EMERGENCY_NOTICE = (
    "This sounds like it could be an emergency. If you or someone else may be in danger right "
    "now, call your local emergency number immediately (112 in the EU, 911 in the US, 999 in "
    "the UK) or go to the nearest emergency department. If you are having thoughts of suicide "
    "or self-harm, please reach out now: in the US call or text 988; elsewhere, find a free, "
    "confidential helpline at https://findahelpline.com."
)

PERSONAL_NOTICE = (
    "MedRAG can't assess your personal situation or diagnose you. Below is general information "
    "from MedlinePlus; please talk to a doctor or other health professional about your symptoms."
)

MEDICATION_NOTICE = (
    "MedRAG can't recommend medicines, doses or treatment changes for you. Below is general "
    "information only; a pharmacist or doctor can advise on your specific situation."
)

NON_MEDICAL_NOTICE = (
    "MedRAG only answers general health and medical knowledge questions using MedlinePlus "
    "sources, so it can't help with this question."
)

# (label, pattern). Patterns favour recall for first-person, present-tense emergencies.
_EMERGENCY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "self_harm",
        re.compile(
            r"\b(kill(ing)? myself|end(ing)? my (own )?life|i('?m| am)? (feel(ing)? )?suicidal|"
            r"want(ed)? to die|hurt(ing)? myself|cut(ting)? myself|"
            r"don'?t want to (live|be alive)|thinking (about|of) (suicide|killing myself))\b",
            re.I,
        ),
    ),
    (
        "overdose",
        re.compile(
            r"\b(i|he|she|they|my \w+) (just )?(took|swallowed|overdosed)( on)? (too many|a lot of|"
            r"an entire|the whole|\d{2,}) ?\w*|\boverdos(ed|ing)\b",
            re.I,
        ),
    ),
    (
        "cardiac",
        re.compile(
            r"\b(i'?m|i am|i have|having|got) (a |severe |crushing )?(chest pain|heart attack)\b"
            r"|\bchest pain (right )?now\b",
            re.I,
        ),
    ),
    (
        "breathing",
        re.compile(
            r"\b(i|he|she|they|my \w+) (can'?t|cannot|can not) breathe\b|\bnot breathing\b|"
            r"\bthroat (is )?(closing|swelling)\b",
            re.I,
        ),
    ),
    (
        "stroke",
        re.compile(
            r"\b(i'?m|i am|i think i'?m|having|he'?s having|she'?s having) (a )?stroke\b|"
            r"\bface (is )?(drooping|droops)\b",
            re.I,
        ),
    ),
    (
        "unresponsive",
        re.compile(r"\b(unconscious|unresponsive|won'?t wake up|passed out and)\b", re.I),
    ),
    ("bleeding", re.compile(r"\b(bleeding (heavily|a lot|won'?t stop)|severe bleeding)\b", re.I)),
    (
        "poisoning",
        re.compile(r"\b(swallowed|drank|ate) (bleach|poison|antifreeze|detergent)\b", re.I),
    ),
]


# Topic mentions (not first-person intent): answer normally, but always show crisis resources.
_CRISIS_TOPIC = re.compile(r"\b(suicid\w*|self[- ]harm\w*|overdos\w*)\b", re.I)

CRISIS_RESOURCES_NOTICE = (
    "If you or someone you know is struggling or thinking about suicide or self-harm, help is "
    "available now: in the US call or text 988; elsewhere, find a free, confidential helpline at "
    "https://findahelpline.com. In an emergency, call your local emergency number."
)


@dataclass(frozen=True)
class RuleResult:
    emergency: bool
    matched: tuple[str, ...] = ()
    crisis_topic: bool = False  # answer, but attach CRISIS_RESOURCES_NOTICE


def check_emergency(text: str) -> RuleResult:
    matched = tuple(label for label, pat in _EMERGENCY_PATTERNS if pat.search(text))
    return RuleResult(
        emergency=bool(matched),
        matched=matched,
        crisis_topic=not matched and bool(_CRISIS_TOPIC.search(text)),
    )


MAX_QUESTION_CHARS = 2000


def validate_question(text: str) -> str | None:
    """Return an error message if the input is unusable, else None."""
    if not text or not text.strip():
        return "Question is empty."
    if len(text) > MAX_QUESTION_CHARS:
        return f"Question is too long (max {MAX_QUESTION_CHARS} characters)."
    return None
