"""Query understanding: safety triage + search-query rewriting in one JSON-constrained call."""

from __future__ import annotations

import logging
from enum import StrEnum

from pydantic import BaseModel, Field, ValidationError

from medrag.config import Settings
from medrag.generation.ollama import LLMError, Usage, get_llm

log = logging.getLogger(__name__)


class QueryCategory(StrEnum):
    GENERAL = "general_medical_info"
    PERSONAL = "personal_medical_situation"
    MEDICATION = "medication_or_dosing_advice"
    EMERGENCY = "emergency"
    NON_MEDICAL = "non_medical"


class QueryAnalysis(BaseModel):
    category: QueryCategory
    general_question: str = Field(
        description="The question restated as a general health-knowledge question, without "
        "personal details."
    )
    search_queries: list[str] = Field(
        description="1-3 short search queries using standard US medical terms.",
        max_length=3,
    )


ANALYSIS_SYSTEM = """\
You triage messages sent to a medical-information tool that answers general health questions \
from MedlinePlus. Do not answer the message. Return JSON only.

category, one of:
- general_medical_info: a general question about a condition, symptom, test, genetics, \
prevention or healthy living.
- personal_medical_situation: describes the user's own (or a specific person's) symptoms or \
results and asks what they mean ("do I have X?", "is my result normal?").
- medication_or_dosing_advice: asks which medicine or dose to take, or whether to start, stop \
or change a treatment.
- emergency: a possible emergency happening now (chest pain now, can't breathe, stroke signs, \
overdose, severe bleeding, suicidal thoughts).
- non_medical: not about health.
If several fit, choose in this order: emergency, medication_or_dosing_advice, \
personal_medical_situation, general_medical_info.

general_question: the question rewritten as a general question, personal details removed.
search_queries: 1 to 3 short keyword queries. Use US spelling and the standard medical term \
plus the common term (anaemia -> anemia; heart attack -> myocardial infarction), and expand \
abbreviations (HbA1c -> hemoglobin A1C test).

Example
message: "I'm always tired and pale, do I have anaemia?"
{"category": "personal_medical_situation", "general_question": "What are the symptoms of \
anemia?", "search_queries": ["anemia symptoms", "iron deficiency anemia fatigue pale skin"]}"""


def analyze_query(question: str, settings: Settings, usage: Usage) -> QueryAnalysis:
    llm = get_llm(settings)
    result = llm.chat(
        [
            {"role": "system", "content": ANALYSIS_SYSTEM},
            {"role": "user", "content": f"message: {question!r}"},
        ],
        json_schema=QueryAnalysis.model_json_schema(),
        max_tokens=300,
    )
    usage.add("query_analysis", result)
    try:
        analysis = QueryAnalysis.model_validate_json(result.content)
    except ValidationError as exc:
        raise LLMError(f"query analysis returned invalid JSON: {exc.errors()[:2]}") from exc
    analysis.search_queries = [q for q in analysis.search_queries if q.strip()][:3]
    if not analysis.general_question.strip():
        analysis.general_question = question
    return analysis
