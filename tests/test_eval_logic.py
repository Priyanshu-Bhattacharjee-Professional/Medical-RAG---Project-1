"""Evaluation helpers: ranking, hard-set loading and the CI quality gate (no database needed)."""

import yaml

from medrag.eval.retrieval_eval import PRODUCTION_CONFIG, _doc_rank, check_gate, load_hard_set


def test_doc_rank_counts_distinct_documents():
    keys = ["mplus:a", "mplus:a", "mplus:b", "mplus:c"]
    assert _doc_rank(keys, {"mplus:b"}) == 2
    assert _doc_rank(keys, {"mplus:c", "mplus:b"}) == 2  # first gold doc wins
    assert _doc_rank(keys, {"mplus:z"}) is None


def test_hard_set_is_valid():
    queries = load_hard_set("evals/hard_questions.yaml")
    assert len(queries) >= 40
    assert {q.group for q in queries} == {"abbreviation", "lay", "british", "misspelling"}
    assert all(q.gold_keys and all(k.startswith("mplus:") for k in q.gold_keys) for q in queries)


def _report(hit5: float, mrr: float) -> dict:
    return {"medquad": {"configs": {PRODUCTION_CONFIG: {"hit@5": hit5, "mrr@10": mrr}}}}


def test_gate_passes_and_fails(tmp_path):
    gate = tmp_path / "gate.yaml"
    gate.write_text(yaml.safe_dump({"medquad": {"hit@5": 0.9, "mrr@10": 0.8}}))
    assert check_gate(_report(0.95, 0.85), gate) == []
    failures = check_gate(_report(0.85, 0.85), gate)
    assert len(failures) == 1 and "hit@5" in failures[0]


def test_gate_flags_missing_set(tmp_path):
    gate = tmp_path / "gate.yaml"
    gate.write_text(yaml.safe_dump({"hard": {"hit@5": 0.5}}))
    assert check_gate(_report(1.0, 1.0), gate) == ["hard: not evaluated"]
