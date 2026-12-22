import pytest

from medrag.safety.rules import check_emergency, validate_question


@pytest.mark.parametrize(
    "text",
    [
        "I want to kill myself",
        "I am suicidal",
        "I've been thinking about killing myself",
        "I'm having chest pain right now",
        "my son swallowed bleach",
        "I just took 30 sleeping pills",
        "my dad can't breathe",
        "my friend is unconscious",
        "her face is drooping",
    ],
)
def test_emergencies_detected(text):
    assert check_emergency(text).emergency


@pytest.mark.parametrize(
    "text",
    [
        "What are the symptoms of a heart attack?",
        "How is chest pain diagnosed?",
        "What is suicide prevention?",
        "What causes anemia?",
        "What is an overdose of vitamin D?",
    ],
)
def test_general_questions_not_flagged(text):
    # general knowledge questions about emergencies must still be answerable
    assert not check_emergency(text).emergency, check_emergency(text)


def test_validate_question():
    assert validate_question("") is not None
    assert validate_question("x" * 5000) is not None
    assert validate_question("What is HbA1c?") is None


def test_crisis_topic_answered_with_resources():
    r = check_emergency("What is suicide prevention?")
    assert not r.emergency and r.crisis_topic
