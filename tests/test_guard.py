import importlib
import sys
import types

import pytest


@pytest.fixture(scope="module")
def sem():
    """Import the real semcache.py with the embedding models replaced by dummies (no downloads)."""
    mp = pytest.MonkeyPatch()
    fake = types.ModuleType("sentence_transformers")
    fake.SentenceTransformer = lambda *a, **k: object()
    fake.CrossEncoder = lambda *a, **k: object()
    mp.setitem(sys.modules, "sentence_transformers", fake)
    mp.delitem(sys.modules, "semcache", raising=False)
    module = importlib.import_module("semcache")
    yield module
    sys.modules.pop("semcache", None)
    mp.undo()


# ---------- numbers and names ----------

def test_numbers_extracts_and_sorts(sem):
    assert sem.numbers("3 apples and 12.5 pears") == ["12.5", "3"]


def test_spelled_out_numbers_count_as_digits(sem):
    assert sem.numbers("What is five plus three?") == ["3", "5"]
    assert sem.guard_ok("What is 5 plus 3?", "What is five plus three?")
    assert not sem.guard_ok("What is five plus three?", "What is six plus three?")


def test_the_word_one_is_not_treated_as_a_number(sem):
    assert sem.numbers("Which one is bigger?") == []


def test_sentence_opening_words_are_not_names(sem):
    assert sem.caps("What is gravity? Newton described it.") == set()
    assert sem.caps("Who painted the Mona Lisa?") == {"Mona", "Lisa"}


def test_identical_and_reworded_questions_pass(sem):
    q = "What is the capital of France?"
    assert sem.guard_ok(q, q)
    assert sem.guard_ok(q, "Which city is the capital of France?")


def test_changed_number_blocks(sem):
    assert not sem.guard_ok("A shop sells 12 pencils at 5 rupees each.",
                            "A shop sells 13 pencils at 5 rupees each.")


def test_roman_numeral_swap_blocks(sem):
    assert not sem.guard_ok("Who won World War I?", "Who won World War II?")


def test_unit_swap_blocks(sem):
    assert not sem.guard_ok("What is the freezing point of water in Fahrenheit?",
                            "What is the freezing point of water in Celsius?")


# ---------- opposite words ----------

@pytest.mark.parametrize("a, b", [
    ("Which planet is closest to the Sun?", "Which planet is farthest from the Sun?"),
    ("Who was the first president of the USA?", "Who was the last president of the USA?"),
    ("What is the sum of 12 and 5?", "What is the difference of 12 and 5?"),
    ("At what temperature does water boil?", "At what temperature does water freeze?"),
    ("What happened before the French Revolution?", "What happened after the French Revolution?"),
])
def test_opposite_words_block(sem, a, b):
    assert sem.opposite_words(a, b)
    assert not sem.guard_ok(a, b)


@pytest.mark.parametrize("a, b", [
    ("Which planet is closest to the Sun?", "Which planet is nearest to the Sun?"),   # synonyms
    ("Which planet is closest to the Sun?", "Which planet is near the Sun?"),          # only one side has a marker
    ("Which is more or less expensive?", "Which is less or more expensive?"),         # both sides in both
    ("What is the largest planet?", "Which planet is the biggest?"),                   # same side
])
def test_synonyms_and_reorderings_are_not_blocked(sem, a, b):
    assert not sem.opposite_words(a, b)
