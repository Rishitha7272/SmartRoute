import pytest

import router

MATH = "A shop sells 12 pencils at 5 rupees each. What is the total cost?"


@pytest.mark.parametrize("prompt", [
    "Why is the sky blue?",
    "Tell me a joke",
    "Summarize the plot of Hamlet in two sentences.",
    "Who won the World Cup in 1998?",   # has a number but is not a math problem
])
def test_general_questions_go_to_large(prompt):
    assert router.choose_tier(prompt) == "large"


def test_math_word_problem_goes_to_small():
    assert router.choose_tier(MATH) == "small"


@pytest.mark.parametrize("prompt", [
    "def add(a, b):\n    return a + b\n\nExplain what this does.",
    "```python\nprint(1)\n```\nWhat does this print?",
    "Write a function that reverses a string.",
])
def test_code_goes_to_large(prompt):
    assert router.choose_tier(prompt) == "large"


@pytest.mark.parametrize("prompt", [
    "Which of these is a prime number?\nA. 4\nB. 6\nC. 7\nD. 9",
    "Pick the right total cost for 3 items at 4 each.\nA. 7\nB. 12",
    "Which is the capital of France?\n['Paris', 'Rome', 'Madrid']",
])
def test_multiple_choice_goes_to_large_even_with_numbers(prompt):
    assert router.choose_tier(prompt) == "large"


@pytest.mark.parametrize("prompt", [
    "what is the 40% of 150", "what's 5 times 3", "What is 17 times 23?", "what is 15% of 240",
    "calculate 144 divided by 12", "what is 7 + 8", "what is the square root of 144",
])
def test_simple_arithmetic_goes_to_small(prompt):
    assert router.choose_tier(prompt) == "small"


@pytest.mark.parametrize("prompt", [
    "what is the capital of France?", "Which planet is closest to the Sun?", "Who wrote Hamlet?",
    "How many days are in a week?", "What is the chemical symbol for gold?", "What is the currency of Japan?",
])
def test_basic_general_knowledge_goes_to_small(prompt):
    assert router.choose_tier(prompt) == "small"


@pytest.mark.parametrize("prompt", [
    "Why is the sky blue?", "Who is the current president of France?", "What is the meaning of life?",
    "What happens if you swallow gum?", "Explain the French Revolution",
    "What is the capital of France?\nA. Paris\nB. Rome",     # multiple choice keeps the old decision
    "What is 15 plus 20\nA. 35\nB. 30",
    "def add(a, b): return a + b",
])
def test_everything_else_still_goes_to_large(prompt):
    assert router.choose_tier(prompt) == "large"


@pytest.fixture(autouse=True)
def _balanced_mode_by_default(monkeypatch):
    monkeypatch.setenv("ROUTER_MODE", "balanced")


@pytest.mark.parametrize("prompt", [
    "what is artificial intelligence", "heart beat of a human", "what is machine learning",
    "who is Albert Einstein", "define photosynthesis", "what is the speed of light",
])
def test_saver_mode_sends_short_lookups_to_small(prompt):
    assert router.choose_tier(prompt, mode="saver") == "small"


@pytest.mark.parametrize("prompt", [
    "Why is the sky blue?", "Explain how a car engine works", "write a poem about rain",
    "Who won the World Cup in 1998?", "What happens if you swallow gum?", "What is the latest iPhone?",
    "What is the difference between a virus and a bacteria in simple words",
    "What is AI?\nA. software\nB. a car",
    "def add(a, b): return a + b",
])
def test_saver_mode_keeps_risky_or_long_prompts_on_large(prompt):
    assert router.choose_tier(prompt, mode="saver") == "large"


def test_balanced_mode_does_not_use_the_saver_rule():
    assert router.choose_tier("what is artificial intelligence", mode="balanced") == "large"
