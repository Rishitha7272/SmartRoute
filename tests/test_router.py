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
