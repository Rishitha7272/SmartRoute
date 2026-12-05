import re

MATH_WORDS = ("how many", "how much", "total", "cost", "each", "per ", "left",
              "remain", "altogether", "average", "twice", "half")
# an option list after the question: "A. ...", "(A) ...", or a printed list/dict of choices
OPTIONS = re.compile(r"\n\s*(\[|\{|\(?[A-Da-d][.):]\s)")


def choose_tier(prompt: str) -> str:
    p = prompt.lower()
    if "def " in p or "```" in p or "function" in p:
        return "large"
    if OPTIONS.search(prompt):  # multiple-choice shape: not a plain math word problem
        return "large"
    if re.search(r"\d", p) and any(w in p for w in MATH_WORDS):
        return "small"
    return "large"  # unknown means large