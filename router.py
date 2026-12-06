import re

MATH_WORDS = ("how many", "how much", "total", "cost", "each", "per ", "left",
              "remain", "altogether", "average", "twice", "half")
# an option list after the question: "A. ...", "(A) ...", or a printed list/dict of choices
OPTIONS = re.compile(r"\n\s*(\[|\{|\(?[A-Da-d][.):]\s)")



def _base_choose_tier(prompt: str) -> str:
    p = prompt.lower()
    if "def " in p or "```" in p or "function" in p:
        return "large"
    if OPTIONS.search(prompt):  # multiple-choice shape: not a plain math word problem
        return "large"
    if re.search(r"\d", p) and any(w in p for w in MATH_WORDS):
        return "small"
    return "large"  # unknown means large

# ---------------------------------------------------------------------------
# Very simple questions (plain arithmetic, basic general knowledge) go to the
# small local model. Multi-line, code-like or unrecognized prompts keep the
# original decision.
# ---------------------------------------------------------------------------
import re as _re

_NUMTOK = _re.compile(r"^\d[\d,]*(?:\.\d+)?%?$")
_SYMBOLS = {"+", "-", "*", "/", "x", "×", "÷", "^", "=", "(", ")", "%"}
_OPERATOR_WORDS = {"of", "percent", "times", "multiplied", "plus", "minus", "divided", "over", "squared",
                   "cubed", "root", "sqrt", "add", "subtract", "sum", "product", "power", "difference"}
_GLUE_WORDS = {"by", "and", "to", "the", "from", "square", "between"}
_FILLER = _re.compile(r"^(what is|what's|what’s|whats|how much is|calculate|compute|solve|find|evaluate|tell me)\s+")

_GK_START = _re.compile(r"^(what is|what's|what’s|what are|which|who|where|when|name|how many)\b")
_GK_TOPIC = _re.compile(r"\b(capital|currency|chemical symbol|symbol for|official languages?|continents?|planets?|"
                        r"largest|smallest|biggest|highest|closest|nearest|wrote|written|painted|invented|"
                        r"discovered|founded|national (?:animal|bird|flower)|days|months|weeks|hours|minutes|"
                        r"seconds|sides|legs|letters)\b")
_GK_BLOCK = _re.compile(r"\b(why|explain|describe|compare|difference|opinion|best|worst|should|would|could|think|"
                        r"meaning|current|currently|now|today|latest|recent|really|truth|myth|true|false|"
                        r"happens?|cause[sd]?|first)\b|\bhow\b(?!\s+many)")


def _is_plain(prompt):
    return "\n" not in prompt and len(prompt) <= 120 and "def " not in prompt and "```" not in prompt


def _is_simple_arithmetic(prompt):
    if not _is_plain(prompt):
        return False
    t = prompt.lower().strip().rstrip("?.! ")
    t = _FILLER.sub("", t)
    t = _re.sub(r"([+\-*/×÷^=()])", r" \1 ", t)
    tokens = t.split()
    if not tokens or len(tokens) > 14:
        return False
    has_num = has_op = False
    for tok in tokens:
        if _NUMTOK.match(tok):
            has_num = True
        elif tok in _SYMBOLS or tok in _OPERATOR_WORDS:
            has_op = True
        elif tok not in _GLUE_WORDS:
            return False
    return has_num and has_op


def _is_simple_gk(prompt):
    if not _is_plain(prompt):
        return False
    t = prompt.lower().strip().rstrip("?.! ")
    if len(t.split()) > 10 or _re.search(r"\d", t):
        return False
    return bool(_GK_START.match(t) and _GK_TOPIC.search(t) and not _GK_BLOCK.search(t))


import os as _os

_RISK = _re.compile(
    r"\b(why|how|explain|describe|compare|difference|versus|vs|best|worst|better|should|would|could|think|"
    r"opinion|recommend|true|false|myth|really|truth|happens?|cause[sd]?|reason|"
    r"current|currently|latest|recent|today|now|news|price|weather|score|"
    r"write|draft|essay|story|poem|joke|summari[sz]e|translate|rewrite|plan|code|program|function|script|"
    r"solve|prove|derive|calculate|analy[sz]e|review|list|steps?|examples?|pros|cons|advantages|disadvantages|"
    r"please|help|can you|could you|i want|i need)\b"
)
_YEAR = _re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")


def _is_short_low_risk(prompt):
    # "saver" mode: a short single-line lookup or definition, with no sign of a hard or time-sensitive question
    if not _is_plain(prompt) or len(prompt) > 80:
        return False
    t = prompt.lower().strip().rstrip("?.! ")
    if not t or len(t.split()) > 10:
        return False
    return not (_RISK.search(t) or _YEAR.search(t))

_MCQ_OPTS = _re.compile(r"(?m)^\s*[ABCD][.)]\s+\S")
_MATHY = _re.compile(r"\d|\b(sum|total|product|fraction|percent|equation|solve|area|perimeter|angle|triangle|average|mean|ratio|probability|divided|multiplied)\b", _re.I)

def _is_plain_mcq(prompt):
    return len(_MCQ_OPTS.findall(prompt)) >= 3 and not _MATHY.search(prompt)

def choose_tier(prompt, mode=None):
    mode = (mode or _os.getenv("ROUTER_MODE", "saver")).lower()
    base = _base_choose_tier(prompt)
    if base == "large" and (_is_simple_arithmetic(prompt) or _is_simple_gk(prompt)):
        return "small"
    if base == "large" and mode == "saver" and _is_short_low_risk(prompt):
        return "small"
    if base == "large" and mode == "saver" and _is_plain_mcq(prompt):
        return "small"
    return base
