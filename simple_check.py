import re
import sys

import requests

sys.path.insert(0, ".")
import router

URL = "http://localhost:3000/chat"

ARITH = [
    ("what is 40% of 150", 60), ("what's 5 times 3", 15), ("what is 17 times 23", 391),
    ("what is 15% of 240", 36), ("what is 1234 plus 5678", 6912), ("what is 144 divided by 12", 12),
    ("what is 250 minus 87", 163), ("what is 12.5% of 80", 10), ("what is 45 times 12", 540),
    ("what is 1000 divided by 8", 125), ("what is 9 times 9", 81), ("what is 25% of 200", 50),
    ("what is 999 plus 1", 1000), ("what is 7 times 8", 56), ("what is 20% of 90", 18),
    ("what is 365 minus 65", 300), ("what is 13 times 14", 182), ("what is 2 plus 2", 4),
    ("what is 72 divided by 9", 8), ("what is 33% of 300", 99),
]

GK = [
    ("what is the capital of France", ["paris"]), ("what is the capital of Germany", ["berlin"]),
    ("what is the capital of Japan", ["tokyo"]), ("what is the capital of Australia", ["canberra"]),
    ("what is the capital of Canada", ["ottawa"]), ("what is the capital of Brazil", ["brasilia", "brasília"]),
    ("what is the capital of Egypt", ["cairo"]), ("what is the capital of Italy", ["rome"]),
    ("what is the capital of Spain", ["madrid"]), ("what is the capital of Kenya", ["nairobi"]),
    ("what is the capital of Turkey", ["ankara"]), ("what is the capital of Switzerland", ["bern"]),
    ("what is the capital of New Zealand", ["wellington"]), ("what is the capital of Nigeria", ["abuja"]),
    ("what is the capital of Pakistan", ["islamabad"]),
    ("what is the currency of Japan", ["yen"]), ("what is the currency of India", ["rupee"]),
    ("what is the currency of the United Kingdom", ["pound"]),
    ("who wrote Romeo and Juliet", ["shakespeare"]), ("who painted the Mona Lisa", ["leonardo", "da vinci"]),
    ("who discovered penicillin", ["fleming"]), ("who invented the telephone", ["bell"]),
    ("who wrote Hamlet", ["shakespeare"]),
    ("what is the chemical symbol for gold", ["au"]), ("what is the chemical symbol for sodium", ["na"]),
    ("what is the chemical symbol for iron", ["fe"]), ("what is the chemical symbol for water", ["h2o", "h₂o"]),
    ("what is the largest planet", ["jupiter"]), ("which planet is closest to the sun", ["mercury"]),
    ("what is the largest ocean", ["pacific"]), ("how many days are in a week", ["7", "seven"]),
    ("how many months are in a year", ["12", "twelve"]), ("how many continents are there", ["7", "seven"]),
    ("how many days are in a leap year", ["366"]), ("how many sides does a hexagon have", ["6", "six"]),
    ("how many letters are in the English alphabet", ["26", "twenty-six", "twenty six"]),
]


def ask(q):
    r = requests.post(URL, json={"prompt": q, "tier": "small"}, timeout=300)
    return r.json()["answer"]


def last_number(text):
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return float(nums[-1].replace(",", "")) if nums else None


def gk_ok(answer, accepted):
    a = answer.lower()
    return any(re.search(r"(?<!\w)" + re.escape(x) + r"(?!\w)", a) for x in accepted)


def run(name, items, check):
    ok = routed = 0
    print(f"\n{name}")
    for q, truth in items:
        tier = router.choose_tier(q)
        routed += tier == "small"
        ans = ask(q)
        good = check(ans, truth)
        ok += good
        if not good or tier != "small":
            print(f"  {'ok   ' if good else 'WRONG'} routed={tier:5} {q!r} -> {ans[:70]!r}")
    print(f"  routed to small: {routed}/{len(items)}   small model correct: {ok}/{len(items)}")


run("ARITHMETIC", ARITH, lambda a, t: (last_number(a) is not None and abs(last_number(a) - t) < 1e-6))
run("GENERAL KNOWLEDGE", GK, gk_ok)
