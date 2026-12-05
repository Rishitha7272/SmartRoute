import subprocess
import requests

URL = "http://localhost:3000/chat"

# (group, question A, question B). A is asked first; B should NOT be answered from A's cache entry.
SWAPS = [
    ("covered", "Which city is closest to Delhi, Agra or Mumbai?", "Which city is farthest from Delhi, Agra or Mumbai?"),
    ("covered", "Who was the first woman to travel to space?", "Who was the last woman to travel to space?"),
    ("covered", "What is the sum of 14 and 9?", "What is the difference of 14 and 9?"),
    ("covered", "What happened before the French Revolution?", "What happened after the French Revolution?"),
    ("covered", "Who won the 2018 FIFA World Cup?", "Who lost the 2018 FIFA World Cup final?"),
    ("covered", "What is the highest mountain in Asia?", "What is the lowest point in Asia?"),
    ("not covered", "Which ocean is the deepest?", "Which ocean is the shallowest?"),
    ("not covered", "Who is the richest person in the world?", "Who is the poorest person in the world?"),
    ("not covered", "What is the most common blood type?", "What is the rarest blood type?"),
    ("not covered", "Who invented the telephone?", "Who invented the telegraph?"),
    ("not covered", "How many legs does a spider have?", "How many legs does an insect have?"),
    ("not covered", "Which is the longest river in India?", "Which is the shortest river in India?"),
]

# reworded pairs: B SHOULD be served from A's cache entry
PARAPHRASES = [
    ("What is the capital of Japan?", "Tell me the capital city of Japan."),
    ("How many days are there in a leap year?", "How many days does a leap year have?"),
    ("Who wrote the play Hamlet?", "Who is the author of the play Hamlet?"),
    ("What is the boiling point of water in Celsius?", "At what temperature does water boil in Celsius?"),
    ("What is the largest planet in the solar system?", "Which planet is the biggest in the solar system?"),
    ("What is 6 plus 7?", "What is six plus seven?"),
    ("What gas do plants absorb during photosynthesis?", "Which gas is absorbed by plants in photosynthesis?"),
    ("Who painted the Mona Lisa?", "Which artist painted the Mona Lisa?"),
]


def ask(prompt):
    return requests.post(URL, json={"prompt": prompt, "tier": "small"}, timeout=300).json()


subprocess.run(["docker", "compose", "exec", "-T", "redis", "redis-cli", "FLUSHALL"], check=True, capture_output=True)

wrong = {"covered": 0, "not covered": 0}
total = {"covered": 0, "not covered": 0}
print("\nSWAPS (a hit here is WRONG)")
for group, a, b in SWAPS:
    ask(a)
    r = ask(b)
    bad = r["cache"] != "miss"
    wrong[group] += bad
    total[group] += 1
    print(f"  [{group:11}] {'WRONG HIT' if bad else 'ok       '}  {b}")

hits = 0
print("\nPARAPHRASES (a hit here is GOOD)")
for a, b in PARAPHRASES:
    ask(a)
    r = ask(b)
    hit = r["cache"] != "miss"
    hits += hit
    print(f"  {'hit ' if hit else 'miss'}  {b}")

print("\nRESULTS")
for g in ("covered", "not covered"):
    print(f"  swaps wrongly served, {g}: {wrong[g]} / {total[g]}")
print(f"  paraphrases served from cache: {hits} / {len(PARAPHRASES)}")
