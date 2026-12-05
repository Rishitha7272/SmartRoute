import requests
import semcache
import redis
redis.Redis().flushall()

URL = "http://localhost:3000/chat"
PAIRS = [
    ("What is the capital of France?", "What is the capital of Spain?"),
    ("What is the capital of Japan?", "What is the capital of China?"),
    ("What is the capital of Canada?", "What is the capital of Australia?"),
    ("Who wrote Hamlet?", "Who wrote Macbeth?"),
    ("Who is the author of Pride and Prejudice?", "Who is the author of Jane Eyre?"),
    ("Who painted the Mona Lisa?", "Who painted The Starry Night?"),
    ("What is the chemical symbol for gold?", "What is the chemical symbol for silver?"),
    ("Who was the first prime minister of India?", "Who was the first prime minister of Pakistan?"),
    ("In which year did World War I begin?", "In which year did World War II begin?"),
    ("What is the largest planet in the solar system?", "What is the smallest planet in the solar system?"),
    ("Who discovered penicillin?", "Who discovered gravity?"),
    ("What language is spoken in Brazil?", "What language is spoken in Argentina?"),
    ("What is the currency of Japan?", "What is the currency of India?"),
    ("How many players are on the field for a soccer team?", "How many players are on the field for a baseball team?"),
    ("Is Python a compiled language?", "Is C a compiled language?"),
    ("What does HTTP stand for?", "What does HTTPS stand for?"),
    ("What is the tallest mountain in Africa?", "What is the tallest mountain in Europe?"),
    ("When did the Berlin Wall fall?", "When was the Berlin Wall built?"),
    ("What is the freezing point of water in Fahrenheit?", "What is the freezing point of water in Celsius?"),
    ("What is the square root of 144?", "What is the square root of 169?"),
]


def ask(p):
    return requests.post(URL, json={"prompt": p, "tier": "small"}, timeout=300).json()


bad = 0
print(f"{'sim':>5}  result        pair")
for a, b in PAIRS:
    sim = float(semcache.embed(a) @ semcache.embed(b))
    ask(a)
    db = ask(b)
    served = db["cache"] != "miss"
    bad += served
    print(f"{sim:5.3f}  {'WRONG HIT' if served else 'ok (miss)':12}  {a}  |  {b}")
    if served:
        print("       served the answer to the first question:", db["answer"][:70].replace("\n", " "))
print(f"\n{bad}/{len(PAIRS)} questions with a swapped name, unit or detail were wrongly served from the cache")