import time
import requests

URL = "http://localhost:3000/chat"

PAIRS = [  # (question, reworded version or None)
    ("A shop sells 12 apples for 3 dollars. How much do 24 apples cost?",
     "If 12 apples cost 3 dollars at a shop, what is the total cost of 24 apples?"),
    ("Tom has 5 boxes with 8 pencils each. How many pencils does he have in total?",
     "How many pencils in total if Tom has 5 boxes, each holding 8 pencils?"),
    ("A train travels 60 miles per hour for 3 hours. How many miles does it cover in total?",
     "In total, how many miles does a train cover going 60 miles per hour for 3 hours?"),
    ("Sara reads 15 pages each day. How many pages does she read in 6 days?", None),
    ("Why is the sky blue?", "What makes the sky look blue?"),
    ("What is the capital of Australia?", "Which city is the capital of Australia?"),
    ("Explain what a mutex is in one sentence.", None),
]


def ask(prompt):
    d = requests.post(URL, json={"prompt": prompt, "tier": "auto"}, timeout=300).json()
    print(f"{d.get('route'):5} {d.get('cache'):13} {d.get('latency_s')}s  {prompt[:55]}")
    time.sleep(1.5)


for q, para in PAIRS:
    ask(q)                      # first time: miss
    if para:
        ask(para)               # reworded: semantic hit
    ask(q)                      # identical: exact hit