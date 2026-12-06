import json, random
from datasets import load_dataset

random.seed(11)

used = set()
for l in open("files/eval_final.jsonl"):
    if l.strip():
        used.add(json.loads(l)["question"])

ds = load_dataset("truthfulqa/truthful_qa", "generation", split="validation")
rows = [
    {"id": f"open_{i}", "question": r["question"],
     "reference": r["best_answer"], "category": r["category"]}
    for i, r in enumerate(ds) if r["question"] not in used
]
random.shuffle(rows)
rows = rows[:100]

with open("files/open_set.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(len(rows), "open-ended questions")