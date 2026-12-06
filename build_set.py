import json, random
from datasets import load_dataset

random.seed(7)
rows = []

arc = [r for r in load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
       if r["answerKey"] in "ABCD" and len(r["choices"]["label"]) == 4]
for r in random.sample(arc, 350):
    opts = "\n".join(f"{l}. {t}" for l, t in zip(r["choices"]["label"], r["choices"]["text"]))
    rows.append({"category": "school_science_mcq",
                 "prompt": f"{r['question']}\n{opts}\nAnswer with the letter only.",
                 "answer": r["answerKey"]})

gsm = list(load_dataset("openai/gsm8k", "main", split="test"))
for r in random.sample(gsm, 300):
    rows.append({"category": "word_problem",
                 "prompt": r["question"],
                 "answer": r["answer"].split("####")[-1].strip().replace(",", "")})

mm = list(load_dataset("cais/mmlu", "elementary_mathematics", split="test"))
for r in random.sample(mm, 150):
    opts = "\n".join(f"{'ABCD'[i]}. {c}" for i, c in enumerate(r["choices"]))
    rows.append({"category": "elementary_math_mcq",
                 "prompt": f"{r['question']}\n{opts}\nAnswer with the letter only.",
                 "answer": "ABCD"[r["answer"]]})

random.shuffle(rows)
for i, r in enumerate(rows):
    r["id"] = i
    r["split"] = "dev" if i % 10 < 6 else "test"

with open("files/small_set.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(len(rows), "questions")
