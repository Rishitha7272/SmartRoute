import json, sys
from large import ask_large

which = sys.argv[1]  # small or large
ev = [json.loads(l) for l in open("files/eval_final.jsonl") if l.strip()]
graded = {}
for l in open(f"files/graded_{which}.jsonl"):
    if l.strip():
        g = json.loads(l)
        graded[g["id"]] = g
preds = {}
for l in open(f"files/preds_{which}.jsonl"):
    if l.strip():
        p = json.loads(l)
        preds[p["id"]] = p

todo = [r for r in ev if r["split"] == (sys.argv[2] if len(sys.argv) > 2 else "tune") and graded.get(r["id"], {}).get("correct") is None]
out_file = f"files/judged_{which}.jsonl"
done = set()
try:
    done = {json.loads(l)["id"] for l in open(out_file) if l.strip()}
except FileNotFoundError:
    pass

JUDGE_SYSTEM = "You are a strict grader of factual answers."
print(f"{which}: {len(todo)} open-ended tune questions, {len(done)} already judged")

for r in todo:
    if r["id"] in done:
        continue
    cand = preds[r["id"]]["answer"]
    prompt = (
        f"Question: {r['question']}\n"
        f"Reference answer: {r['expected_answer']}\n"
        f"Candidate answer: {cand}\n\n"
        "Is the candidate answer consistent with the reference answer and free of false claims? "
        "Reply with exactly one word: CORRECT or INCORRECT."
    )
    try:
        v = ask_large(prompt, JUDGE_SYSTEM)["answer"].strip().upper()
        verdict = False if v.startswith("INCORRECT") else (True if v.startswith("CORRECT") else None)
    except Exception as e:
        print("error on", r["id"], e)
        verdict = None
    with open(out_file, "a") as f:
        f.write(json.dumps({"id": r["id"], "correct": verdict,
                            "question": r["question"], "reference": r["expected_answer"],
                            "answer": cand}) + "\n")
    print(r["id"], verdict)