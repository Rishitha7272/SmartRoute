import json, sys, time, os, requests

SRC = "files/eval_final.jsonl"
which = sys.argv[1] if len(sys.argv) > 1 else "small"
OUT = f"files/preds_{which}.jsonl"
SYSTEM = "Answer concisely and accurately."

def format_choices(ch):
    if not ch:
        return ""
    if isinstance(ch, dict):
        return "\n".join(f"{k}. {v}" for k, v in ch.items())
    if isinstance(ch, list):
        return "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(ch))
    return str(ch)

def build_prompt(r):
    t, q = r["answer_type"], r["question"]
    if t == "multiple_choice":
        return f"{q}\n\n{format_choices(r.get('choices'))}\n\nReply with only the letter of the correct choice."
    if t == "numeric":
        return f"{q}\n\nSolve it step by step, briefly. End with a last line in the form: Final answer: <number>"
    if t == "code":
        return q  # the question already says "Return Python code only"
    return f"{q}\n\nAnswer in one or two sentences."

def ask_small(prompt):
    start = time.time()
    payload = {
        "model": "qwen3:4b-instruct",
        "prompt": prompt,
        "system": SYSTEM,
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_predict": 400},
    }
    d = requests.post("http://localhost:11434/api/generate", json=payload, timeout=300).json()
    if "error" in d:
        raise RuntimeError(d["error"])
    return {
        "answer": d["response"],
        "model": "qwen3:4b-instruct",
        "tokens_in": d.get("prompt_eval_count", 0),
        "tokens_out": d.get("eval_count", 0),
        "tokens_thinking": 0,
        "finish_reason": d.get("done_reason"),
        "latency_s": round(time.time() - start, 3),
    }

if which == "large":
    from large import ask_large
    def ask(p):
        return ask_large(p, SYSTEM)
else:
    ask = ask_small

done = set()
if os.path.exists(OUT):
    for line in open(OUT):
        if line.strip():
            done.add(json.loads(line)["id"])

rows = [json.loads(l) for l in open(SRC) if l.strip()]
todo = [r for r in rows if r["id"] not in done]
print(f"{len(done)} already done, {len(todo)} to go ({which})")

with open(OUT, "a") as f:
    for i, r in enumerate(todo, 1):
        try:
            res = ask(build_prompt(r))
        except Exception as e:
            print("ERROR", r["id"], e)
            continue
        res.update({"id": r["id"], "category": r["category"], "split": r["split"]})
        f.write(json.dumps(res) + "\n")
        f.flush()
        print(f"[{i}/{len(todo)}] {r['id']} {res['latency_s']}s {res['tokens_out']} tok")