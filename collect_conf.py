import json
import numpy as np
import requests
from sklearn.metrics import roc_auc_score

IN, OUT = "files/train_labels.jsonl", "files/train_conf.jsonl"
OLLAMA = "http://localhost:11434/api/generate"
SYSTEM = "Answer concisely and accurately."
letters = "ABCD"


def prompt_of(r):
    if r["choices"]:
        return (r["question"] + "\n"
                + "\n".join(f"{letters[j]}. {c}" for j, c in enumerate(r["choices"]))
                + "\nReply with only the letter of the correct choice.")
    return r["question"] + "\nSolve it step by step, briefly. End with a last line in the form: Final answer: <number>"


def ask(prompt):
    d = requests.post(OLLAMA, json={
        "model": "qwen3:4b-instruct", "prompt": prompt, "system": SYSTEM, "stream": False,
        "think": False, "logprobs": True, "top_logprobs": 2,
        "options": {"temperature": 0, "num_predict": 400}}, timeout=300).json()
    if "error" in d:
        raise RuntimeError(d["error"])
    return [t["logprob"] for t in d.get("logprobs") or []]


rows = [json.loads(l) for l in open(IN) if l.strip()]
done = set()
try:
    done = {json.loads(l)["id"] for l in open(OUT) if l.strip()}
except FileNotFoundError:
    pass

for k, r in enumerate(rows, 1):
    if r["id"] in done:
        continue
    lps = ask(prompt_of(r))
    if not lps:
        print("no logprobs for", r["id"])
        continue
    a = np.array(lps)
    rec = {"id": r["id"], "first_lp": float(a[0]), "mean_lp": float(a.mean()),
           "min_lp": float(a.min()), "last10_lp": float(a[-10:].mean()), "n_tokens": len(a)}
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(k, len(rows), r["id"])

conf = {}
for l in open(OUT):
    if l.strip():
        c = json.loads(l)
        conf[c["id"]] = c
rows = [r for r in rows if r["id"] in conf]
y = np.array([r["small_correct"] for r in rows], dtype=int)
src = np.array([r["source"] for r in rows])
print(f"\n{len(rows)} questions. AUC of each confidence signal (0.5 = useless; below 0.5 means the reverse relation)")
print(f"{'signal':12} {'all':>6} {'mmlu':>6} {'gsm8k':>6}")
for name in ("first_lp", "mean_lp", "min_lp", "last10_lp", "n_tokens"):
    x = np.array([conf[r["id"]][name] for r in rows])
    out = [roc_auc_score(y, x)]
    for s in ("mmlu", "gsm8k"):
        m = src == s
        out.append(roc_auc_score(y[m], x[m]))
    print(f"{name:12} {out[0]:6.3f} {out[1]:6.3f} {out[2]:6.3f}")