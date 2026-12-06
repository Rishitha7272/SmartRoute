import json, random, re, sys
import numpy as np
import requests
from datasets import load_dataset

N_MMLU = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
N_GSM = int(sys.argv[2]) if len(sys.argv) > 2 else 500
OUT = "files/train2.jsonl"
OLLAMA = "http://localhost:11434/api/generate"
SYSTEM = "Answer concisely and accurately."
letters = "ABCD"


def read(path):
    return [json.loads(l) for l in open(path) if l.strip()]


banned = {r["question"].strip() for r in read("files/eval_final.jsonl")}
banned |= {r["question"].strip() for r in read("files/train_labels.jsonl")}


def ask_small(prompt):
    d = requests.post(OLLAMA, json={
        "model": "qwen3:4b-instruct", "prompt": prompt, "system": SYSTEM, "stream": False,
        "think": False, "logprobs": True, "top_logprobs": 2,
        "options": {"temperature": 0, "num_predict": 400}}, timeout=300).json()
    if "error" in d:
        raise RuntimeError(d["error"])
    return d["response"], d.get("done_reason"), [t["logprob"] for t in d.get("logprobs") or []]


def grade_mcq(ans, gold):
    a = ans.strip()
    m = re.match(r"^\(?([ABCD])\b", a)
    if m:
        return m.group(1) == gold
    last = a.splitlines()[-1].strip() if a else ""
    m = re.fullmatch(r"\(?([ABCD])\)?[.)]?", last)
    return bool(m) and m.group(1) == gold


def last_number(text):
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", ""))
    except ValueError:
        return None


done = set()
try:
    done = {r["id"] for r in read(OUT)}
except FileNotFoundError:
    pass

rng = random.Random(7)
mmlu = load_dataset("cais/mmlu", "all", split="test")
gsm = load_dataset("openai/gsm8k", "main", split="train")
mq, gq = mmlu["question"], gsm["question"]
m_idx = [i for i in range(len(mq)) if mq[i].strip() not in banned]
g_idx = [i for i in range(len(gq)) if gq[i].strip() not in banned]
rng.shuffle(m_idx)
rng.shuffle(g_idx)
jobs = [("mmlu", i) for i in m_idx[:N_MMLU]] + [("gsm8k", i) for i in g_idx[:N_GSM]]
rng.shuffle(jobs)  # mix sources so a partial run is still balanced
print(f"{len(jobs)} questions, {len(done)} already done")

for k, (src, i) in enumerate(jobs, 1):
    rid = f"{src}_t_{i}"
    if rid in done:
        continue
    if src == "mmlu":
        r = mmlu[i]
        gold = letters[r["answer"]]
        prompt = (r["question"] + "\n"
                  + "\n".join(f"{letters[j]}. {c}" for j, c in enumerate(r["choices"]))
                  + "\nReply with only the letter of the correct choice.")
        ans, fin, lps = ask_small(prompt)
        ok = grade_mcq(ans, gold)
        rec = {"id": rid, "source": src, "subject": r["subject"],
               "question": r["question"], "choices": list(r["choices"])}
    else:
        r = gsm[i]
        gold = float(r["answer"].split("####")[-1].strip().replace(",", ""))
        prompt = r["question"] + "\nSolve it step by step, briefly. End with a last line in the form: Final answer: <number>"
        ans, fin, lps = ask_small(prompt)
        pred = last_number(ans)
        ok = pred is not None and abs(pred - gold) < 1e-6
        rec = {"id": rid, "source": src, "subject": "gsm8k",
               "question": r["question"], "choices": None}
    if not lps:
        continue
    a = np.array(lps)
    rec.update({"small_correct": bool(ok), "finish_reason": fin,
                "first_lp": float(a[0]), "mean_lp": float(a.mean()), "min_lp": float(a.min()),
                "last10_lp": float(a[-10:].mean()), "n_tokens": len(a)})
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(k, len(jobs), rid, ok)

rows = read(OUT)
for s in ("mmlu", "gsm8k"):
    x = [r for r in rows if r["source"] == s]
    if x:
        print(f"{s}: {len(x)} questions, small correct {sum(r['small_correct'] for r in x)/len(x):.1%}")