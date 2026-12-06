import json, random, re, sys
import requests
from datasets import load_dataset

N_MMLU = int(sys.argv[1]) if len(sys.argv) > 1 else 300
N_GSM = int(sys.argv[2]) if len(sys.argv) > 2 else 150
OUT = "files/train_labels.jsonl"
OLLAMA = "http://localhost:11434/api/generate"
SYSTEM = "Answer concisely and accurately."

banned = {json.loads(l)["question"].strip() for l in open("files/eval_final.jsonl") if l.strip()}


def ask_small(prompt):
    d = requests.post(OLLAMA, json={
        "model": "qwen3:4b-instruct", "prompt": prompt, "system": SYSTEM, "stream": False,
        "think": False, "options": {"temperature": 0, "num_predict": 400}}, timeout=300).json()
    if "error" in d:
        raise RuntimeError(d["error"])
    return d["response"], d.get("done_reason")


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
    done = {json.loads(l)["id"] for l in open(OUT) if l.strip()}
except FileNotFoundError:
    pass

rng = random.Random(42)
mmlu = load_dataset("cais/mmlu", "all", split="test")
gsm = load_dataset("openai/gsm8k", "main", split="train")
mq, gq = mmlu["question"], gsm["question"]
m_idx = [i for i in range(len(mq)) if mq[i].strip() not in banned]
g_idx = [i for i in range(len(gq)) if gq[i].strip() not in banned]
rng.shuffle(m_idx)
rng.shuffle(g_idx)
jobs = [("mmlu", i) for i in m_idx[:N_MMLU]] + [("gsm8k", i) for i in g_idx[:N_GSM]]
print(f"{len(jobs)} questions, {len(done)} already done")

letters = "ABCD"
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
        ans, fin = ask_small(prompt)
        ok = grade_mcq(ans, gold)
        rec = {"id": rid, "source": src, "subject": r["subject"],
               "question": r["question"], "choices": list(r["choices"])}
    else:
        r = gsm[i]
        gold = float(r["answer"].split("####")[-1].strip().replace(",", ""))
        prompt = r["question"] + "\nSolve it step by step, briefly. End with a last line in the form: Final answer: <number>"
        ans, fin = ask_small(prompt)
        pred = last_number(ans)
        ok = pred is not None and abs(pred - gold) < 1e-6
        rec = {"id": rid, "source": src, "subject": "gsm8k",
               "question": r["question"], "choices": None}
    rec.update({"small_correct": bool(ok), "finish_reason": fin})
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(k, len(jobs), rid, ok)

rows = [json.loads(l) for l in open(OUT) if l.strip()]
for s in ("mmlu", "gsm8k"):
    x = [r for r in rows if r["source"] == s]
    if x:
        print(f"{s}: {len(x)} questions, small model correct {sum(r['small_correct'] for r in x)/len(x):.1%}")