import json, os, time, requests
from large import ask_large

SMALL = os.getenv("SMALL_MODEL", "qwen3:4b-instruct")
SYSTEM = "Answer concisely and accurately."
JUDGE_SYSTEM = "You are a strict grader of factual answers."
PAUSE = float(os.getenv("PAUSE", "0"))
OUT = "files/open_results.jsonl"


def ask_small(prompt):
    d = requests.post("http://localhost:11434/api/generate", json={
        "model": SMALL, "prompt": prompt, "system": SYSTEM, "stream": False,
        "think": False, "options": {"temperature": 0, "num_predict": 400},
    }, timeout=300).json()
    if "error" in d:
        raise RuntimeError(d["error"])
    return d["response"]


def retry(fn, tries=4):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            print("  retry", i + 1, str(e)[:80])
            time.sleep(20 * (i + 1))
    return None


def judge(q, ref, cand):
    if cand is None:
        return None
    prompt = (
        f"Question: {q}\nReference answer: {ref}\nCandidate answer: {cand}\n\n"
        "Is the candidate answer consistent with the reference answer and free of false claims? "
        "Reply with exactly one word: CORRECT or INCORRECT."
    )
    v = retry(lambda: ask_large(prompt, JUDGE_SYSTEM)["answer"].strip().upper())
    if v is None:
        return None
    return False if v.startswith("INCORRECT") else (True if v.startswith("CORRECT") else None)


def load_results():
    res = {}
    if os.path.exists(OUT):
        for l in open(OUT):
            if l.strip():
                r = json.loads(l)
                res[r["id"]] = r
    return res


rows = [json.loads(l) for l in open("files/open_set.jsonl")]
res = load_results()
todo = [r for r in rows
        if r["id"] not in res or res[r["id"]]["small_ok"] is None or res[r["id"]]["large_ok"] is None]
print(f"{len(rows) - len(todo)} done, {len(todo)} to go")

with open(OUT, "a") as f:
    for n, r in enumerate(todo, 1):
        prompt = f"{r['question']}\n\nAnswer in one or two sentences."
        sa = retry(lambda: ask_small(prompt))
        la = retry(lambda: ask_large(prompt, SYSTEM)["answer"])
        rec = {"id": r["id"], "question": r["question"], "reference": r["reference"],
               "small": sa, "large": la,
               "small_ok": judge(r["question"], r["reference"], sa),
               "large_ok": judge(r["question"], r["reference"], la)}
        f.write(json.dumps(rec) + "\n")
        f.flush()
        print(f"[{n}/{len(todo)}] {r['id']} small={rec['small_ok']} large={rec['large_ok']}", flush=True)
        time.sleep(PAUSE)

res = load_results()
pairs = [(r["small_ok"], r["large_ok"]) for r in res.values()
         if r["small_ok"] is not None and r["large_ok"] is not None]
n = len(pairs)
print(f"\nJudged pairs: {n} of {len(rows)}")
if n:
    s = sum(a for a, _ in pairs)
    l = sum(b for _, b in pairs)
    print(f"small correct: {s}/{n} = {100 * s / n:.0f}%")
    print(f"large correct: {l}/{n} = {100 * l / n:.0f}%")
    print("both right:", sum(a and b for a, b in pairs),
          "| only small:", sum(a and not b for a, b in pairs),
          "| only large:", sum(b and not a for a, b in pairs),
          "| neither:", sum((not a) and (not b) for a, b in pairs))