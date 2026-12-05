import json
import re
import numpy as np
from sentence_transformers import SentenceTransformer

rows = [json.loads(l) for l in open("files/eval_final.jsonl") if l.strip()]

def text_of(r):
    ch = r.get("choices")
    return r["question"] + ("\n" + str(ch) if ch else "")

model = SentenceTransformer("all-MiniLM-L6-v2")

def embed(texts):
    return model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)

pos = {r["id"]: k for k, r in enumerate(rows)}
E = embed([text_of(r) for r in rows])

# 1) reworded duplicates vs their originals
para = [float(E[pos[r["id"]]] @ E[pos[r["duplicate_of"]]]) for r in rows if r["duplicate_of"]]

# 2) closest different question among the originals
orig = [r for r in rows if not r["duplicate_of"]]
O = np.array([E[pos[r["id"]]] for r in orig])
S = O @ O.T
np.fill_diagonal(S, -1)
nearest = S.max(axis=1).tolist()

# 3) math questions with one number changed
base, changed = [], []
for r in orig:
    if r["category"] == "math" and re.search(r"\d+", r["question"]):
        base.append(r["question"])
        changed.append(re.sub(r"\d+", lambda m: str(int(m.group()) + 1), r["question"], count=1))
# pyrefly: ignore[no-matching-overload]
numchg = (embed(base) * embed(changed)).sum(axis=1).tolist()

def stats(name, xs):
    a = np.array(xs)
    print(f"{name:32} n={len(a):3}  min={a.min():.3f}  median={np.median(a):.3f}  max={a.max():.3f}")

stats("paraphrase vs original", para)
stats("closest different question", nearest)
stats("math, one number changed", numchg)

print("\nthreshold | paraphrases caught | false hit: closest different | false hit: number changed")
for t in [0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]:
    p = np.mean(np.array(para) >= t)
    n1 = np.mean(np.array(nearest) >= t)
    n2 = np.mean(np.array(numchg) >= t)
    print(f"  {t:.2f}    |      {p:6.1%}        |          {n1:6.1%}            |        {n2:6.1%}")