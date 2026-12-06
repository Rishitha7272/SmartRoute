import json
import numpy as np
from router import choose_tier

PRICE_LARGE = (0.30, 2.50)  # Gemini 3.5 Flash-Lite list price, USD per 1M tokens
SPLIT = "test"
B = 5000


def read(path):
    return [json.loads(l) for l in open(path) if l.strip()]


ev = {r["id"]: r for r in read("files/eval_final.jsonl")}


def text_of(r):
    ch = r.get("choices")
    if isinstance(ch, dict):
        s = "\n".join(f"{k}. {v}" for k, v in ch.items())
    elif isinstance(ch, list):
        s = "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(ch))
    else:
        s = str(ch) if ch else ""
    return r["question"] + ("\n" + s if s else "")


def load(which):
    rows = {r["id"]: r for r in read(f"files/graded_{which}.jsonl") if r["split"] == SPLIT}
    preds = {p["id"]: p for p in read(f"files/preds_{which}.jsonl")}
    try:
        for j in read(f"files/judged_{which}.jsonl"):
            if j["correct"] is None or ev[j["id"]]["split"] != SPLIT:
                continue
            base = rows.get(j["id"]) or {**preds[j["id"]], "split": SPLIT}
            rows[j["id"]] = {**base, "correct": j["correct"]}
    except FileNotFoundError:
        pass
    return rows


def cost_large(r):
    return (r["tokens_in"] * PRICE_LARGE[0] + (r["tokens_out"] + r.get("tokens_thinking", 0)) * PRICE_LARGE[1]) / 1e6


S, L = load("small"), load("large")
ids = [i for i in S if i in L and S[i].get("correct") is not None and L[i].get("correct") is not None]
n = len(ids)
print(f"{SPLIT} questions graded for both models: {n}\n")

sc = np.array([S[i]["correct"] for i in ids], dtype=float)
lc = np.array([L[i]["correct"] for i in ids], dtype=float)
cost = np.array([cost_large(L[i]) for i in ids])
cats = np.array([ev[i]["category"] for i in ids])
to_large = np.array([choose_tier(text_of(ev[i])) == "large" for i in ids])
rule = np.where(to_large, lc, sc)
oracle_large = (sc == 0) & (lc == 1)
oracle = np.maximum(sc, lc)
f = to_large.mean()

rng = np.random.default_rng(0)
boot = {k: [] for k in ("small", "large", "random", "rule", "oracle")}
d_rand, d_large = [], []
for _ in range(B):
    idx = rng.integers(0, n, n)
    go = rng.random(n) < f
    rnd = np.where(go, lc[idx], sc[idx]).mean()
    boot["small"].append(sc[idx].mean())
    boot["large"].append(lc[idx].mean())
    boot["random"].append(rnd)
    boot["rule"].append(rule[idx].mean())
    boot["oracle"].append(oracle[idx].mean())
    d_rand.append(rule[idx].mean() - rnd)
    d_large.append(rule[idx].mean() - lc[idx].mean())


def ci(x):
    return np.percentile(x, [2.5, 97.5])


total_large_cost = cost.sum()
rows_out = [
    ("always small", sc.mean(), "small", 0.0, 0.0),
    ("always large", lc.mean(), "large", 1.0, total_large_cost),
    ("random", (1 - f) * sc.mean() + f * lc.mean(), "random", f, f * total_large_cost),
    ("RULE ROUTER", rule.mean(), "rule", f, cost[to_large].sum()),
    ("oracle", oracle.mean(), "oracle", oracle_large.mean(), cost[oracle_large].sum()),
]
print(f"{'method':14} {'accuracy':>8}  {'95% CI':>15}  {'sent to large':>13}  {'cost $ (est.)':>13}")
for name, acc, key, frac, c in rows_out:
    lo, hi = ci(boot[key])
    print(f"{name:14} {acc:8.1%}  [{lo:5.1%}, {hi:5.1%}]  {frac:13.0%}  {c:13.5f}")

rc = cost[to_large].sum()
print(f"\nRule router cost vs always-large: {rc / total_large_cost - 1:+.0%}")
lo, hi = ci(d_rand)
print(f"Rule router minus random (same load): {rule.mean() - ((1 - f) * sc.mean() + f * lc.mean()):+.1%}  95% CI [{lo:+.1%}, {hi:+.1%}]")
lo, hi = ci(d_large)
print(f"Rule router minus always-large:       {rule.mean() - lc.mean():+.1%}  95% CI [{lo:+.1%}, {hi:+.1%}]")

print("\nPer category (accuracy):")
print(f"{'category':24} {'n':>3} {'small':>7} {'large':>7} {'rule':>7}")
for c in sorted(set(cats)):
    m = cats == c
    print(f"{c:24} {m.sum():3} {sc[m].mean():7.0%} {lc[m].mean():7.0%} {rule[m].mean():7.0%}")
    