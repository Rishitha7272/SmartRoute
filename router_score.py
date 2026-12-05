import json
from collections import Counter
from router import choose_tier

PRICE_LARGE = (0.10, 0.40)  # PLACEHOLDER $/1M tokens

def read(path):
    return [json.loads(l) for l in open(path) if l.strip()]

ev = {r["id"]: r for r in read("files/eval_final.jsonl")}

def text_of(r):
    ch = r.get("choices")
    return r["question"] + ("\n" + str(ch) if ch else "")

def load(which):
    rows = {r["id"]: r for r in read(f"files/graded_{which}.jsonl") if r["split"] == "tune"}
    preds = {p["id"]: p for p in read(f"files/preds_{which}.jsonl")}
    try:
        for j in read(f"files/judged_{which}.jsonl"):
            if j["correct"] is None:
                continue
            base = rows.get(j["id"]) or {**preds[j["id"]], "split": "tune"}
            rows[j["id"]] = {**base, "correct": j["correct"]}
    except FileNotFoundError:
        pass
    return rows

S, L = load("small"), load("large")
ids = [i for i in S if i in L and S[i].get("correct") is not None and L[i].get("correct") is not None]
n = len(ids)

def cost_large(r):
    return (r["tokens_in"] * PRICE_LARGE[0] + (r["tokens_out"] + r.get("tokens_thinking", 0)) * PRICE_LARGE[1]) / 1e6

acc_s = sum(S[i]["correct"] for i in ids) / n
acc_l = sum(L[i]["correct"] for i in ids) / n

tiers = {i: choose_tier(text_of(ev[i])) for i in ids}
correct = sum((L if tiers[i] == "large" else S)[i]["correct"] for i in ids)
n_large = sum(t == "large" for t in tiers.values())
frac = n_large / n
cost = sum(cost_large(L[i]) for i in ids if tiers[i] == "large")
cost_all = sum(cost_large(L[i]) for i in ids)
rnd = (1 - frac) * acc_s + frac * acc_l

print(f"questions: {n}")
print(f"always small : {acc_s:.1%}")
print(f"always large : {acc_l:.1%}  cost ${cost_all:.5f}")
print(f"random @{frac:.0%} large: {rnd:.1%}")
print(f"RULE ROUTER  : {correct/n:.1%}  sent to large {frac:.0%}  cost ${cost:.5f}")
print("\nwhere the rule sent each category:")
cnt = Counter((ev[i]["category"], tiers[i]) for i in ids)
for c in sorted({k[0] for k in cnt}):
    print(f"  {c:24} small {cnt[(c,'small')]:3}   large {cnt[(c,'large')]:3}")