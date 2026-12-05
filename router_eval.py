import json

PRICE_LARGE = (0.10, 0.40)  # PLACEHOLDER $/1M tokens (input, output); small model is free

def load(which):
    rows = {}
    for l in open(f"files/graded_{which}.jsonl"):
        if l.strip():
            r = json.loads(l)
            if r["split"] == "tune":
                rows[r["id"]] = r
    preds = {}
    for l in open(f"files/preds_{which}.jsonl"):
        if l.strip():
            p = json.loads(l)
            preds[p["id"]] = p
    try:
        for l in open(f"files/judged_{which}.jsonl"):
            if not l.strip():
                continue
            j = json.loads(l)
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
print(f"Tune questions graded by both models: {n}\n")

def cost_large(r):
    return (r["tokens_in"] * PRICE_LARGE[0] + (r["tokens_out"] + r.get("tokens_thinking", 0)) * PRICE_LARGE[1]) / 1e6

acc_s = sum(S[i]["correct"] for i in ids) / n
acc_l = sum(L[i]["correct"] for i in ids) / n
cost_all_large = sum(cost_large(L[i]) for i in ids)

# oracle: use large only when small is wrong AND large is right
need_large = [i for i in ids if not S[i]["correct"] and L[i]["correct"]]
either = sum(S[i]["correct"] or L[i]["correct"] for i in ids) / n
frac_oracle = len(need_large) / n
cost_oracle = sum(cost_large(L[i]) for i in need_large)

print(f"{'router':22} {'accuracy':>9} {'sent to large':>14} {'cost $':>9}")
print(f"{'always small':22} {acc_s:9.1%} {0:14.0%} {0:9.5f}")
print(f"{'always large':22} {acc_l:9.1%} {1:14.0%} {cost_all_large:9.5f}")
rnd = (1 - frac_oracle) * acc_s + frac_oracle * acc_l
print(f"{'random, same % as oracle':22} {rnd:9.1%} {frac_oracle:14.0%} {cost_all_large*frac_oracle:9.5f}")
print(f"{'ORACLE (ceiling)':22} {either:9.1%} {frac_oracle:14.0%} {cost_oracle:9.5f}")

print("\nPer category (accuracy small vs large, and how many need the large model):")
cats = sorted({S[i]["category"] for i in ids})
for c in cats:
    ci = [i for i in ids if S[i]["category"] == c]
    s = sum(S[i]["correct"] for i in ci) / len(ci)
    l = sum(L[i]["correct"] for i in ci) / len(ci)
    nl = sum((not S[i]["correct"]) and L[i]["correct"] for i in ci)
    print(f"  {c:24} n={len(ci):3}  small {s:5.0%}  large {l:5.0%}  need-large {nl}")