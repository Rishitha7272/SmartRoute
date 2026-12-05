import json

def load(which):
    rows = [json.loads(l) for l in open(f"files/graded_{which}.jsonl") if l.strip()]
    return {r["id"]: r for r in rows if r["correct"] is not None}

s, l = load("small"), load("large")
ids = [i for i in s if i in l]
cats = sorted({s[i]["category"] for i in ids}) + ["ALL"]

print("category                   n  both  small_only  large_only  neither | perfect router: sent to large, accuracy")
for c in cats:
    sel = [i for i in ids if c == "ALL" or s[i]["category"] == c]
    n = len(sel)
    both = sum(1 for i in sel if s[i]["correct"] and l[i]["correct"])
    so = sum(1 for i in sel if s[i]["correct"] and not l[i]["correct"])
    lo = sum(1 for i in sel if not s[i]["correct"] and l[i]["correct"])
    ne = sum(1 for i in sel if not s[i]["correct"] and not l[i]["correct"])
    print(f"{c:24} {n:3} {both:5} {so:11} {lo:11} {ne:8} |  {(lo + ne) / n:6.1%} to large, accuracy {(n - ne) / n:6.1%}")