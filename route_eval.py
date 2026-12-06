import json, collections
from router import choose_tier

qs = {}
for l in open("files/small_set.jsonl"):
    r = json.loads(l)
    qs[r["id"]] = r
res = [json.loads(l) for l in open("files/small_results.jsonl")]

for split in ("dev", "test"):
    sent = collections.defaultdict(list)
    total = 0
    for r in res:
        if r["split"] != split:
            continue
        total += 1
        if choose_tier(qs[r["id"]]["prompt"]) == "small":
            sent[r["category"]].append(r["ok"])
    n = sum(len(v) for v in sent.values())
    right = sum(sum(v) for v in sent.values())
    print(f"\n== {split}: sent to small {n}/{total}", end="")
    print(f"  accuracy of those: {100*right/max(n,1):.0f}%")
    for c, v in sent.items():
        print(f"  {c:22s} {sum(v)}/{len(v)}")