import json, re, os, requests, collections
URL = "http://localhost:3000/chat"
OUT = "files/small_results.jsonl"
rows = [json.loads(l) for l in open("files/small_set.jsonl")]
done = {json.loads(l)["id"] for l in open(OUT)} if os.path.exists(OUT) else set()

def letter(a):
    m = re.search(r"answer is\s*\(?([ABCD])\b", a, re.I) or re.search(r"\b([ABCD])\b", a)
    return m.group(1) if m else None

def number(a):
    n = re.findall(r"-?\d[\d,]*\.?\d*", a)
    return float(n[-1].replace(",", "")) if n else None

def correct(r, a):
    if r["category"].endswith("mcq"):
        return letter(a) == r["answer"]
    n = number(a)
    return n is not None and abs(n - float(r["answer"])) < 1e-6

with open(OUT, "a") as f:
    for r in rows:
        if r["id"] in done:
            continue
        try:
            a = requests.post(URL, json={"prompt": r["prompt"], "tier": "small"}, timeout=300).json()["answer"]
        except Exception as e:
            a = f"ERROR {e}"
        r2 = {"id": r["id"], "category": r["category"], "split": r["split"], "ok": correct(r, a), "answer": a[:300]}
        f.write(json.dumps(r2) + "\n"); f.flush()
        if r["id"] % 25 == 0:
            print("at id", r["id"], flush=True)

res = [json.loads(l) for l in open(OUT)]
for split in ("dev", "test", "all"):
    print("\n==", split)
    g = collections.defaultdict(list)
    for r in res:
        if split == "all" or r["split"] == split:
            g[r["category"]].append(r["ok"])
    for c, v in g.items():
        print(f"{c:22s} {sum(v)}/{len(v)}  {100*sum(v)/len(v):.0f}%")
