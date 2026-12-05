import json, re, time, statistics
import requests

URL = "http://localhost:3000/chat"
rows = [json.loads(l) for l in open("files/eval_final.jsonl") if l.strip()]
rows = [r for r in rows if r["split"] == "tune"]
byid = {r["id"]: r for r in rows}

def text_of(r):
    ch = r.get("choices")
    return r["question"] + ("\n" + str(ch) if ch else "")

def ask(prompt):
    return requests.post(URL, json={"prompt": prompt, "tier": "small"}, timeout=300).json()

originals = [r for r in rows if not r["duplicate_of"]]
paras = [r for r in rows if r["duplicate_of"] and r["duplicate_of"] in byid]

# phase 1: fill with originals
print(f"Phase 1: {len(originals)} originals")
false1, miss_lat = [], []
for r in originals:
    d = ask(text_of(r))
    if d.get("cache") == "semantic_hit":
        false1.append((r["id"], d["similarity"], d["matched_prompt"][:60]))
    else:
        miss_lat.append(d["latency_s"])

# phase 2: paraphrases
print(f"Phase 2: {len(paras)} paraphrases")
hits, wrong, missed, hit_lat = 0, [], [], []
for r in paras:
    d = ask(text_of(r))
    if d.get("cache") in ("semantic_hit", "hit"):
        hits += 1
        hit_lat.append(d["latency_s"])
        if d.get("matched_prompt") != text_of(byid[r["duplicate_of"]]):
            wrong.append(r["id"])
    else:
        missed.append(r["id"])

# phase 3: math with first number +1
maths = [r for r in originals if r["category"] == "math" and re.search(r"\d+", r["question"])]
print(f"Phase 3: {len(maths)} number-changed math questions")
false3 = []
for r in maths:
    q = re.sub(r"\d+", lambda m: str(int(m.group()) + 1), r["question"], count=1)
    d = ask(q)
    if d.get("cache") in ("semantic_hit", "hit"):
        false3.append(r["id"])

print("\n=== RESULTS ===")
print(f"Phase 1 false hits among distinct questions: {len(false1)}/{len(originals)}")
for x in false1: print("   ", x)
print(f"Phase 2 paraphrase hits: {hits}/{len(paras)}  (wrong match: {len(wrong)})")
print("   missed:", missed)
print(f"Phase 3 number-changed served from cache: {len(false3)}/{len(maths)}")
if miss_lat and hit_lat:
    print(f"Median latency: miss {statistics.median(miss_lat):.2f}s, hit {statistics.median(hit_lat):.2f}s")