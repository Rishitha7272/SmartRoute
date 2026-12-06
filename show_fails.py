import json
rows = [json.loads(l) for l in open("files/small_results.jsonl")]
bad = [r for r in rows if r["category"] == "elementary_math_mcq" and not r["ok"]]
for r in bad[:12]:
    print(r["id"], "->", r["answer"][:150].replace("\n", " "))