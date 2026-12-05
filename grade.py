import json, re, sys, subprocess, tempfile, os, collections

which = sys.argv[1] if len(sys.argv) > 1 else "small"
ev = {}
for l in open("files/eval_final.jsonl"):
    if l.strip():
        r = json.loads(l)
        ev[r["id"]] = r
preds = [json.loads(l) for l in open(f"files/preds_{which}.jsonl") if l.strip()]

def letter_of(exp, choices):
    s = str(exp).strip()
    if re.fullmatch(r"[A-Da-d]", s):
        return s.upper()
    if re.fullmatch(r"[0-3]", s):
        return "ABCD"[int(s)]
    if isinstance(choices, dict):
        for k, v in choices.items():
            if str(v).strip() == s:
                return str(k).upper()
    if isinstance(choices, list):
        for i, v in enumerate(choices):
            if str(v).strip() == s:
                return "ABCD"[i]
    return s.upper()

def grade_mcq(ans, r):
    s = ans.strip()
    m = re.match(r"^\(?([A-D])(?:[.):]|\s*$)", s)
    if not m:
        lines = [l.strip() for l in s.splitlines() if l.strip()]
        m = re.fullmatch(r"\(?([A-D])\)?[.)]?", lines[-1]) if lines else None
    return bool(m) and m.group(1) == letter_of(r["expected_answer"], r.get("choices"))

def last_num(s):
    s = str(s).replace(",", "").replace("$", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", s)
    return float(nums[-1]) if nums else None

def grade_num(ans, r):
    a, e = last_num(ans), last_num(r["expected_answer"])
    return a is not None and e is not None and abs(a - e) < 1e-6

def extract_code(ans):
    ans = re.sub(r"<think>.*?</think>", "", ans, flags=re.S)
    m = re.search(r"```(?:python)?\n(.*?)```", ans, flags=re.S)
    return (m.group(1) if m else ans).strip()

def grade_code(ans, r):
    prog = extract_code(ans) + "\n\n" + r["tests"] + f"\n\ncheck({r['entry_point']})\n"
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "t.py")
        open(path, "w").write(prog)
        try:
            res = subprocess.run([sys.executable, path], cwd=d, capture_output=True, timeout=10)
            return res.returncode == 0
        except subprocess.TimeoutExpired:
            return False

for p in preds:
    r = ev[p["id"]]
    t = r["answer_type"]
    if t == "multiple_choice":
        ok = grade_mcq(p["answer"], r) and p.get("finish_reason") != "MAX_TOKENS"
    elif t == "numeric":
        ok = grade_num(p["answer"], r)
    elif t == "code":
        ok = grade_code(p["answer"], r)
    else:
        ok = None  # open-ended needs a judge, done later
    p["correct"] = ok
    p["difficulty"] = r["difficulty"]
    p["answer_type"] = t

with open(f"files/graded_{which}.jsonl", "w") as f:
    for p in preds:
        f.write(json.dumps(p) + "\n")

def summarize(key):
    g = collections.defaultdict(list)
    for p in preds:
        g[p[key]].append(p)
    for k, items in sorted(g.items()):
        graded = [x for x in items if x["correct"] is not None]
        acc = sum(x["correct"] for x in graded) / len(graded) if graded else float("nan")
        lat = sum(x["latency_s"] for x in items) / len(items)
        tok = sum(x["tokens_out"] for x in items) / len(items)
        print(f"{k:24} n={len(items):3} graded={len(graded):3} acc={acc:5.1%} avg_lat={lat:5.2f}s avg_out_tok={tok:5.1f}")

print(f"== {which} model ==")
summarize("category")
print()
summarize("difficulty")
