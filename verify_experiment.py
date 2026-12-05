import json
import re
import numpy as np
from sentence_transformers import CrossEncoder
from pairs_dev import PAIRS_DEV


def read(p):
    return [json.loads(l) for l in open(p) if l.strip()]


rows = read("files/eval_final.jsonl")
byid = {r["id"]: r for r in rows}


def text_of(r):
    ch = r.get("choices")
    return r["question"] + ("\n" + str(ch) if ch else "")


def nums(t):
    return sorted(re.findall(r"\d+(?:\.\d+)?", t))


QWORDS = {"What", "Who", "Whom", "Whose", "Which", "When", "Where", "Why", "How", "Is", "Are", "Was",
          "Were", "Do", "Does", "Did", "Can", "Could", "Should", "Would", "Will", "Give", "Write",
          "Explain", "Describe", "Define", "List", "Name", "Tell", "The", "A", "An", "In", "On", "At",
          "Of", "For", "If", "It", "This", "That"}


def caps(t):  # names, units, Roman numerals: capitalized words that do not just start a sentence
    out = set()
    for m in re.finditer(r"[A-Za-z][A-Za-z0-9'\-]*", t):
        w = m.group()
        if not w[0].isupper() or w in QWORDS:
            continue
        before = t[:m.start()].rstrip()
        if not before or before[-1] in ".?!:\n":
            continue
        out.add(w)
    return out

def guard_ok(a, b):
    return nums(a) == nums(b) and caps(a) == caps(b)


pos = [(text_of(byid[r["duplicate_of"]]), text_of(r)) for r in rows
       if r["duplicate_of"] and r["split"] == "tune" and r["duplicate_of"] in byid]
neg = list(PAIRS_DEV)

ce = CrossEncoder("cross-encoder/quora-distilroberta-base")


def score(pairs):
    s = np.array(ce.predict(pairs), dtype=float)
    return 1 / (1 + np.exp(-s)) if (s.min() < 0 or s.max() > 1) else s


sp, sn = score(pos), score(neg)
gp = np.array([guard_ok(a, b) for a, b in pos])
gn = np.array([guard_ok(a, b) for a, b in neg])

print(f"{len(pos)} paraphrase pairs (should hit), {len(neg)} swapped pairs (must miss)\n")
print("Swapped pairs, sorted by cross-encoder score (guard: blocks = caught by numbers/capitalized words)")
for i in np.argsort(-sn):
    print(f"  {sn[i]:.3f}  guard {'ok   ' if gn[i] else 'BLOCKS'}  {neg[i][0]}  |  {neg[i][1]}")
print(f"\nParaphrases: cross-encoder min {sp.min():.3f}, median {np.median(sp):.3f}; guard wrongly blocks {int((~gp).sum())}/{len(pos)}")

print("\nthreshold | paraphrases kept | swapped pairs wrongly accepted")
for label, use_guard, use_ce in (("guard only", True, False), ("cross-encoder only", False, True), ("guard + cross-encoder", True, True)):
    print(f"-- {label}")
    for t in ((0.0,) if not use_ce else (0.3, 0.5, 0.7, 0.9)):
        kp = np.mean([(not use_guard or g) and (not use_ce or s >= t) for g, s in zip(gp, sp)])
        wn = sum(((not use_guard or g) and (not use_ce or s >= t)) for g, s in zip(gn, sn))
        print(f"   {t:.1f}     |     {kp:6.1%}      |   {wn}/{len(neg)}")