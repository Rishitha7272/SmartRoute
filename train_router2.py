import json, re
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

rows = [json.loads(l) for l in open("files/train_labels.jsonl") if l.strip()]


def text_of(r):
    ch = r.get("choices")
    return r["question"] + ("\n" + "\n".join(ch) if ch else "")


def feats(r):
    q, ch, t = r["question"], r.get("choices") or [], text_of(r)
    return [
        np.log1p(len(t)),
        np.log1p(len(q.split())),
        len(re.findall(r"\d", t)),
        np.log1p(np.mean([len(c) for c in ch])) if ch else 0,
        int(bool(re.search(r"\b(not|except|least|false|incorrect)\b", q, re.I))),
        int(bool(re.search(r"\b(all of the above|none of the above|both)\b", t, re.I))),
        t.count(","),
    ]


texts = [text_of(r) for r in rows]
y = np.array([r["small_correct"] for r in rows], dtype=int)
src = np.array([r["source"] for r in rows])
X = SentenceTransformer("all-MiniLM-L6-v2").encode(texts, normalize_embeddings=True,
                                                   batch_size=32, show_progress_bar=False)
H = StandardScaler().fit_transform(np.array([feats(r) for r in rows], dtype=float))
XH = np.hstack([X, H])


def run(name, feats_, C, seeds=(1, 2, 3)):
    res = {"all": [], "mmlu": [], "gsm8k": []}
    for sd in seeds:
        cv = StratifiedKFold(5, shuffle=True, random_state=sd)
        p = cross_val_predict(LogisticRegression(C=C, max_iter=3000), feats_, y, cv=cv,
                              method="predict_proba")[:, 1]
        res["all"].append(roc_auc_score(y, p))
        for s in ("mmlu", "gsm8k"):
            m = src == s
            res[s].append(roc_auc_score(y[m], p[m]))
    print(f"{name:30}", "   ".join(f"{k} {np.mean(v):.3f}" for k, v in res.items()))


print("AUC averaged over 3 different CV splits (0.5 = useless)")
run("hand-made features only", H, 1.0)
for C in (0.003, 0.01, 0.03):
    run(f"embeddings, C={C}", X, C)
    run(f"embeddings+features, C={C}", XH, C)