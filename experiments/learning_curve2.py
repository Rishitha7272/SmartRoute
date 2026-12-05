import json
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score


def read(path):
    return [json.loads(l) for l in open(path) if l.strip()]


conf_old = {r["id"]: r for r in read("files/train_conf.jsonl")}
rows = []
for r in read("files/train_labels.jsonl"):
    if r["id"] in conf_old:
        rows.append({**r, **{k: v for k, v in conf_old[r["id"]].items() if k != "id"}})
seen = {r["id"] for r in rows}
rows += [r for r in read("files/train2.jsonl") if r["id"] not in seen]
print(len(rows), "questions in total")


def text_of(r):
    ch = r.get("choices")
    return r["question"] + ("\n" + "\n".join(ch) if ch else "")


y = np.array([r["small_correct"] for r in rows], dtype=int)
src = np.array([r["source"] for r in rows])
E = SentenceTransformer("all-MiniLM-L6-v2").encode(
    [text_of(r) for r in rows], normalize_embeddings=True, batch_size=64, show_progress_bar=False)
names = ["first_lp", "mean_lp", "min_lp", "last10_lp", "n_tokens"]
C_ = np.array([[r[n] for n in names] for r in rows], dtype=float)
for s in ("mmlu", "gsm8k"):
    m = src == s
    C_[m] = (C_[m] - C_[m].mean(0)) / (C_[m].std(0) + 1e-9)
flag = (src == "gsm8k").astype(float).reshape(-1, 1)
P32 = StandardScaler().fit_transform(PCA(32, random_state=0).fit_transform(E))
P64 = StandardScaler().fit_transform(PCA(64, random_state=0).fit_transform(E))

sets = {
    "embeddings PCA-32": (np.hstack([P32, flag]), 0.1),
    "confidence only": (np.hstack([C_, flag]), 1.0),
    "PCA-32 + confidence": (np.hstack([P32, C_, flag]), 0.1),
    "PCA-64 + confidence": (np.hstack([P64, C_, flag]), 0.1),
    "full embeddings + confidence": (np.hstack([E, C_, flag]), 0.1),
}
HOLD = 400
sizes = (90, 180, 360, 720, 1200, len(rows) - HOLD)
print("Mean within-source AUC on held-out questions (10 random splits). 0.5 = useless")
print(f"{'features':30}" + "".join(f"{'n=' + str(n):>9}" for n in sizes))
for name, (F, C) in sets.items():
    rng = np.random.default_rng(0)
    res = {n: [] for n in sizes}
    for _ in range(10):
        perm = rng.permutation(len(y))
        test, train = perm[:HOLD], perm[HOLD:]
        for n in sizes:
            tr = train[:n]
            p = LogisticRegression(C=C, max_iter=3000).fit(F[tr], y[tr]).predict_proba(F[test])[:, 1]
            a = []
            for s in ("mmlu", "gsm8k"):
                m = src[test] == s
                a.append(roc_auc_score(y[test][m], p[m]))
            res[n].append(np.mean(a))
    print(f"{name:30}" + "".join(f"{np.mean(res[n]):9.3f}" for n in sizes))