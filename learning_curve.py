import json
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

labels = [json.loads(l) for l in open("files/train_labels.jsonl") if l.strip()]
conf = {}
for l in open("files/train_conf.jsonl"):
    if l.strip():
        c = json.loads(l)
        conf[c["id"]] = c
rows = [r for r in labels if r["id"] in conf]


def text_of(r):
    ch = r.get("choices")
    return r["question"] + ("\n" + "\n".join(ch) if ch else "")


y = np.array([r["small_correct"] for r in rows], dtype=int)
src = np.array([r["source"] for r in rows])
E = SentenceTransformer("all-MiniLM-L6-v2").encode(
    [text_of(r) for r in rows], normalize_embeddings=True, batch_size=32, show_progress_bar=False)
names = ["first_lp", "mean_lp", "min_lp", "last10_lp", "n_tokens"]
C_ = np.array([[conf[r["id"]][n] for n in names] for r in rows])
for s in ("mmlu", "gsm8k"):  # standardize confidence features within each source
    m = src == s
    C_[m] = (C_[m] - C_[m].mean(0)) / (C_[m].std(0) + 1e-9)
flag = (src == "gsm8k").astype(float).reshape(-1, 1)

sets = {
    "embeddings (C=0.1)": (E, lambda: LogisticRegression(C=0.1, max_iter=2000)),
    "embeddings, PCA-16": (E, lambda: make_pipeline(PCA(16), StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))),
    "confidence only": (np.hstack([C_, flag]), lambda: LogisticRegression(C=1.0, max_iter=2000)),
    "embeddings+confidence": (np.hstack([E, C_, flag]), lambda: LogisticRegression(C=0.1, max_iter=2000)),
}
sizes = (90, 180, 270, 360)
print("Mean within-source AUC on held-out questions (30 random splits). 0.5 = useless")
print(f"{'features':26}" + "".join(f"{'n=' + str(n):>9}" for n in sizes))
for name, (F, mk) in sets.items():
    rng = np.random.default_rng(0)
    res = {n: [] for n in sizes}
    for _ in range(30):
        perm = rng.permutation(len(y))
        test, train = perm[:90], perm[90:]
        for n in sizes:
            tr = train[:n]
            if len(set(y[tr])) < 2:
                continue
            p = mk().fit(F[tr], y[tr]).predict_proba(F[test])[:, 1]
            a = []
            for s in ("mmlu", "gsm8k"):
                m = src[test] == s
                if m.sum() > 5 and len(set(y[test][m])) == 2:
                    a.append(roc_auc_score(y[test][m], p[m]))
            if a:
                res[n].append(np.mean(a))
    print(f"{name:26}" + "".join(f"{np.mean(res[n]):9.3f}" for n in sizes))