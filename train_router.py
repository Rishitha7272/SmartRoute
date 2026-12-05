import json
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

rows = [json.loads(l) for l in open("files/train_labels.jsonl") if l.strip()]


def text_of(r):
    ch = r.get("choices")
    return r["question"] + ("\n" + "\n".join(ch) if ch else "")


texts = [text_of(r) for r in rows]
y = np.array([r["small_correct"] for r in rows], dtype=int)
src = np.array([r["source"] for r in rows])

model = SentenceTransformer("all-MiniLM-L6-v2")
X = model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
L = np.log1p([len(t) for t in texts]).reshape(-1, 1)

cv = StratifiedKFold(5, shuffle=True, random_state=42)


def cv_probs(feats, C):
    clf = LogisticRegression(C=C, max_iter=2000)
    return cross_val_predict(clf, feats, y, cv=cv, method="predict_proba")[:, 1]


def report(name, p):
    parts = [f"all {roc_auc_score(y, p):.3f}"]
    for s in ("mmlu", "gsm8k"):
        m = src == s
        parts.append(f"{s} {roc_auc_score(y[m], p[m]):.3f}")
    print(f"{name:28}", "   ".join(parts))


print(f"{len(rows)} examples, small model correct {y.mean():.1%}\n")
print("AUC (0.5 = useless, 1.0 = perfect), 5-fold cross-validation")
report("question length only", cv_probs(L, 1.0))
for C in (0.1, 1, 10):
    report(f"embeddings, C={C}", cv_probs(X, C))
    