import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

labels = {}
for l in open("files/train_labels.jsonl"):
    if l.strip():
        r = json.loads(l)
        labels[r["id"]] = r
conf = [json.loads(l) for l in open("files/train_conf.jsonl") if l.strip()]
names = ["first_lp", "mean_lp", "min_lp", "last10_lp", "n_tokens"]

for s in ("mmlu", "gsm8k"):
    rows = [c for c in conf if labels[c["id"]]["source"] == s]
    X = np.array([[c[n] for n in names] for c in rows])
    y = np.array([labels[c["id"]]["small_correct"] for c in rows], dtype=int)
    p = np.zeros(len(y))
    for sd in (1, 2, 3):
        cv = StratifiedKFold(5, shuffle=True, random_state=sd)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        p += cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1] / 3
    print(f"\n{s}: n={len(y)}, small correct overall {y.mean():.1%}, combined AUC {roc_auc_score(y, p):.3f}")
    print("  share kept on small (most confident first) -> small model accuracy on that share")
    order = np.argsort(-p)
    for cov in (0.2, 0.4, 0.6, 0.8, 1.0):
        k = int(round(cov * len(y)))
        print(f"    {cov:4.0%} kept -> {y[order[:k]].mean():.1%}")