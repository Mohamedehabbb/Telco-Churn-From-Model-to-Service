"""Hold-out analysis: uncertainty, calibration, drivers and targeting value. python evaluate.py"""
import json
from pathlib import Path
import joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from churn.data import load
from churn.train import SEED

X, y = load("data/telco.csv")
_, X_te, _, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
b = joblib.load("artifacts/model.joblib")
p, y_te = b["pipeline"].predict_proba(X_te)[:, 1], y_te.to_numpy()
out = Path("reports"); out.mkdir(exist_ok=True)

# 95% bootstrap confidence intervals
rng, boot = np.random.default_rng(SEED), {"roc_auc": [], "pr_auc": [], "recall": [], "precision": []}
for _ in range(1000):
    i = rng.integers(0, len(y_te), len(y_te))
    pred = p[i] >= b["threshold"]
    boot["roc_auc"].append(roc_auc_score(y_te[i], p[i]))
    boot["pr_auc"].append(average_precision_score(y_te[i], p[i]))
    boot["recall"].append(recall_score(y_te[i], pred))
    boot["precision"].append(precision_score(y_te[i], pred))
ci = {k: [round(float(q), 3) for q in np.percentile(v, [2.5, 97.5])] for k, v in boot.items()}

def save(name, xlabel, ylabel):
    plt.xlabel(xlabel); plt.ylabel(ylabel); plt.tight_layout()
    plt.savefig(out / f"{name}.png", dpi=130); plt.close()

prec, rec, _ = precision_recall_curve(y_te, p)
plt.plot(rec, prec); plt.axhline(y_te.mean(), ls="--", c="gray")
save("precision_recall", "Recall", "Precision")

frac, mean_p = calibration_curve(y_te, p, n_bins=10, strategy="quantile")
plt.plot(mean_p, frac, marker="o"); plt.plot([0, 1], [0, 1], ls="--", c="gray")
save("calibration", "Predicted probability", "Observed churn rate")

order = np.argsort(p)[::-1]
share = np.arange(1, len(p) + 1) / len(p)
gains = np.cumsum(y_te[order]) / y_te.sum()
plt.plot(share, gains); plt.plot([0, 1], [0, 1], ls="--", c="gray")
save("gains", "Share of customers contacted", "Share of churners reached")

imp = permutation_importance(b["pipeline"], X_te, y_te, scoring="average_precision",
                             n_repeats=20, random_state=SEED)
top = np.argsort(imp.importances_mean)[-8:]
plt.barh(X_te.columns[top], imp.importances_mean[top])
save("drivers", "Drop in PR-AUC when shuffled", "")

summary = {"ci95": ci, "brier": round(float(brier_score_loss(y_te, p)), 4),
           "reach": {f"top_{int(s*100)}pct": round(float(gains[int(s * len(p)) - 1]), 3) for s in (.1, .2, .3)},
           "drivers": [str(c) for c in X_te.columns[top][::-1][:5]]}
(out / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
