"""Train and compare churn models; save metrics + figures."""
import json, joblib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (roc_auc_score, precision_score, recall_score, f1_score,
                             accuracy_score, ConfusionMatrixDisplay, RocCurveDisplay)
from sklearn.inspection import permutation_importance

df = pd.read_csv("data/churn.csv")
y = df.pop("churn"); df = df.drop(columns="customer_id")
num = df.select_dtypes("number").columns.tolist()
cat = df.select_dtypes(exclude="number").columns.tolist()
X_tr, X_te, y_tr, y_te = train_test_split(df, y, test_size=0.2, stratify=y, random_state=42)

pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42)}

cv = StratifiedKFold(5, shuffle=True, random_state=42)
results, fitted = {}, {}
for name, m in models.items():
    pipe = Pipeline([("pre", pre), ("model", m)])
    cv_auc = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc").mean()
    pipe.fit(X_tr, y_tr); fitted[name] = pipe
    proba = pipe.predict_proba(X_te)[:, 1]; pred = (proba >= 0.5).astype(int)
    results[name] = {"cv_roc_auc": round(cv_auc, 4), "test_roc_auc": round(roc_auc_score(y_te, proba), 4),
        "accuracy": round(accuracy_score(y_te, pred), 4), "precision": round(precision_score(y_te, pred), 4),
        "recall": round(recall_score(y_te, pred), 4), "f1": round(f1_score(y_te, pred), 4)}
    print(name, results[name])

best = max(results, key=lambda k: results[k]["cv_roc_auc"])
pipe = fitted[best]; print("Best model:", best)
joblib.dump(pipe, "reports/best_model.joblib")
json.dump({"best_model": best, "results": results}, open("reports/metrics.json", "w"), indent=2)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
ConfusionMatrixDisplay.from_estimator(pipe, X_te, y_te, ax=ax[0], cmap="Blues", colorbar=False)
ax[0].set_title(f"Confusion matrix - {best}")
for n_, p_ in fitted.items(): RocCurveDisplay.from_estimator(p_, X_te, y_te, ax=ax[1], name=n_)
ax[1].plot([0, 1], [0, 1], "k--", alpha=.4); ax[1].set_title("ROC curves")
plt.tight_layout(); plt.savefig("reports/model_evaluation.png", dpi=130); plt.close()

pi = permutation_importance(pipe, X_te, y_te, scoring="roc_auc", n_repeats=10, random_state=42)
imp = pd.Series(pi.importances_mean, index=X_te.columns).sort_values()
imp.plot.barh(figsize=(7, 4.5), color="#2b6cb0"); plt.title("Permutation importance (drop in ROC-AUC)")
plt.tight_layout(); plt.savefig("reports/feature_importance.png", dpi=130); plt.close()
print(imp.sort_values(ascending=False).round(4).to_string())
