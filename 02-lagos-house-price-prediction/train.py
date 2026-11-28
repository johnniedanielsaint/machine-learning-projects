"""Predict listing price (NGN millions). Models are trained on log(price)."""
import json, joblib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

df = pd.read_csv("data/lagos_houses.csv")
y = df.pop("price_ngn_million")
num = df.select_dtypes("number").columns.tolist(); cat = df.select_dtypes(exclude="number").columns.tolist()
X_tr, X_te, y_tr, y_te = train_test_split(df, y, test_size=0.2, random_state=42)
pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
models = {"Baseline (median)": DummyRegressor(strategy="median"),
          "Ridge Regression": Ridge(alpha=1.0),
          "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=42, n_jobs=-1),
          "Gradient Boosting": GradientBoostingRegressor(n_estimators=400, learning_rate=0.05, max_depth=3, random_state=42)}
results, fitted = {}, {}
for name, m in models.items():
    pipe = TransformedTargetRegressor(Pipeline([("pre", pre), ("model", m)]), func=np.log1p, inverse_func=np.expm1)
    cv_r2 = cross_val_score(pipe, X_tr, y_tr, cv=KFold(5, shuffle=True, random_state=42), scoring="r2").mean()
    pipe.fit(X_tr, y_tr); fitted[name] = pipe; p = pipe.predict(X_te)
    results[name] = {"cv_r2": round(cv_r2, 4), "test_r2": round(r2_score(y_te, p), 4),
        "mae_ngn_million": round(mean_absolute_error(y_te, p), 2),
        "rmse_ngn_million": round(mean_squared_error(y_te, p) ** 0.5, 2),
        "mape_pct": round(float(np.mean(np.abs((y_te - p) / y_te)) * 100), 2)}
    print(name, results[name])
best = max(results, key=lambda k: results[k]["cv_r2"]); pipe = fitted[best]; print("Best:", best)
joblib.dump(pipe, "reports/best_model.joblib")
json.dump({"best_model": best, "results": results}, open("reports/metrics.json", "w"), indent=2)

p = pipe.predict(X_te)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
ax[0].scatter(y_te, p, s=8, alpha=.4); lim = [0, max(y_te.max(), p.max())]
ax[0].plot(lim, lim, "r--"); ax[0].set(xlabel="Actual (NGN m)", ylabel="Predicted (NGN m)", title=f"Actual vs predicted - {best}")
ax[1].hist((p - y_te) / y_te * 100, bins=40, color="#2b6cb0"); ax[1].set(title="Percentage error distribution", xlabel="% error")
plt.tight_layout(); plt.savefig("reports/model_evaluation.png", dpi=130); plt.close()
pi = permutation_importance(pipe, X_te, y_te, scoring="r2", n_repeats=10, random_state=42)
imp = pd.Series(pi.importances_mean, index=X_te.columns).sort_values()
imp.plot.barh(figsize=(7, 4.5), color="#2b6cb0"); plt.title("Permutation importance (drop in R²)")
plt.tight_layout(); plt.savefig("reports/feature_importance.png", dpi=130); plt.close()
print(imp.sort_values(ascending=False).round(4).to_string())
