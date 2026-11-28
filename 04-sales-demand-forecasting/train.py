"""7-day-ahead demand forecasting: seasonal-naive baseline vs ML models.
Features use only information available 7+ days before the target date."""
import json, joblib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.inspection import permutation_importance

H = 7
df = pd.read_csv("data/daily_sales.csv", parse_dates=["date"]).set_index("date")
s = df.units_sold
f = pd.DataFrame(index=df.index)
for lag in (H, H + 7, H + 14, H + 21, 364):
    f[f"lag_{lag}"] = s.shift(lag)
f["roll_mean_7"] = s.shift(H).rolling(7).mean()
f["roll_mean_28"] = s.shift(H).rolling(28).mean()
f["dayofweek"] = df.index.dayofweek; f["month"] = df.index.month
f["dayofyear"] = df.index.dayofyear; f["is_december"] = (df.index.month == 12).astype(int)
f["promotion"] = df.promotion                   # promotions are planned in advance
data = f.join(s).dropna()

test_days = 90
train, test = data.iloc[:-test_days], data.iloc[-test_days:]
Xtr, ytr = train.drop(columns="units_sold"), train.units_sold
Xte, yte = test.drop(columns="units_sold"), test.units_sold

def score(y, p): return {"mae": round(mean_absolute_error(y, p), 2), "rmse": round(mean_squared_error(y, p) ** .5, 2),
                         "mape_pct": round(float(np.mean(np.abs((y - p) / y)) * 100), 2)}
preds = {"Seasonal naive (same weekday last week)": Xte[f"lag_{H}"].values}
ridge = make_pipeline(StandardScaler(), Ridge(1.0)).fit(Xtr, ytr)
gb = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_depth=5, random_state=42).fit(Xtr, ytr)
preds["Ridge Regression"] = ridge.predict(Xte)
preds["Gradient Boosting"] = gb.predict(Xte)
results = {k: score(yte.values, v) for k, v in preds.items()}
for k, v in results.items(): print(k, v)
json.dump({"horizon_days": H, "test_days": test_days, "results": results}, open("reports/metrics.json", "w"), indent=2)
best = min(["Ridge Regression", "Gradient Boosting"], key=lambda k: results[k]["mae"])
joblib.dump({"Ridge Regression": ridge, "Gradient Boosting": gb}[best], "reports/best_model.joblib"); print("Best:", best)

plt.figure(figsize=(12, 4.5)); plt.plot(yte.index, yte.values, label="Actual", lw=2)
plt.plot(yte.index, preds[best], label=best, alpha=.85)
plt.plot(yte.index, preds["Seasonal naive (same weekday last week)"], label="Seasonal naive", alpha=.5, ls="--")
plt.title("7-day-ahead forecast - last 90 days (hold-out)"); plt.ylabel("Units sold"); plt.legend()
plt.tight_layout(); plt.savefig("reports/forecast_vs_actual.png", dpi=130); plt.close()

pi = permutation_importance({"Ridge Regression": ridge, "Gradient Boosting": gb}[best], Xte, yte, n_repeats=10, random_state=42, scoring="neg_mean_absolute_error")
imp = pd.Series(pi.importances_mean, index=Xte.columns).sort_values()
imp.plot.barh(figsize=(7, 5), color="#2b6cb0"); plt.title("Permutation importance (increase in MAE)")
plt.tight_layout(); plt.savefig("reports/feature_importance.png", dpi=130); plt.close()
print(imp.sort_values(ascending=False).round(2).to_string())
