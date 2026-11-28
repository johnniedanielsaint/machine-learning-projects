"""Generate a synthetic telecom customer dataset (seeded, reproducible)."""
import numpy as np, pandas as pd
rng = np.random.default_rng(42)
n = 5000
tenure = rng.integers(1, 73, n)
contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.20])
internet = rng.choice(["Fiber", "DSL", "None"], n, p=[0.45, 0.35, 0.20])
tech = np.where(internet == "None", "No internet", rng.choice(["Yes", "No"], n, p=[0.4, 0.6]))
payment = rng.choice(["Bank transfer", "Card", "Electronic check", "Mailed check"], n, p=[0.28, 0.27, 0.30, 0.15])
senior = rng.choice([0, 1], n, p=[0.84, 0.16])
calls = rng.poisson(1.5, n)
base = np.select([internet == "Fiber", internet == "DSL"], [70, 50], 20)
monthly = np.round(base + rng.normal(0, 8, n) + senior * -3, 2).clip(15)
total = np.round(monthly * tenure * rng.uniform(0.92, 1.05, n), 2)

z = (-0.6
     - 0.045 * tenure
     + np.select([contract == "Month-to-month", contract == "One year"], [1.3, 0.1], -1.2)
     + 0.018 * (monthly - 55)
     + 0.35 * calls
     + 0.5 * (payment == "Electronic check")
     - 0.5 * (tech == "Yes")
     + 0.3 * senior
     + 0.4 * (internet == "Fiber"))
churn = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)

df = pd.DataFrame({"customer_id": [f"C{i:05d}" for i in range(n)], "tenure_months": tenure,
    "contract": contract, "internet_service": internet, "tech_support": tech,
    "payment_method": payment, "senior_citizen": senior, "support_calls_last_6m": calls,
    "monthly_charges": monthly, "total_charges": total, "churn": churn})
df.loc[rng.choice(n, 40, replace=False), "total_charges"] = np.nan   # realistic messiness
df.to_csv("data/churn.csv", index=False)
print(df.shape, "churn rate:", round(df.churn.mean(), 3))
