"""Generate 3 years of synthetic daily store sales (seeded, reproducible)."""
import numpy as np, pandas as pd
rng = np.random.default_rng(3)
d = pd.date_range("2023-01-01", "2025-12-31", freq="D"); t = np.arange(len(d))
weekly = np.array([0.85, 0.88, 0.92, 0.97, 1.15, 1.30, 1.05])[d.dayofweek]
yearly = 1 + 0.18 * np.sin(2 * np.pi * (d.dayofyear - 80) / 365.25)
dec = np.where(d.month == 12, 1.25, 1.0)
promo = (rng.random(len(d)) < 0.08).astype(int)
sales = (200 + 0.18 * t) * weekly * yearly * dec * (1 + 0.28 * promo) * rng.normal(1, 0.06, len(d))
pd.DataFrame({"date": d, "promotion": promo, "units_sold": sales.round().astype(int)}).to_csv("data/daily_sales.csv", index=False)
print(len(d), "days")
