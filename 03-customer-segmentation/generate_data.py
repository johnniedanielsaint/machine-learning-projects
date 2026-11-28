"""Generate synthetic retail customer behaviour data (seeded, reproducible)."""
import numpy as np, pandas as pd
rng = np.random.default_rng(11)
groups = [  # share, recency(days), frequency, avg_order_value, return_rate
    (0.18, 15, 28, 120, 0.03),   # loyal high spenders
    (0.32, 45, 9, 55, 0.06),     # regulars
    (0.30, 160, 3, 40, 0.08),    # lapsing
    (0.20, 25, 5, 210, 0.12)]    # big-basket occasional
rows = []
for share, rec, fr, aov, rr in groups:
    k = int(2000 * share)
    rows.append(pd.DataFrame({
        "recency_days": rng.gamma(6, rec / 6, k).clip(1, 365).round(),
        "frequency_orders": rng.poisson(fr, k).clip(1),
        "avg_order_value": rng.gamma(10, aov / 10, k).round(2),
        "return_rate": rng.beta(2, 2 / rr - 2, k).round(3)}))
df = pd.concat(rows, ignore_index=True).sample(frac=1, random_state=1).reset_index(drop=True)
df.insert(0, "customer_id", [f"CUST{i:04d}" for i in range(len(df))])
df["total_spend"] = (df.frequency_orders * df.avg_order_value).round(2)
df.to_csv("data/customers.csv", index=False); print(df.shape)
