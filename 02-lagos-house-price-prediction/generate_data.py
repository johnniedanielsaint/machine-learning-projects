"""Generate a synthetic Lagos property listing dataset (seeded, reproducible).
Prices are illustrative, NOT real market data."""
import numpy as np, pandas as pd
rng = np.random.default_rng(7)
n = 3000
loc_base = {"Victoria Island": 4.2, "Ikoyi": 4.6, "Lekki Phase 1": 3.4, "Lekki (Ajah)": 2.0,
            "Ikeja GRA": 3.0, "Yaba": 1.9, "Surulere": 1.5, "Ikorodu": 0.9, "Maryland": 1.8}
loc = rng.choice(list(loc_base), n, p=[.10, .06, .13, .17, .09, .13, .13, .10, .09])
ptype = rng.choice(["Flat/Apartment", "Terraced duplex", "Detached house"], n, p=[.55, .27, .18])
bed = np.clip(np.where(ptype == "Flat/Apartment", rng.integers(1, 4, n),
              np.where(ptype == "Terraced duplex", rng.integers(3, 5, n), rng.integers(4, 7, n))), 1, 6)
bath = np.clip(bed + rng.integers(-1, 2, n), 1, 7)
size = (bed * rng.uniform(28, 45, n) + rng.normal(0, 10, n)).clip(30).round(1)
age = rng.integers(0, 31, n)
gen = rng.choice([0, 1], n, p=[.4, .6]); sec = rng.choice([0, 1], n, p=[.35, .65])
road = rng.exponential(1.2, n).round(2)

lp = (np.log(np.array([loc_base[l] for l in loc]) * 20)   # base price in NGN millions
      + 0.0075 * size + 0.05 * bath - 0.012 * age + 0.07 * gen + 0.10 * sec - 0.04 * road
      + np.select([ptype == "Terraced duplex", ptype == "Detached house"], [0.35, 0.75], 0)
      + rng.normal(0, 0.12, n))
price = np.exp(lp).round(1)
df = pd.DataFrame({"location": loc, "property_type": ptype, "bedrooms": bed, "bathrooms": bath,
    "size_sqm": size, "property_age_years": age, "has_generator": gen, "has_security": sec,
    "distance_to_main_road_km": road, "price_ngn_million": price})
df.loc[rng.choice(n, 60, replace=False), "size_sqm"] = np.nan
df.to_csv("data/lagos_houses.csv", index=False)
print(df.shape, df.price_ngn_million.describe().round(1).to_dict())
