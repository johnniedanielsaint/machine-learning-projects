# Project 2: Lagos House Price Prediction

## Business problem
Property buyers, agents and investors in Lagos struggle to judge whether a listing is fairly
priced. This project builds a model that **estimates a property's price (NGN millions)** from
its location, size and features, giving a data-driven starting point for negotiation.

## Dataset
`data/lagos_houses.csv`: 3,000 listings across 9 Lagos areas (synthetic; prices are illustrative
and are **not** real market data).

| Column | Description |
|---|---|
| `location` | Victoria Island, Ikoyi, Lekki Phase 1, Lekki (Ajah), Ikeja GRA, Yaba, Surulere, Ikorodu, Maryland |
| `property_type` | Flat/Apartment, Terraced duplex, Detached house |
| `bedrooms`, `bathrooms` | Counts |
| `size_sqm` | Floor area (60 values deliberately missing) |
| `property_age_years` | Age of the building |
| `has_generator`, `has_security` | 1 = yes |
| `distance_to_main_road_km` | Distance to nearest main road |
| **`price_ngn_million`** | **Target** |

## Approach
1. Prices are right-skewed (median ≈ ₦114m, max ≈ ₦2bn), so models are trained on
   **log(price)** and predictions are converted back (`TransformedTargetRegressor`).
2. Preprocessing pipeline: median imputation, scaling, one-hot encoding.
3. Compared a median baseline, Ridge, Random Forest and Gradient Boosting using 5-fold CV.
4. Reported MAE, RMSE, R² and MAPE on a held-out 20% test set.

## Results (test set)
| Model | CV R² | Test R² | MAE (₦m) | MAPE |
|---|---|---|---|---|
| Baseline (median) | -0.13 | -0.12 | 122.8 | 80.3% |
| **Ridge Regression** | **0.954** | **0.962** | **20.1** | **10.2%** |
| Gradient Boosting | 0.939 | 0.948 | 22.8 | 11.3% |
| Random Forest | 0.917 | 0.937 | 26.3 | 13.1% |

![evaluation](reports/model_evaluation.png)
![importance](reports/feature_importance.png)

## Key findings
- **Location is the biggest price driver**, followed by floor area and property type.
- The log transform matters: price is multiplicative in nature (location x size x type), which a linear
  model on log-price captures well. That is why Ridge beat the tree models here.
- Features like generator and security have small but consistent effects.

## Limitations & next steps
Because the data is synthetic and built with a log-linear structure, the near-perfect linear fit is
expected and would not carry over to real listings. With real scraped data (e.g. from property
portals) I would expect more noise, add neighbourhood-level features and test tree ensembles again.

## Reproduce
```bash
pip install -r requirements.txt
python src/generate_data.py && python src/train.py
```

