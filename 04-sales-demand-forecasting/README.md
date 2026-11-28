# Sales Demand Forecasting

## Business problem
Over-stocking ties up cash; under-stocking loses sales. A retailer needs a **7-day-ahead
forecast of daily unit sales** to plan inventory and staffing.

## Dataset
`data/daily_sales.csv`: 1,096 days (Jan 2023 to Dec 2025) of synthetic store sales with an upward
trend, weekly and yearly seasonality, a December uplift and random promotions.

| Column | Description |
|---|---|
| `date` | Day |
| `promotion` | 1 if a promotion ran (planned in advance, so legitimately known) |
| `units_sold` | **Target** |

## Approach
1. **Leakage-safe features for a 7-day horizon:** only values available 7+ days earlier are used
   (lags of 7, 14, 21, 28 and 364 days; rolling means computed on data shifted by 7 days), plus calendar
   features and the promotion flag.
2. **Time-based split:** the last 90 days are held out; no random shuffling.
3. Compared against a **seasonal-naive baseline** (same weekday last week), Ridge and Gradient Boosting.

## Results (last 90 days, hold-out)
| Model | MAE (units) | RMSE | MAPE |
|---|---|---|---|
| Seasonal naive baseline | 37.4 | 51.0 | 9.4% |
| **Ridge Regression** | **23.4** | **31.9** | **6.0%** |
| Gradient Boosting | 26.2 | 33.5 | 6.7% |

Ridge cuts forecast error by about 38% (MAE) versus the baseline.

![forecast](reports/forecast_vs_actual.png)
![importance](reports/feature_importance.png)

## Key findings
- Promotions and the same-day-last-year value (`lag_364`) are the most useful signals.
- Beating a naive baseline is the real test in forecasting; both ML models do so clearly.
- The simpler linear model again edged out boosting on this small dataset.

## Limitations & next steps
Single store, synthetic data, one validation window. Next: rolling-origin cross-validation,
prediction intervals, holiday calendars (Nigerian public holidays), and multi-store hierarchical
forecasting.

## Reproduce
```bash
pip install -r requirements.txt
python src/generate_data.py && python src/train.py
```

