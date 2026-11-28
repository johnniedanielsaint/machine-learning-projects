# Project 1: Customer Churn Prediction

## Business problem
A telecom company loses revenue every time a customer cancels. Acquiring a new customer costs
far more than retaining one, so the retention team wants to **identify customers likely to
churn** and contact them before they leave.

## Dataset
`data/churn.csv`: 5,000 customers, 33.4% churn rate (synthetic, see root README).

| Column | Description |
|---|---|
| `customer_id` | Unique ID (dropped before modelling) |
| `tenure_months` | Months as a customer |
| `contract` | Month-to-month, One year, Two year |
| `internet_service` | Fiber, DSL, None |
| `tech_support` | Yes, No, No internet |
| `payment_method` | Bank transfer, Card, Electronic check, Mailed check |
| `senior_citizen` | 1 if senior, else 0 |
| `support_calls_last_6m` | Support calls in the last 6 months |
| `monthly_charges`, `total_charges` | Billing amounts (40 `total_charges` values deliberately missing) |
| **`churn`** | **Target:** 1 = customer left |

## Approach
1. Stratified 80/20 train/test split so the churn ratio is preserved.
2. Preprocessing in a single `Pipeline`: median imputation + scaling for numeric features,
   one-hot encoding for categorical features (no leakage from the test set).
3. Compared Logistic Regression, Random Forest and Gradient Boosting with 5-fold stratified CV.
4. Evaluated on the untouched test set; used class weights because churners are the minority.
5. Permutation importance to explain what drives churn.

## Results (test set)
| Model | CV ROC-AUC | Test ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.814** | **0.810** | 0.543 | **0.761** | 0.633 |
| Random Forest | 0.795 | 0.789 | 0.556 | 0.719 | 0.627 |
| Gradient Boosting | 0.801 | 0.793 | 0.652 | 0.560 | 0.602 |

![evaluation](reports/model_evaluation.png)
![importance](reports/feature_importance.png)

## Key findings
- **Tenure and contract type are the strongest drivers.** New customers on month-to-month
  contracts are the highest-risk group, so retention offers should target them first.
- Frequent support calls also raise churn risk; they work as an early-warning signal.
- The simplest model won. Logistic Regression beat the tree ensembles, which is a useful reminder to
  always benchmark a simple model. It is also easier to explain to the business.
- **Trade-off:** the model catches about 76% of churners but roughly 46% of the customers it flags will
  not actually churn. If retention offers are expensive, raise the decision threshold (higher
  precision); if they are cheap, keep it low (higher recall).

## Limitations & next steps
Data is synthetic. With real data I would add a cost-based threshold analysis, calibrate the
probabilities, tune hyperparameters with `RandomizedSearchCV`, and monitor drift after deployment.

## Reproduce
```bash
pip install -r requirements.txt
python src/generate_data.py && python src/train.py
```

