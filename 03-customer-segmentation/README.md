# Project 3: Customer Segmentation (K-Means)

## Business problem
Treating every customer the same wastes marketing budget. This project groups customers by
purchasing behaviour so a retailer can run **targeted campaigns** (loyalty rewards, win-back
offers, premium upsells).

## Dataset
`data/customers.csv`: 2,000 customers (synthetic), RFM-style behavioural features.

| Column | Description |
|---|---|
| `recency_days` | Days since last purchase |
| `frequency_orders` | Number of orders |
| `avg_order_value` | Average basket value |
| `return_rate` | Share of items returned |
| `total_spend` | Frequency x average order value |

## Approach
1. Features are skewed, so apply a **Yeo-Johnson power transform** and standardise.
2. Run K-Means for k = 2 to 8; choose k using the **silhouette score** and the elbow method.
3. Profile each cluster in original units so the business can interpret it.
4. Visualise the segments in 2-D with PCA.

## Results
Silhouette score peaks at **k = 4 (0.353)** (other metrics in `reports/metrics.json`).

| Segment | Customers | Recency (days) | Orders | Avg order | Return rate | Avg spend |
|---|---|---|---|---|---|---|
| **Loyal champions** (1) | 19.2% | 16 | 26.2 | 123 | 3% | 3,172 |
| **Regulars** (0) | 32.2% | 46 | 8.8 | 56 | 6% | 483 |
| **Lapsing / at-risk** (2) | 29.4% | 158 | 2.9 | 40 | 8% | 114 |
| **Big-basket occasional** (3) | 19.2% | 26 | 4.9 | 206 | 13% | 1,009 |

![clustering](reports/clustering_overview.png)

## Recommended actions
- **Loyal champions:** early access, VIP rewards; they are about 19% of customers but the bulk of revenue.
- **Regulars:** nudge toward higher basket value with bundles.
- **Lapsing / at-risk:** win-back discounts before they are lost for good.
- **Big-basket occasional:** high value but a 13% return rate; review product fit and return policy.

## Limitations & next steps
Silhouette of ~0.35 indicates moderately overlapping groups, which is normal for behavioural data.
Next steps: compare with Gaussian Mixture / hierarchical clustering, check segment stability across
random seeds, and track segment migration month to month.

## Reproduce
```bash
pip install -r requirements.txt
python src/generate_data.py && python src/train.py
```

