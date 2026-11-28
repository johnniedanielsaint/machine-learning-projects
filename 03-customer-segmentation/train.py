"""K-Means customer segmentation with silhouette-based model selection."""
import json, joblib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.preprocessing import PowerTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import PCA

df = pd.read_csv("data/customers.csv")
feats = ["recency_days", "frequency_orders", "avg_order_value", "return_rate"]
X = PowerTransformer().fit_transform(df[feats])   # reduces skew, then standardises

ks = range(2, 9); inertia, sil = [], []
for k in ks:
    km = KMeans(k, n_init=10, random_state=42).fit(X)
    inertia.append(km.inertia_); sil.append(silhouette_score(X, km.labels_))
best_k = list(ks)[int(np.argmax(sil))]
print("silhouette by k:", dict(zip(ks, np.round(sil, 3))), "-> best k =", best_k)
km = KMeans(best_k, n_init=20, random_state=42).fit(X)
df["segment"] = km.labels_

prof = df.groupby("segment").agg(customers=("customer_id", "count"), recency_days=("recency_days", "mean"),
    frequency_orders=("frequency_orders", "mean"), avg_order_value=("avg_order_value", "mean"),
    return_rate=("return_rate", "mean"), total_spend=("total_spend", "mean")).round(2)
prof["share_pct"] = (prof.customers / len(df) * 100).round(1)
prof.to_csv("reports/segment_profile.csv"); print(prof.to_string())
df.to_csv("reports/customers_with_segments.csv", index=False)
json.dump({"best_k": best_k, "silhouette": round(float(max(sil)), 4),
           "davies_bouldin": round(float(davies_bouldin_score(X, km.labels_)), 4),
           "silhouette_by_k": {int(k): round(float(s), 4) for k, s in zip(ks, sil)}}, open("reports/metrics.json", "w"), indent=2)
joblib.dump(km, "reports/kmeans_model.joblib")

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
ax[0].plot(list(ks), inertia, "o-"); ax[0].set(title="Elbow method", xlabel="k", ylabel="Inertia")
ax[1].plot(list(ks), sil, "o-", color="green"); ax[1].axvline(best_k, ls="--", c="r"); ax[1].set(title="Silhouette score", xlabel="k")
pc = PCA(2, random_state=42).fit_transform(X)
sc = ax[2].scatter(pc[:, 0], pc[:, 1], c=km.labels_, cmap="tab10", s=8); ax[2].set(title="Segments in PCA space", xlabel="PC1", ylabel="PC2")
ax[2].legend(*sc.legend_elements(), title="Segment")
plt.tight_layout(); plt.savefig("reports/clustering_overview.png", dpi=130); plt.close()
