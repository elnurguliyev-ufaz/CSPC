import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)

# B1. Load and hide labels
wine = load_wine(as_frame=True)
X = wine.data
cultivar = wine.target

print("=== B1: Wine DESCR ===")
print(wine.DESCR)

desc = X.describe().T
desc["range"] = desc["max"] - desc["min"]
print("=== X.describe() with range ===")
print(desc[["count", "mean", "std", "min", "max", "range"]].to_string())

# B2. PCA on raw data
pca_raw = PCA(n_components=None)
pca_raw.fit(X)
pc1_loadings = pd.Series(pca_raw.components_[0], index=X.columns).sort_values(key=abs, ascending=False)
print("\n=== B2: Raw PCA ===")
print(f"PC1 explained variance ratio: {pca_raw.explained_variance_ratio_[0]:.6f}")
print("PC1 loadings (sorted by |weight|):")
print(pc1_loadings.to_string())

# B3. Scale, then PCA again
scaler = StandardScaler(with_mean=True, with_std=True)
Z = scaler.fit_transform(X)
print("\n=== B3: Scaled Data & PCA ===")
print("Z column means (max abs):", np.max(np.abs(Z.mean(axis=0))))
print("Z column stds (min/max):", Z.std(axis=0).min(), Z.std(axis=0).max())

pca_scaled = PCA(n_components=None)
Z_pca = pca_scaled.fit_transform(Z)
evr = pca_scaled.explained_variance_ratio_
cum_evr = np.cumsum(evr)

evr_df = pd.DataFrame({
    "PC": [f"PC{i+1}" for i in range(len(evr))],
    "explained_variance_ratio": evr,
    "cumulative_variance": cum_evr,
})
print(evr_df.to_string(index=False))

n_90 = int(np.searchsorted(cum_evr, 0.90) + 1)
print(f"Components needed for >=90% variance: {n_90} (cum={cum_evr[n_90-1]:.4f})")
print(f"PC1-PC2 cumulative variance: {cum_evr[1]:.4f}")

loadings_12 = pd.DataFrame({
    "PC1": pca_scaled.components_[0],
    "PC2": pca_scaled.components_[1],
}, index=X.columns).sort_values(by="PC1", ascending=False)
print("\nPC1 & PC2 loadings on scaled data (sorted by PC1):")
print(loadings_12.to_string())

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
x_pcs = np.arange(1, len(evr) + 1)
axes[0].bar(x_pcs, evr, alpha=0.75, label="Each PC")
axes[0].plot(x_pcs, cum_evr, marker="o", color="tab:red", label="Cumulative")
axes[0].axhline(0.90, color="green", linestyle="--", label="90% threshold")
axes[0].set_xticks(x_pcs)
axes[0].set_xlabel("Principal Component")
axes[0].set_ylabel("Explained Variance Ratio")
axes[0].set_title("Scaled Wine PCA Scree Plot")
axes[0].legend()

axes[1].scatter(Z_pca[:, 0], Z_pca[:, 1], alpha=0.75, s=28, color="tab:blue")
axes[1].set_xlabel(f"PC1 ({evr[0]*100:.1f}%)")
axes[1].set_ylabel(f"PC2 ({evr[1]*100:.1f}%)")
axes[1].set_title("PC1 vs PC2 (Unlabelled)")
plt.tight_layout()
plt.savefig("figures/B3_pca_scree_and_scatter.png", dpi=150)
plt.close()

# B4. K-Means
print("\n=== B4: K-Means ===")
for rs in range(8):
    km_tmp = KMeans(n_clusters=3, init="k-means++", n_init=1, max_iter=300, random_state=rs)
    km_tmp.fit(Z)
    print(f"  k=3, n_init=1, random_state={rs} -> inertia={km_tmp.inertia_:.4f}")

inertias = []
for k in range(1, 11):
    km_k = KMeans(n_clusters=k, init="k-means++", n_init=10, max_iter=300, random_state=0)
    km_k.fit(Z)
    inertias.append(km_k.inertia_)
    print(f"  k={k:2d} (n_init=10, rs=0) -> inertia={km_k.inertia_:.4f}")

fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.plot(range(1, 11), inertias, marker="o")
ax.set_xticks(range(1, 11))
ax.set_xlabel("Number of clusters k")
ax.set_ylabel("Inertia (W)")
ax.set_title("Elbow Curve for K-Means on Scaled Wine Data")
plt.tight_layout()
plt.savefig("figures/B4_kmeans_elbow.png", dpi=150)
plt.close()

# B5. What are the clusters?
chosen_k = 3
km = KMeans(n_clusters=chosen_k, init="k-means++", n_init=10, max_iter=300, random_state=0)
labels_scaled = km.fit_predict(Z)
print("\n=== B5: Cluster Sizes & Centres (k=3) ===")
print("Cluster counts (np.bincount):", np.bincount(labels_scaled))
centers_real = pd.DataFrame(
    scaler.inverse_transform(km.cluster_centers_),
    columns=X.columns,
)
centers_real.index.name = "cluster"
print("Cluster centres in original units:")
print(centers_real.to_string())

fig, ax = plt.subplots(figsize=(6.5, 5.0))
sc = ax.scatter(Z_pca[:, 0], Z_pca[:, 1], c=labels_scaled, cmap="viridis", alpha=0.85, s=32)
ax.set_xlabel(f"PC1 ({evr[0]*100:.1f}%)")
ax.set_ylabel(f"PC2 ({evr[1]*100:.1f}%)")
ax.set_title("PC1 vs PC2 Coloured by K-Means Cluster (k=3)")
plt.colorbar(sc, ax=ax, label="Cluster")
plt.tight_layout()
plt.savefig("figures/B5_pca_clusters.png", dpi=150)
plt.close()

# B6. The reveal
print("\n=== B6: Cultivar Comparison & Agreement ===")
km_raw = KMeans(n_clusters=3, init="k-means++", n_init=10, max_iter=300, random_state=0)
labels_raw = km_raw.fit_predict(X)

km_pc2 = KMeans(n_clusters=3, init="k-means++", n_init=10, max_iter=300, random_state=0)
labels_pc2 = km_pc2.fit_predict(Z_pca[:, :2])

def agreement_score(true_y, cl_labels):
    ct = pd.crosstab(true_y, cl_labels)
    return ct, float(ct.max(axis=0).sum() / len(true_y))

ct_s, agr_s = agreement_score(cultivar, labels_scaled)
ct_r, agr_r = agreement_score(cultivar, labels_raw)
ct_p, agr_p = agreement_score(cultivar, labels_pc2)

print("Crosstab (Scaled Z):\n", ct_s)
print("\nCrosstab (Raw X):\n", ct_r)
print("\nCrosstab (Scaled PC1-PC2):\n", ct_p)

agr_df = pd.DataFrame([
    {"version": "scaled_data (Z, 13 features)", "agreement": round(agr_s, 4)},
    {"version": "raw_unscaled_data (X, 13 features)", "agreement": round(agr_r, 4)},
    {"version": "scaled_pc1_pc2 (2 components)", "agreement": round(agr_p, 4)},
])
print("\nAgreement table:\n", agr_df.to_string(index=False))
agr_df.to_csv("results/B_agreement.csv", index=False)

# Bonus: Supervised KNN with and without PCA
print("\n=== Bonus: Supervised KNN on Wine (test_size=0.25, rs=42, stratified) ===")
Xw_train, Xw_test, cw_train, cw_test = train_test_split(
    X, cultivar, test_size=0.25, random_state=42, stratify=cultivar
)
pipe_knn_full = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)).fit(Xw_train, cw_train)
pipe_knn_pca2 = make_pipeline(StandardScaler(), PCA(n_components=2), KNeighborsClassifier(n_neighbors=5)).fit(Xw_train, cw_train)
print(f"Supervised KNN (StandardScaler + KNN(5)): test_acc = {pipe_knn_full.score(Xw_test, cw_test):.4f}")
print(f"Supervised KNN (StandardScaler + PCA(2) + KNN(5)): test_acc = {pipe_knn_pca2.score(Xw_test, cw_test):.4f}")
