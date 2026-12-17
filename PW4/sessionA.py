import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.inspection import permutation_importance

os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)

# A2. Clean and look
df_raw = pd.read_csv("data/concrete.csv")
print("=== A2: Cleaning & Summary ===")
print("Raw shape:", df_raw.shape)
print("Duplicate rows:", int(df_raw.duplicated().sum()))
print("Missing values per column:\n", df_raw.isna().sum())

df = df_raw.drop_duplicates().reset_index(drop=True)
print("Cleaned shape:", df.shape)
print("\nDescribe cleaned dataset:\n", df.describe().to_string())

feature_cols = [
    "cement",
    "slag",
    "ash",
    "water",
    "superplastic",
    "coarse_agg",
    "fine_agg",
    "age",
]
X = df[feature_cols]
y = df["strength"]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].scatter(df["cement"], df["strength"], alpha=0.55, s=18)
axes[0].set_xlabel("cement (kg/m^3)")
axes[0].set_ylabel("strength (MPa)")
axes[0].set_title("Strength vs Cement")

axes[1].scatter(df["age"], df["strength"], alpha=0.55, s=18, color="tab:orange")
axes[1].set_xlabel("age (days)")
axes[1].set_ylabel("strength (MPa)")
axes[1].set_title("Strength vs Age")
plt.tight_layout()
plt.savefig("figures/A2_strength_vs_inputs.png", dpi=150)
plt.close()

# A3. Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("\n=== A3: Train/Test Split ===")
print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")

# A4. Linear regression
lin = LinearRegression(fit_intercept=True)
lin.fit(X_train, y_train)
y_train_pred = lin.predict(X_train)
y_test_pred = lin.predict(X_test)

def adj_r2(r2_val, n_obs, n_feat):
    return 1.0 - (1.0 - r2_val) * (n_obs - 1) / (n_obs - n_feat - 1)

n_tr, p_tr = X_train.shape
tr_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
te_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
te_mae = mean_absolute_error(y_test, y_test_pred)
tr_r2 = r2_score(y_train, y_train_pred)
tr_r2_adj = adj_r2(tr_r2, n_tr, p_tr)
te_r2 = r2_score(y_test, y_test_pred)

print("\n=== A4: Linear Regression ===")
print(f"Intercept: {lin.intercept_:.4f}")
for col, coef in zip(feature_cols, lin.coef_):
    print(f"  {col:14s}: {coef:+.6f}")
print(
    f"Train RMSE: {tr_rmse:.4f} | Test RMSE: {te_rmse:.4f} | Test MAE: {te_mae:.4f} | "
    f"Train R2: {tr_r2:.4f} | Train Adj R2: {tr_r2_adj:.4f} | Test R2: {te_r2:.4f}"
)

residuals_test = y_test - y_test_pred
fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.scatter(X_test["age"], residuals_test, alpha=0.65, s=22)
ax.axhline(0, color="red", linestyle="--", linewidth=1)
ax.set_xscale("log")
ax.set_xlabel("age (days, log scale)")
ax.set_ylabel("residual: y_test - y_pred (MPa)")
ax.set_title("Linear Regression Test Residuals vs Age (log scale)")
plt.tight_layout()
plt.savefig("figures/A4_residuals_age_log.png", dpi=150)
plt.close()

# A5. Polynomial regression
print("\n=== A5: Polynomial Regression (degrees 1..4) ===")
poly_rows = []
for deg in [1, 2, 3, 4]:
    pipe = make_pipeline(
        PolynomialFeatures(degree=deg, include_bias=False),
        StandardScaler(),
        LinearRegression(),
    )
    pipe.fit(X_train, y_train)
    p_feat = pipe[0].n_output_features_
    r_tr = np.sqrt(mean_squared_error(y_train, pipe.predict(X_train)))
    r_te = np.sqrt(mean_squared_error(y_test, pipe.predict(X_test)))
    r2_tr = r2_score(y_train, pipe.predict(X_train))
    r2_adj = adj_r2(r2_tr, n_tr, p_feat) if (n_tr - p_feat - 1) > 0 else np.nan
    r2_te = r2_score(y_test, pipe.predict(X_test))
    poly_rows.append((deg, p_feat, r_tr, r_te, r2_tr, r2_adj, r2_te))
    print(
        f"deg={deg} | p={p_feat:4d} | train_RMSE={r_tr:7.4f} | test_RMSE={r_te:7.4f} | "
        f"train_R2={r2_tr:7.4f} | adj_R2={r2_adj:7.4f} | test_R2={r2_te:7.4f}"
    )

pd.DataFrame(
    poly_rows,
    columns=["degree", "p_features", "train_rmse", "test_rmse", "train_r2", "train_adj_r2", "test_r2"],
).to_csv("results/A5_poly_results.csv", index=False)

# A6. Classification: KNN & Decision Tree
y_class = (df["strength"] >= 40).astype(int)
print("\n=== A6: Classification (>= 40 MPa) ===")
print("Class proportions:\n", y_class.value_counts(normalize=True))

Xc_train, Xc_test, c_train, c_test = train_test_split(
    X, y_class, test_size=0.2, random_state=42, stratify=y_class
)

k_values = [1, 3, 5, 7, 15, 25, 51, 101]
k_tr_acc, k_te_acc = [], []
for k in k_values:
    knn_pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    knn_pipe.fit(Xc_train, c_train)
    k_tr_acc.append(knn_pipe.score(Xc_train, c_train))
    k_te_acc.append(knn_pipe.score(Xc_test, c_test))
    print(f"K={k:3d} | train_acc={k_tr_acc[-1]:.4f} | test_acc={k_te_acc[-1]:.4f}")

fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.plot(k_values, k_tr_acc, marker="o", label="Train accuracy")
ax.plot(k_values, k_te_acc, marker="s", label="Test accuracy")
ax.set_xscale("log")
ax.set_xticks(k_values)
ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
ax.set_xlabel("K (number of neighbours, log scale)")
ax.set_ylabel("Accuracy")
ax.set_title("KNN Accuracy vs K (Scaled)")
ax.legend()
plt.tight_layout()
plt.savefig("figures/A6_knn_k_sweep.png", dpi=150)
plt.close()

best_k = 7
knn_scaled = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=best_k)).fit(Xc_train, c_train)
knn_unscaled = KNeighborsClassifier(n_neighbors=best_k).fit(Xc_train, c_train)
print(
    f"At K={best_k}: scaled test_acc={knn_scaled.score(Xc_test, c_test):.4f}, "
    f"unscaled test_acc={knn_unscaled.score(Xc_test, c_test):.4f}"
)

seed_accs = []
for rs in [0, 1, 2, 3, 4]:
    Xtr_s, Xte_s, ctr_s, cte_s = train_test_split(
        X, y_class, test_size=0.2, random_state=rs, stratify=y_class
    )
    m_s = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=best_k)).fit(Xtr_s, ctr_s)
    acc_s = m_s.score(Xte_s, cte_s)
    seed_accs.append(acc_s)
    print(f"  random_state={rs}: test_acc={acc_s:.4f}")
print(
    f"5-split KNN test_acc: mean={np.mean(seed_accs):.4f}, std={np.std(seed_accs):.4f}, "
    f"range=[{np.min(seed_accs):.4f}, {np.max(seed_accs):.4f}]"
)

depths = [1, 2, 3, 4, 5, 6, 8, None]
d_leaves, d_tr_acc, d_te_acc = [], [], []
for d in depths:
    clf = DecisionTreeClassifier(criterion="entropy", max_depth=d, min_samples_leaf=1, random_state=0)
    clf.fit(Xc_train, c_train)
    d_leaves.append(clf.get_n_leaves())
    d_tr_acc.append(clf.score(Xc_train, c_train))
    d_te_acc.append(clf.score(Xc_test, c_test))
    print(
        f"max_depth={str(d):4s} | leaves={d_leaves[-1]:3d} | "
        f"train_acc={d_tr_acc[-1]:.4f} | test_acc={d_te_acc[-1]:.4f}"
    )

fig, ax = plt.subplots(figsize=(6.5, 4.5))
d_labels = [str(d) for d in depths]
x_idx = np.arange(len(depths))
ax.plot(x_idx, d_tr_acc, marker="o", label="Train accuracy")
ax.plot(x_idx, d_te_acc, marker="s", label="Test accuracy")
ax.set_xticks(x_idx)
ax.set_xticklabels(d_labels)
ax.set_xlabel("max_depth")
ax.set_ylabel("Accuracy")
ax.set_title("Decision Tree Accuracy vs max_depth")
ax.legend()
plt.tight_layout()
plt.savefig("figures/A6_tree_depth_sweep.png", dpi=150)
plt.close()

chosen_depth = 5
tree_chosen = DecisionTreeClassifier(
    criterion="entropy", max_depth=chosen_depth, min_samples_leaf=1, random_state=0
).fit(Xc_train, c_train)
print(f"\nTop 2 levels of Decision Tree (max_depth={chosen_depth}):")
print(export_text(tree_chosen, feature_names=feature_cols, max_depth=2))

# A7. Metrics & thresholds
print("\n=== A7: Metrics & Thresholds ===")
metrics_rows = []
for name, mdl in [(f"KNN(K={best_k})", knn_scaled), (f"Tree(depth={chosen_depth})", tree_chosen)]:
    pred = mdl.predict(Xc_test)
    tn, fp, fn, tp = confusion_matrix(c_test, pred).ravel()
    acc = accuracy_score(c_test, pred)
    prec = precision_score(c_test, pred)
    rec = recall_score(c_test, pred)
    f1 = f1_score(c_test, pred)
    metrics_rows.append({
        "model": name,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    })
    print(f"{name:18s} | TP={tp:2d} FP={fp:2d} FN={fn:2d} TN={tn:2d} | acc={acc:.4f} prec={prec:.4f} rec={rec:.4f} f1={f1:.4f}")

pd.DataFrame(metrics_rows).to_csv("results/A_metrics.csv", index=False)

proba_tree = tree_chosen.predict_proba(Xc_test)[:, 1]
print("\nThreshold sweep on Decision Tree (predict_proba >= t):")
for t in [0.3, 0.5, 0.7, 0.9]:
    p_t = (proba_tree >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(c_test, p_t).ravel()
    prec = precision_score(c_test, p_t, zero_division=0)
    rec = recall_score(c_test, p_t, zero_division=0)
    print(f"  t={t:.1f} -> CM=[[TN={tn:2d}, FP={fp:2d}], [FN={fn:2d}, TP={tp:2d}]] | precision={prec:.4f} | recall={rec:.4f}")

# A8. Feature importance & Bonus
print("\n=== A8: Feature Importance ===")
std_pipe = make_pipeline(StandardScaler(), LinearRegression()).fit(X_train, y_train)
std_coefs = std_pipe[-1].coef_
tree_imp = tree_chosen.feature_importances_
perm_knn = permutation_importance(knn_scaled, Xc_test, c_test, scoring="f1", n_repeats=20, random_state=0)
perm_tree = permutation_importance(tree_chosen, Xc_test, c_test, scoring="f1", n_repeats=20, random_state=0)

imp_df = pd.DataFrame({
    "feature": feature_cols,
    "raw_coef": lin.coef_,
    "std_coef": std_coefs,
    "tree_importance": tree_imp,
    "knn_perm_f1": perm_knn.importances_mean,
    "tree_perm_f1": perm_tree.importances_mean,
})
print(imp_df.to_string(index=False))
imp_df.to_csv("results/A8_feature_importance.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
axes[0].barh(feature_cols, std_coefs)
axes[0].axvline(0, color="black", linewidth=0.8)
axes[0].set_title("Standardised Linear Coef (MPa / SD)")

axes[1].barh(feature_cols, tree_imp, color="tab:green")
axes[1].set_title("Decision Tree Importance")

axes[2].barh(feature_cols, perm_knn.importances_mean, color="tab:purple")
axes[2].set_title("KNN Permutation Importance (F1 drop)")
plt.tight_layout()
plt.savefig("figures/A8_feature_importances.png", dpi=150)
plt.close()

# Bonus: physics features (log(age) and w/b)
print("\n=== Bonus: Physics Features (log(age), w/b) ===")
X_log_age = X.copy()
X_log_age["age"] = np.log(X_log_age["age"])
Xtr1, Xte1, ytr1, yte1 = train_test_split(X_log_age, y, test_size=0.2, random_state=42)
m1 = LinearRegression().fit(Xtr1, ytr1)
print(f"With log(age) only (p={Xtr1.shape[1]}): test_R2 = {r2_score(yte1, m1.predict(Xte1)):.4f}")

X_wb = X_log_age.copy()
binder = (X_wb["cement"] + X_wb["slag"] + X_wb["ash"]).replace(0, np.nan)
X_wb["water"] = X_wb["water"] / binder
X_wb = X_wb.rename(columns={"water": "w_over_b"})
Xtr2, Xte2, ytr2, yte2 = train_test_split(X_wb, y, test_size=0.2, random_state=42)
m2 = LinearRegression().fit(Xtr2, ytr2)
print(f"With log(age) + w/b (p={Xtr2.shape[1]}): test_R2 = {r2_score(yte2, m2.predict(Xte2)):.4f}")
