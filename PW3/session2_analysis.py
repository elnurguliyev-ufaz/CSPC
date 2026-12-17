import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

if not os.path.exists("heart.csv"):
    print("ERROR: heart.csv not found in PW3.")
    sys.exit(1)

df = pd.read_csv("heart.csv")

g1 = df[df["target"] == 1]["thalach"].dropna()
g0 = df[df["target"] == 0]["thalach"].dropna()

mean1, se1 = g1.mean(), g1.std(ddof=1) / np.sqrt(len(g1))
mean0, se0 = g0.mean(), g0.std(ddof=1) / np.sqrt(len(g0))

t_stat, t_p = stats.ttest_ind(g1, g0, equal_var=False)
u_stat, u_p = stats.mannwhitneyu(g1, g0, alternative="two-sided")

print("=== Task 4: thalach by target ===")
print(f"Disease (target=1, n={len(g1)}): mean = {mean1:.2f}, SE = {se1:.2f}, 95% CI = [{mean1 - 2*se1:.2f}, {mean1 + 2*se1:.2f}]")
print(f"Healthy (target=0, n={len(g0)}): mean = {mean0:.2f}, SE = {se0:.2f}, 95% CI = [{mean0 - 2*se0:.2f}, {mean0 + 2*se0:.2f}]")
print(f"Welch's t-test: t = {t_stat:.4f}, p = {t_p:.4g}")
print(f"Mann-Whitney U: U = {u_stat:.1f}, p = {u_p:.4g}")

fig, ax = plt.subplots(figsize=(6, 5))
groups = ["Healthy (target=0)", "Disease (target=1)"]
means = [mean0, mean1]
ses = [se0, se1]
ax.bar(groups, means, yerr=[2*s for s in ses], capsize=6, alpha=0.8, edgecolor="black")
ax.set_ylabel("Mean thalach (±2 SE ~ 95% CI)")
ax.set_title("Max Heart Rate (thalach) by Heart Disease Status")
plt.tight_layout()
plt.savefig("task4_thalach_groups.png", dpi=150)
plt.close()

r_p, p_p = stats.pearsonr(df["age"], df["thalach"])
r_s, p_s = stats.spearmanr(df["age"], df["thalach"])
print("\n=== Task 5: age vs thalach ===")
print(f"Pearson r = {r_p:.4f} (p = {p_p:.4g}), Spearman rho = {r_s:.4f} (p = {p_s:.4g})")

fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(df["age"], df["thalach"], alpha=0.65, edgecolors="k", linewidths=0.4)
ax.set_xlabel("age")
ax.set_ylabel("thalach")
ax.set_title(f"age vs thalach (r = {r_p:.3f}, rho = {r_s:.3f})")
plt.tight_layout()
plt.savefig("task5_age_thalach.png", dpi=150)
plt.close()

print("\n=== Bonus: Category Entropy ===")
for col in ["target", "sex"]:
    probs = df[col].value_counts(normalize=True)
    h_bits = stats.entropy(probs, base=2)
    print(f"{col}: entropy = {h_bits:.4f} bits, proportions = {probs.to_dict()}")

if os.path.exists("chemicals_cancer.csv"):
    cdf = pd.read_csv("chemicals_cancer.csv")
    print("\n=== Task 6: Naive Associations with malignancy ===")
    for col in ["benzene", "cadmium", "pollution_index", "age"]:
        r_val, p_val = stats.pearsonr(cdf[col], cdf["malignancy"])
        rho_val, prho_val = stats.spearmanr(cdf[col], cdf["malignancy"])
        print(f"  {col:16s}: Pearson r = {r_val:.4f} (p = {p_val:.4g}), Spearman rho = {rho_val:.4f} (p = {prho_val:.4g})")

    sub = cdf[(cdf["pollution_index"] > 45) & (cdf["pollution_index"] < 55)]
    print(f"\n=== Task 7: Controlling pollution_index (45 < pollution_index < 55), n={len(sub)} ===")
    for col in ["benzene", "cadmium"]:
        r_sub, p_sub = stats.pearsonr(sub[col], sub["malignancy"])
        print(f"  {col:16s}: Pearson r = {r_sub:.4f} (p = {p_sub:.4g})")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    axes[0].scatter(cdf["cadmium"], cdf["malignancy"], alpha=0.4, s=15)
    axes[0].set_title("Naive: cadmium vs malignancy")
    axes[0].set_xlabel("cadmium")
    axes[0].set_ylabel("malignancy")

    axes[1].scatter(sub["benzene"], sub["malignancy"], alpha=0.7, s=25, color="tab:orange")
    axes[1].set_title("Controlled (45<pollution<55): benzene vs malignancy")
    axes[1].set_xlabel("benzene")
    axes[1].set_ylabel("malignancy")
    plt.tight_layout()
    plt.savefig("task7_confounder_check.png", dpi=150)
    plt.close()
else:
    print("\nNOTE: chemicals_cancer.csv not found in PW3 yet.")
