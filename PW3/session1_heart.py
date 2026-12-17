import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

if not os.path.exists("heart.csv"):
    if os.path.exists("archive.zip"):
        import zipfile
        with zipfile.ZipFile("archive.zip", "r") as z:
            z.extractall(".")
    for cand in ["Heart_disease_cleveland_new.csv", os.path.expanduser("~/Downloads/Heart_disease_cleveland_new.csv")]:
        if os.path.exists(cand):
            os.replace(cand, "heart.csv")
            break

if not os.path.exists("heart.csv"):
    print("ERROR: heart.csv not found in PW3.")
    sys.exit(1)

df = pd.read_csv("heart.csv")
print("Shape:", df.shape)
print(df.head())

cols = ["age", "chol", "trestbps", "thalach"]
print("\nSummary statistics:")
print(df[cols].describe())

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for ax, col in zip(axes.flat, cols):
    ax.hist(df[col].dropna(), bins=20, edgecolor="black", alpha=0.75)
    ax.set_title(f"Histogram of {col}")
    ax.set_xlabel(col)
    ax.set_ylabel("Count")
plt.tight_layout()
plt.savefig("session1_distributions.png", dpi=150)
plt.close()

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
print("\nShapiro-Wilk normality test (alpha = 0.05):")
for ax, col in zip(axes.flat, cols):
    s = df[col].dropna()
    stats.probplot(s, dist="norm", plot=ax)
    ax.set_title(f"Q-Q Plot: {col}")
    w, p = stats.shapiro(s)
    verdict = "Not normal (reject H0)" if p < 0.05 else "Approximately normal (fail to reject H0)"
    print(f"  {col:10s}: W = {w:.4f}, p = {p:.4g} -> {verdict}")
plt.tight_layout()
plt.savefig("session1_qq.png", dpi=150)
plt.close()
print("\nSaved session1_distributions.png and session1_qq.png")
