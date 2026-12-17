import os
import pandas as pd
from ucimlrepo import fetch_ucirepo

os.makedirs("data", exist_ok=True)

concrete = fetch_ucirepo(id=165)
print("=== METADATA ===")
for k, v in concrete.metadata.items():
    print(f"{k}: {v}")

print("\n=== VARIABLES ===")
print(concrete.variables.to_string())

X = concrete.data.features.copy()
y = concrete.data.targets.iloc[:, 0].rename("strength")

expected_cols = [
    "cement",
    "slag",
    "ash",
    "water",
    "superplastic",
    "coarse_agg",
    "fine_agg",
    "age",
]

print("\nOriginal feature columns vs new names:")
for orig, new in zip(X.columns, expected_cols):
    print(f"  {orig}  ->  {new}")

X.columns = expected_cols
df_out = X.assign(strength=y)
df_out.to_csv("data/concrete.csv", index=False)
print("\nSaved data/concrete.csv with shape:", df_out.shape)
