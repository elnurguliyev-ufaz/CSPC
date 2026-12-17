# Practical Work 4 — Machine Learning: Supervised and Unsupervised

## Overview
This practical work applies supervised and unsupervised machine learning workflows to two real datasets in `~/Documents/L1/CSPC/PW4/` and automates execution with Snakemake:
- **Session A:** UCI Concrete Compressive Strength (`id=165`, Yeh, 1998) — data cleaning, train/test split, linear and polynomial regression, KNN and Decision Tree classification (`strength >= 40 MPa`), threshold trade-offs, feature importance, and physics-informed features.
- **Session B:** UCI Wine dataset (`load_wine`, Forina et al.) — raw vs. standardised PCA, K-Means clustering, cultivar agreement evaluation, Snakemake pipeline automation, and supervised vs. unsupervised comparison.

---

## Session A: Concrete Compressive Strength

### A1. Variables and Units
- `cement`: $\text{kg/m}^3$ (input)
- `slag` (blast furnace slag): $\text{kg/m}^3$ (input)
- `ash` (fly ash): $\text{kg/m}^3$ (input)
- `water`: $\text{kg/m}^3$ (input)
- `superplastic` (superplasticizer): $\text{kg/m}^3$ (input)
- `coarse_agg` (coarse aggregate): $\text{kg/m}^3$ (input)
- `fine_agg` (fine aggregate): $\text{kg/m}^3$ (input)
- `age`: $\text{days}$ (input)
- `strength` (concrete compressive strength): $\text{MPa}$ (target)

### A2. Cleaning and Exploratory Plots
- Raw dataset shape: `(1030, 9)`.
- Duplicate rows found: `25`; missing values per column: `0` across all columns. After removing duplicates and resetting the index, the cleaned dataset has `(1005, 9)` rows.
- **Why duplicate rows matter before train/test split:** If identical rows appear in both the training and test sets, the model sees near-identical test examples during training (**data leakage**), causing overly optimistic test metrics that do not reflect generalisation to genuinely new mixes.
- **Numerical scales:** `coarse_agg` (up to `1145.0`), `fine_agg` (up to `992.6`), `cement` (up to `540.0`), and `age` (up to `365.0`) have much larger numerical ranges/magnitudes than `superplastic` (up to `32.2`) or `water` (121.8–247.0).
- **Strength vs. cement and age (`figures/A2_strength_vs_inputs.png`):** Compressive strength shows a general upward trend with higher `cement` content (with wide spread due to other mix variables and curing age) and rises steeply during early curing `age` (first ~28–56 days) before flattening at later ages.

### A3. Train / Test Split
- Using `train_test_split(..., test_size=0.2, random_state=42)` on the 1005 cleaned rows gives `X_train` with `(804, 8)` and `X_test` with `(201, 8)`.

### A4. Linear Regression
- **Fitted equation (in MPa):**
  $$\widehat{\text{strength}} = -23.3893 + 0.116667\,\text{cement} + 0.098066\,\text{slag} + 0.084585\,\text{ash} - 0.131391\,\text{water} + 0.331480\,\text{superplastic} + 0.015522\,\text{coarse\_agg} + 0.020649\,\text{fine\_agg} + 0.110642\,\text{age}$$

| Train RMSE (MPa) | Test RMSE (MPa) | Test MAE (MPa) | Train $R^2$ | Train Adjusted $R^2$ | Test $R^2$ |
| --- | --- | --- | --- | --- | --- |
| 10.0018 | 11.1913 | 8.8953 | 0.6099 | 0.6059 | 0.5802 |

- **Residuals vs. log(age) (`figures/A4_residuals_age_log.png`):** A systematic curved/non-random pattern remains across `age` (under-predicting at very young/intermediate curing ages and showing non-constant spread), indicating that strength growth with curing age is non-linear rather than strictly linear in raw days.

### A5. Polynomial Regression (Degrees 1–4)

| Degree | Features $p$ | Train RMSE | Test RMSE | Train $R^2$ | Train Adjusted $R^2$ | Test $R^2$ |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 8 | 10.0018 | 11.1913 | 0.6099 | 0.6059 | 0.5802 |
| 2 | 44 | 6.9892 | 8.3080 | 0.8095 | 0.7984 | 0.7686 |
| 3 | 164 | 4.3961 | 5.9569 | 0.9246 | 0.9053 | 0.8811 |
| 4 | 494 | 2.1466 | 98.9442 | 0.9820 | 0.9533 | -31.8164 |

- **Choice of degree:** **Degree 3** gives the lowest test RMSE (`5.9569 MPa`) and highest test $R^2$ (`0.8811`), capturing non-linear interactions among mix ingredients and age without collapsing on unseen data.
- **What happens at degree 4 & whether Adjusted $R^2$ protects you:** With $p = 494$ features against $n = 804$ training rows, degree 4 overfits training noise (`Train RMSE = 2.1466`, `Train R2 = 0.9820`) and fails catastrophically on test data (`Test RMSE = 98.9442`, `Test R2 = -31.8164`). Adjusted $R^2$ (`0.9533`) is computed on the training set and penalises feature count heuristically, so it does not prevent severe test-set overfitting on its own.

### A6. Classification: K-Nearest Neighbours and Decision Tree (`strength >= 40 MPa`)
- Class proportions (`y_class`): `0` (`< 40 MPa`) = `0.6418`, `1` (`>= 40 MPa`) = `0.3582` (stratified split `test_size=0.2, random_state=42`).
- **KNN sweep (`figures/A6_knn_k_sweep.png`):** Across $K \in \{1, 3, 5, 7, 15, 25, 51, 101\}$, $K=1$ memorises training points (`train_acc = 0.9975`, `test_acc = 0.8308`), while $K=7$ achieves a strong balance (`train_acc = 0.8930`, `test_acc = 0.8358`). At $K=7$, scaling improves test accuracy from `0.8209` (unscaled) to `0.8358` (scaled). Across five splits (`random_state=0..4`), test accuracy has mean `0.8229`, std `0.0185`, and range `[0.8010, 0.8507]`; because the split-to-split std is `~0.0185`, small differences around `0.01–0.02` should be interpreted cautiously.
- **Decision Tree sweep (`figures/A6_tree_depth_sweep.png`):** As `max_depth` increases from `1` (`2` leaves, train `0.7550`, test `0.7015`) to `None` (`80` leaves, train `0.9975`, test `0.8806`), the train–test accuracy gap widens as the tree grows deeper. Choosing `max_depth=5` (`26` leaves, train `0.8893`, test `0.8458`) keeps strong test performance while remaining readable compared to an 80-leaf unlimited tree (which risks overfitting noisy leaves).
- **Root question & physical sense:** The root split is `age <= 42.00` (followed by `cement` and `superplastic` on the left, and `superplastic` and `fine_agg` on the right). Physically, curing age (`age`) strongly governs hydration progress and strength development.

### A7. Metrics and Threshold Trade-Off (`results/A_metrics.csv`)

| Model | TP | FP | FN | TN | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KNN(K=7) | 54 | 15 | 18 | 114 | 0.8358 | 0.7826 | 0.7500 | 0.7660 |
| Tree(depth=5) | 58 | 17 | 14 | 112 | 0.8458 | 0.7733 | 0.8056 | 0.7891 |

- **Construction risk & controlling metric:** Classifying a sub-40 MPa mix as `>= 40 MPa` (**False Positive, FP**) is dangerous structurally because under-strength concrete may be placed under load. **Precision** directly controls false positives ($\text{TP}/(\text{TP}+\text{FP})$).
- **Threshold sweep on Decision Tree (`predict_proba >= t`):**
  - `t = 0.3`: `TN=101, FP=28, FN=9, TP=63` | `precision = 0.6923` | `recall = 0.8750`
  - `t = 0.5`: `TN=112, FP=17, FN=14, TP=58` | `precision = 0.7733` | `recall = 0.8056`
  - `t = 0.7`: `TN=118, FP=11, FN=25, TP=47` | `precision = 0.8103` | `recall = 0.6528`
  - `t = 0.9`: `TN=125, FP=4, FN=41, TP=31` | `precision = 0.8857` | `recall = 0.4306`
- Raising the threshold to `0.7` (or `0.9`) reduces false alarms and increases precision, at the cost of lower recall (more true `>= 40 MPa` batches rejected/re-checked, increasing **FN**).

### A8. Feature Importance and Physics Bonus (`results/A8_feature_importance.csv`, `figures/A8_feature_importances.png`)

| Feature | Raw Coef | Std Coef | Tree Importance | KNN Perm F1 | Tree Perm F1 |
| --- | --- | --- | --- | --- | --- |
| `cement` | +0.116667 | +12.118761 | 0.252538 | 0.164627 | 0.169801 |
| `slag` | +0.098066 | +8.437272 | 0.036337 | 0.055232 | 0.008502 |
| `ash` | +0.084585 | +5.439505 | 0.037376 | 0.015907 | 0.000000 |
| `water` | -0.131391 | -2.827854 | 0.095182 | 0.068026 | 0.011945 |
| `superplastic` | +0.331480 | +1.970793 | 0.164472 | 0.066310 | 0.188123 |
| `coarse_agg` | +0.015522 | +1.198983 | 0.010939 | 0.038416 | 0.001659 |
| `fine_agg` | +0.020649 | +1.669945 | 0.090515 | 0.080839 | 0.072037 |
| `age` | +0.110642 | +6.894504 | 0.312641 | 0.175702 | 0.164770 |

- **Raw vs. standardised coefficients:** Raw coefficients depend on input units ($\text{MPa}$ per $\text{kg/m}^3$ vs. $\text{MPa}$ per day); standardising inputs puts all effects on a common per-1-SD scale, highlighting `cement` (`+12.12`), `slag` (`+8.44`), `age` (`+6.89`), and `ash` (`+5.44`).
- **Agreement with engineering & causality:** `age`, `cement`, and `superplastic` consistently rank near the top across tree/permutation/standardised views, aligning with concrete engineering knowledge of curing time and water/cement/binder balance. However, high predictive or permutation importance reflects statistical association in the dataset—not guaranteed causal intervention effect (as highlighted in PW3 regarding confounding).
- **Bonus (Physics features):** Replacing `age` with `np.log(age)` raises test $R^2$ of plain `LinearRegression` (`p=8`) from `0.5802` to `0.8037`, and further replacing `water` with water-to-binder ratio `w/b = water / (cement + slag + ash)` (`p=8`) reaches test $R^2 = 0.8064$—showing how domain physics can achieve strong performance with far fewer features than high-degree polynomials.

---

## Session B: Wine Chemistry (Unsupervised Learning)

### B1. Dataset and Feature Scales
- The UCI Wine dataset (`load_wine`) contains 178 chemical analyses of Italian wines across 3 cultivars and 13 numeric features (`alcohol`, `malic_acid`, `ash`, `alcalinity_of_ash`, `magnesium`, `total_phenols`, `flavanoids`, `nonflavanoid_phenols`, `proanthocyanins`, `color_intensity`, `hue`, `od280/od315_of_diluted_wines`, `proline`).
- `proline` has the largest range (`1402.0`, `278` to `1680`) and standard deviation (`314.91`), followed by `magnesium` (`range = 92.0`, `std = 14.28`), whereas `nonflavanoid_phenols` (`range = 0.53`, `std = 0.12`) and `hue` (`range = 1.23`, `std = 0.23`) have the smallest.

### B2. Raw PCA vs. B3. Scaled PCA (`figures/B3_pca_scree_and_scatter.png`)
- **Raw PCA:** `PC1` explains `0.998091` (`99.81%`) of raw variance with loading `0.999823` on `proline`. This does not represent the main overall chemical difference across wines—it simply reflects `proline`'s massive unscaled numerical variance.
- **Scaled PCA (`Z`):** After standardising each feature to mean `0` and std `1`, `PC1` explains `36.20%` and `PC2` explains `19.21%` (`PC1–PC2` cumulative = `55.41%`). Reaching at least `90%` cumulative variance requires **8 components** (`92.02%`).
- **Chemical interpretation of PC1 and PC2:** On scaled data, `PC1` is positively loaded by `flavanoids` (`+0.423`), `total_phenols` (`+0.395`), `od280/od315_of_diluted_wines` (`+0.376`), and `proanthocyanins` (`+0.313`), while negatively loaded by `nonflavanoid_phenols` (`-0.299`), `malic_acid` (`-0.245`), and `alcalinity_of_ash` (`-0.239`). `PC2` is strongly pushed positively by `color_intensity` (`+0.530`), `alcohol` (`+0.484`), and `proline` (`+0.365`), and negatively by `hue` (`-0.279`) and `od280/od315_of_diluted_wines` (`-0.164`). Visually on the `PC1–PC2` scatter plot, ~3 main groups are suggested.

### B4. K-Means Elbow & B5. Cluster Profiles (`figures/B4_kmeans_elbow.png`, `figures/B5_pca_clusters.png`)
- With `k=3` and `n_init=1`, different `random_state` values (`0..7`) yield slightly different inertias (`1277.9285` to `1282.4635`) because initial centroids affect convergence; `n_init=10` runs multiple initialisations and keeps the lowest-inertia solution.
- Inertia cannot be chosen simply by minimising it because inertia decreases monotonically as `k` increases (reaching `0` when `k = n`). From the elbow curve (`k = 1..10`), **`k = 3`** is chosen where the sharp drop levels off.
- **Cluster sizes (`k=3` on `Z`):** Cluster 0 has `65` wines, Cluster 1 has `51` wines, and Cluster 2 has `62` wines.
  - *Cluster 0:* Lower alcohol (~`12.25`) and lower proline (~`510.2`), moderate phenols/flavanoids (~`2.25` / ~`2.05`) and lower color intensity (~`2.97`).
  - *Cluster 1:* Higher malic acid (~`3.31`) and higher color intensity (~`7.23`) with lower flavanoids (~`0.82`) and lower OD280/OD315 (~`1.70`).
  - *Cluster 2:* Highest alcohol (~`13.68`), highest proline (~`1100.2`), and highest phenolics/flavanoids (~`2.85` / ~`3.00`).

### B6. Cultivar Agreement (`results/B_agreement.csv`) and Bonus
| Version | Agreement |
| --- | --- |
| `scaled_data (Z, 13 features)` | 0.9663 |
| `raw_unscaled_data (X, 13 features)` | 0.7022 |
| `scaled_pc1_pc2 (2 components)` | 0.9663 |

- Scaling is essential so `proline` does not drown out the other 12 chemical measurements (`0.9663` vs. `0.7022`). Because `PC1` and `PC2` already capture the primary chemical separation among the three cultivars, clustering on `PC1–PC2` achieves the same high agreement (`0.9663`), showing strong natural chemical separation among the three grape varieties.
- **Bonus:** Supervised `KNeighborsClassifier(n_neighbors=5)` (`test_size=0.25, random_state=42, stratify=cultivar`) achieves `0.9333` test accuracy both with `StandardScaler + KNN(5)` and `StandardScaler + PCA(2) + KNN(5)`. Comparing supervised test accuracy (`0.9333` on a 25% held-out split) directly with unsupervised cluster agreement (`0.9663` computed on all 178 points via majority-class mapping after fitting) is not completely apples-to-apples because unsupervised agreement uses full-sample clustering without a held-out test split and maps clusters post-hoc to labels.

### B7. Snakemake Automation
- Reproducible one-command run from `PW4/`:
  ```bash
  snakemake --cores 1

cd ~/Documents/L1/CSPC/PW4

cat << 'EOF' > README.md
# Practical Work 4 — Machine Learning: Supervised and Unsupervised

## Overview
This practical work applies supervised and unsupervised machine learning workflows to two real datasets in `~/Documents/L1/CSPC/PW4/` and automates execution with Snakemake:
- **Session A:** UCI Concrete Compressive Strength (`id=165`, Yeh, 1998) — data cleaning, train/test split, linear and polynomial regression, KNN and Decision Tree classification (`strength >= 40 MPa`), threshold trade-offs, feature importance, and physics-informed features.
- **Session B:** UCI Wine dataset (`load_wine`, Forina et al.) — raw vs. standardised PCA, K-Means clustering, cultivar agreement evaluation, Snakemake pipeline automation, and supervised vs. unsupervised comparison.

---

## Session A: Concrete Compressive Strength

### A1. Variables and Units
- `cement`: $\text{kg/m}^3$ (input)
- `slag` (blast furnace slag): $\text{kg/m}^3$ (input)
- `ash` (fly ash): $\text{kg/m}^3$ (input)
- `water`: $\text{kg/m}^3$ (input)
- `superplastic` (superplasticizer): $\text{kg/m}^3$ (input)
- `coarse_agg` (coarse aggregate): $\text{kg/m}^3$ (input)
- `fine_agg` (fine aggregate): $\text{kg/m}^3$ (input)
- `age`: $\text{days}$ (input)
- `strength` (concrete compressive strength): $\text{MPa}$ (target)

### A2. Cleaning and Exploratory Plots
- Raw dataset shape: `(1030, 9)`.
- Duplicate rows found: `25`; missing values per column: `0` across all columns. After removing duplicates and resetting the index, the cleaned dataset has `(1005, 9)` rows.
- **Why duplicate rows matter before train/test split:** If identical rows appear in both the training and test sets, the model sees near-identical test examples during training (**data leakage**), causing overly optimistic test metrics that do not reflect generalisation to genuinely new mixes.
- **Numerical scales:** `coarse_agg` (up to `1145.0`), `fine_agg` (up to `992.6`), `cement` (up to `540.0`), and `age` (up to `365.0`) have much larger numerical ranges/magnitudes than `superplastic` (up to `32.2`) or `water` (121.8–247.0).
- **Strength vs. cement and age (`figures/A2_strength_vs_inputs.png`):** Compressive strength shows a general upward trend with higher `cement` content and rises steeply during early curing `age` before flattening at later ages.

### A3. Train / Test Split
- Using `train_test_split(..., test_size=0.2, random_state=42)` on the 1005 cleaned rows gives `X_train` with `(804, 8)` and `X_test` with `(201, 8)`.

### A4. Linear Regression
- **Fitted equation (in MPa):**
  $$\widehat{\text{strength}} = -23.3893 + 0.116667\,\text{cement} + 0.098066\,\text{slag} + 0.084585\,\text{ash} - 0.131391\,\text{water} + 0.331480\,\text{superplastic} + 0.015522\,\text{coarse\_agg} + 0.020649\,\text{fine\_agg} + 0.110642\,\text{age}$$

| Train RMSE (MPa) | Test RMSE (MPa) | Test MAE (MPa) | Train $R^2$ | Train Adjusted $R^2$ | Test $R^2$ |
| --- | --- | --- | --- | --- | --- |
| 10.0018 | 11.1913 | 8.8953 | 0.6099 | 0.6059 | 0.5802 |

- **Residuals vs. log(age) (`figures/A4_residuals_age_log.png`):** A systematic non-linear/curved pattern remains across `age`, showing that raw linear dependence on curing age is insufficient.

### A5. Polynomial Regression (Degrees 1–4)

| Degree | Features $p$ | Train RMSE | Test RMSE | Train $R^2$ | Train Adjusted $R^2$ | Test $R^2$ |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 8 | 10.0018 | 11.1913 | 0.6099 | 0.6059 | 0.5802 |
| 2 | 44 | 6.9892 | 8.3080 | 0.8095 | 0.7984 | 0.7686 |
| 3 | 164 | 4.3961 | 5.9569 | 0.9246 | 0.9053 | 0.8811 |
| 4 | 494 | 2.1466 | 98.9442 | 0.9820 | 0.9533 | -31.8164 |

- **Choice of degree:** **Degree 3** achieves the lowest test RMSE (`5.9569 MPa`) and highest test $R^2$ (`0.8811`).
- **Degree 4 & Adjusted $R^2$:** With $p = 494$ features for $n = 804$ training rows, degree 4 severely overfits (`Test RMSE = 98.9442`, `Test R2 = -31.8164`). Training Adjusted $R^2$ (`0.9533`) does not prevent test-set overfitting on its own.

### A6. Classification: KNN and Decision Tree (`strength >= 40 MPa`)
- Class proportions (`y_class`): `0` (`< 40 MPa`) = `0.6418`, `1` (`>= 40 MPa`) = `0.3582` (stratified `test_size=0.2, random_state=42`).
- **KNN (`figures/A6_knn_k_sweep.png`):** $K=7$ with `StandardScaler` reaches `test_acc = 0.8358` (vs. `0.8209` unscaled). Across five random splits (`0..4`), test accuracy mean is `0.8229`, std `0.0185`, range `[0.8010, 0.8507]`.
- **Decision Tree (`figures/A6_tree_depth_sweep.png`):** `max_depth=5` (`26` leaves, `train_acc = 0.8893`, `test_acc = 0.8458`) balances accuracy and readability compared to an unlimited 80-leaf tree (`train_acc = 0.9975`, `test_acc = 0.8806`). The root question is `age <= 42.00`, which is physically meaningful because curing age drives hydration and strength gain.

### A7. Metrics and Thresholds (`results/A_metrics.csv`)

| Model | TP | FP | FN | TN | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KNN(K=7) | 54 | 15 | 18 | 114 | 0.8358 | 0.7826 | 0.7500 | 0.7660 |
| Tree(depth=5) | 58 | 17 | 14 | 112 | 0.8458 | 0.7733 | 0.8056 | 0.7891 |

- On a construction site, **False Positives (FP)** (predicting `>= 40 MPa` when strength is `< 40 MPa`) pose a structural safety risk; **precision** controls FP. Raising the probability threshold from `0.3` (`precision = 0.6923, recall = 0.8750`) to `0.7` (`precision = 0.8103, recall = 0.6528`) or `0.9` (`precision = 0.8857, recall = 0.4306`) improves precision at the cost of lower recall (more **FN**).

### A8. Feature Importance and Physics Bonus (`results/A8_feature_importance.csv`, `figures/A8_feature_importances.png`)
- Standardised coefficients put all inputs on a per-1-SD scale (`cement` `+12.12`, `slag` `+8.44`, `age` `+6.89`, `ash` `+5.44`). High importance reflects predictive/statistical association in the data, not automatic causal effect under intervention.
- **Bonus:** Replacing `age` with `np.log(age)` in `LinearRegression` (`p=8`) raises test $R^2$ to `0.8037`, and also replacing `water` with `w/b = water / (cement + slag + ash)` (`p=8`) reaches test $R^2 = 0.8064$.

---

## Session B: Wine Chemistry (Unsupervised Learning)

### B1–B3. Raw PCA vs. Scaled PCA (`figures/B3_pca_scree_and_scatter.png`)
- In `load_wine` (178 wines, 13 features), `proline` (`range = 1402.0`, `std = 314.91`) has the largest spread, causing raw `PC1` to explain `99.81%` of variance almost solely via `proline` (`0.999823` loading).
- On standardised data `Z`, `PC1` (`36.20%`) and `PC2` (`19.21%`) explain `55.41%` combined, and **8 components** (`92.02%`) are needed for at least `90%` variance.

### B4–B6. K-Means, Cluster Profiles, and Cultivar Agreement (`results/B_agreement.csv`, `figures/B4_kmeans_elbow.png`, `figures/B5_pca_clusters.png`)
- Inertia cannot be minimised naively by increasing `k` to `n` (`inertia -> 0`); from the elbow curve, **`k = 3`** is selected, with `n_init=10` keeping the lowest-inertia run across random starts.
- Cluster sizes on `Z` (`k=3`): `[65, 51, 62]`.
- Cultivar agreement (`k=3`): `scaled_data (Z, 13 features)` = **`0.9663`**, `raw_unscaled_data (X, 13 features)` = **`0.7022`**, `scaled_pc1_pc2 (2 components)` = **`0.9663`**.
- **Bonus:** Supervised `KNN(5)` (`test_size=0.25, random_state=42, stratify=cultivar`) achieves `0.9333` test accuracy both with `StandardScaler + KNN(5)` and `StandardScaler + PCA(2) + KNN(5)`. Direct comparison with unsupervised full-sample agreement (`0.9663`) is not strictly even because one is evaluated on a held-out test split and the other on full-sample clustering with post-hoc label assignment.

### B7. Snakemake Automation
- Reproducible one-command run from `PW4/`:
  ```bash
  snakemake --cores 1


cd ~/Documents/L1/CSPC/PW4
cat << 'EOF' > README.md
# Practical Work 4 — Machine Learning: Supervised and Unsupervised

## Overview
- **Session A:** UCI Concrete Compressive Strength (`id=165`, Yeh, 1998) — cleaning (1030 -> 1005 rows, 25 duplicates removed, 0 missing values), 80/20 split (`random_state=42`), Linear Regression (`Test RMSE = 11.1913 MPa`, `Test MAE = 8.8953 MPa`, `Test R2 = 0.5802`), Polynomial Regression degrees 1–4 (`p = 8, 44, 164, 494`; best `degree=3` with `Test RMSE = 5.9569 MPa`, `Test R2 = 0.8811`; `degree=4` overfits with `Test RMSE = 98.9442`, `Test R2 = -31.8164`), KNN (`K=7` scaled `test_acc = 0.8358` vs unscaled `0.8209`; 5-split mean `0.8229`, std `0.0185`) and Decision Tree (`max_depth=5`, `26` leaves, `test_acc = 0.8458`), metrics/threshold analysis (`FP` controlled by `precision`), feature importance (`cement`, `age`, `superplastic`, `w/b` and `log(age)` bonus reaching `Test R2 = 0.8064`).
- **Session B:** UCI Wine (`load_wine`, 178 wines, 13 features) — raw PCA (`PC1` explains `99.81%`, dominated by `proline` range `1402.0`), scaled PCA (`PC1` `36.20%`, `PC2` `19.21%`, `PC1-PC2` `55.41%`, 8 PCs for `92.02%`), K-Means (`k=3`, `n_init=10`, cluster sizes `[65, 51, 62]`), cultivar agreement (`scaled_data = 0.9663`, `raw_unscaled_data = 0.7022`, `scaled_pc1_pc2 = 0.9663`), bonus supervised `KNN(5)` (`test_acc = 0.9333`), and Snakemake automation (`snakemake --cores 1`).
