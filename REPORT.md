# AutoModel Advisor: Selecting a Classification Model from the Data's Distribution

## 1. Problem statement

Choosing a classifier usually means training every model and keeping the best. Every classical model, however, is optimal
under specific **statistical assumptions**. This project asks: *can we test those assumptions on a new dataset and predict
which model will win, without training any model?* We build such an advisor, explain each recommendation in plain
English, and measure how often it is right on 36 datasets.

## 2. Candidate models and their assumptions

| Model | Optimal / works well when | Breaks when |
|---|---|---|
| Logistic regression | log-odds are linear in the features; **no distribution assumption** | boundary is curved |
| LDA | classes are Gaussian with a **shared** covariance matrix | covariances differ; heavy outliers |
| QDA | classes are Gaussian with **different** covariance matrices | few rows per class (must estimate p(p+1)/2 parameters per class) |
| Gaussian Naive Bayes | features **independent** within each class | features correlated (evidence double-counted) |
| KNN | any boundary shape; many rows, few features | high dimension (curse of dimensionality), small n |
| Linear regression (least squares on labels) | balanced binary classes, linear boundary | multi-class masking, imbalance, outliers |

## 3. Method (pipeline)

![decision boundaries](results/figures/boundaries_unequal_cov.png)

*Figure: same data, six models. Only QDA draws the ellipse that the unequal covariances call for.*

**Stage 1 — Data.** 16 synthetic datasets, each generated so one model's assumptions hold exactly (equal-covariance
Gaussians → LDA, unequal → QDA, moons/checkerboard → KNN, heavy-tailed linear → Logistic, independent small-sample →
Naive Bayes). 20 real classification tasks from the UCI datasets bundled with scikit-learn (Iris, Wine, Breast Cancer,
Digits, Diabetes) and tasks derived from them (class pairs, feature subsets, a 100-row subsample, an imbalanced version,
a version with 8% missing values, PCA-reduced digits). `--openml` adds 17 more real datasets.

**Stage 2 — Wrangling.** Drop ID-like columns, drop duplicate rows, median/mode imputation, one-hot encoding, drop
constant columns and classes with fewer than 10 rows. Scaling is done *inside* each CV fold to avoid leakage.

**Stage 3 — Profiling (17 meta-features).**

| Check | Test / statistic |
|---|---|
| Normality per class | Shapiro-Wilk on every feature in every class; mean \|skewness\|, excess kurtosis |
| Equal covariances | **Box's M test** (χ² approximation) + relative Frobenius distance of each class covariance from the pooled one |
| Boundary shape | landmarking: 3-fold accuracy of logistic regression on RBF (Nystroem) features minus on raw features |
| Independence | mean \|Pearson r\| between features inside each class |
| Multicollinearity | max VIF (diagonal of the inverse correlation matrix) |
| Outliers | share of rows with Mahalanobis distance² above the χ²(p) 99.9% quantile |
| Size | rows, features, classes, rows per feature, rows per feature in the smallest class |
| Balance | largest / smallest class |

With more than 10 features, normality and covariance tests run on the first 10 principal components (PCA), which keeps
covariance matrices invertible.

**Stage 4a — Rule-based advisor.** Each rule encodes one assumption and adds/removes points (e.g. Box's M p < 0.001 and
relative difference > 0.35 with ≥ 5 rows per feature in every class → QDA +2.5, LDA −1). The highest score wins;
ties broken by general robustness (Logistic > LDA > KNN > QDA > NB > LinReg). Every rule that fires writes a sentence
of explanation. Rules were written from theory, not fitted to the real datasets.

**Stage 4b — Ground truth.** All six models trained with stratified 10-fold CV on identical folds (balanced accuracy
when imbalance > 1.5). KNN's *k* is tuned by inner 3-fold CV. The winner is compared with each other model using the
**Nadeau–Bengio corrected resampled paired t-test**; the ordinary paired t-test is over-confident because CV training
sets overlap. Models with p > 0.05 are *statistically tied* with the winner.

**Stage 5 — Metrics.** Exact top-1 (pick = winner), tied top-1 (pick in tied set), top-2 (winner in advisor's top two),
**regret** (accuracy lost by following the advisor). Baselines: always Logistic / LDA / KNN, and a random pick.

**Extension — learned advisor.** 200 random synthetic datasets were profiled and cross-validated; a random forest
learns *meta-features → best model*. It never sees any evaluation dataset.

## 4. Results

| Method | Group | Exact best | Tied with best | Winner in top 2 | Avg regret | Worst regret |
|---|---|---|---|---|---|---|
| **Rule advisor** | Synthetic | 68.8% | 93.8% | 75.0% | 0.35% | 4.25% |
| **Rule advisor** | Real | 55.0% | 95.0% | 75.0% | 0.63% | 2.68% |
| Learned advisor | Synthetic | 68.8% | 100% | 100% | 0.86% | 11.67% |
| Learned advisor | Real | 45.0% | 95.0% | 65.0% | 0.75% | 2.84% |
| Always Logistic | Synthetic | 12.5% | 43.8% | 31.2% | 12.51% | 54.0% |
| Always Logistic | Real | 40.0% | 95.0% | 65.0% | 0.79% | 4.06% |
| Always KNN | Real | 15.0% | 95.0% | 55.0% | 2.05% | 5.71% |
| Random pick | Real | 16.7% | 80.8% | 33.3% | 2.47% | 4.93% |

![regret](results/figures/methods_regret.png)
![exact](results/figures/methods_top1_strict.png)

Sanity check: on every synthetic dataset the theoretically optimal model is in the statistically tied-best set, so
the generators behave as designed.

![heatmap](results/figures/cv_accuracy_heatmap.png)
![confusion](results/figures/confusion_real.png)

## 5. Key findings

1. **The advisor beats every fixed choice.** Overall average regret 0.51% vs 6.0% for "always logistic" and 5.75% for a
   random pick; exact-best rate 61% vs at most 28% for any single fixed model.
2. **Assumptions matter most when they are badly violated.** On synthetic data (strong violations) the gap is huge:
   always-Logistic loses 54% accuracy on the checkerboard. On clean real datasets many models are statistically tied, so
   "always logistic" is a strong baseline (0.79% regret); the advisor is still better (0.63%) and picks the exact winner
   more often (55% vs 40%).
3. **What decides the winner.** The learned advisor's most important statistics are the linearity gap, covariance
   dissimilarity, kurtosis and within-class correlation — exactly the LDA/QDA/NB/KNN assumptions.

![winners](results/figures/meta_features_by_winner.png)
![importance](results/figures/learned_feature_importance.png)

4. **Hand-written rules generalised better than the learned advisor.** The learned advisor is perfect in the
   synthetic world it was trained on, but its exact-best rate on real data falls to 45%: real data differ from the
   synthetic families (domain shift). Theory-based rules do not suffer from this.

## 6. Failure analysis

| Dataset | Advisor | Truth | Why it failed |
|---|---|---|---|
| syn_moons_n400 | LDA | KNN | Linearity gap only 3.5% (mild rule), and moons projected per-feature look roughly normal with similar covariances, so LDA's rules fired. Per-feature tests cannot see a curved *joint* shape. |
| breast_cancer_worst10 | QDA | Logistic | **Statistical vs practical significance**: with 569 rows Box's M gives p ≈ 0 for a covariance difference that does not help classification. QDA lost 2.7%. |
| iris | Logistic | LDA | Only 50 rows per class; Logistic and LDA are tied, LDA slightly ahead (2.7%). |
| wine_imbalanced | Logistic | LinReg | Least squares won by 2%, against the theory that it is weaker on imbalanced data; within CV noise for about 150 rows. |

Lesson for the viva: a hypothesis test answers "is there *any* difference?", not "is the difference *big enough to matter*?".
With large n, tests reject almost everything, so the advisor also uses effect sizes (covariance dissimilarity, skewness).

## 7. Limitations and future work

- Offline real data come from five UCI datasets (20 tasks); run `--openml` for 17 more independent datasets.
- Rule thresholds (0.35, 0.05, …) were set from theory; tuning them on synthetic data only would be a fair improvement.
- The linearity landmark was changed once during development (from least-squares to logistic regression) because
  multi-class least squares suffers from "masking" and exaggerated the gap on Iris.
- Extensions: regression tasks (linear regression vs KNN regression, with Breusch-Pagan and residual tests), more
  models (SVM, trees), effect-size-weighted rules.

## 8. Viva questions you should expect

- *Why not just train all models?* — For large data or many models it is expensive; the advisor also **explains** why
  a model fits, which training alone does not.
- *Why a corrected t-test?* — CV folds share 8/9 of their training data, so fold scores are correlated; the plain paired
  t-test underestimates variance and finds false "significant" differences.
- *Why PCA before Box's M?* — With 64 pixel features some class covariances are singular (log-determinant undefined);
  the first 10 PCs keep the test valid.
- *Bias–variance link?* — QDA has p(p+1)/2 covariance parameters per class: low bias, high variance; the rows-per-feature
  rule penalises it on small data. KNN with small k is the high-variance extreme; k is tuned by inner CV.
- *Why does Naive Bayes win on syn_nb datasets with only 60 rows?* — Independence holds, so NB estimates 2p parameters per
  class instead of QDA's p(p+3)/2: much lower variance.
