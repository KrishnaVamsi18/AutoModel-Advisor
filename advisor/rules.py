"""
Stage 4a - The rule-based advisor (the "decision engine").

The rules come from the ASSUMPTIONS of each model (statistics theory), not from the real datasets.
Every model starts at 0 points; each rule that fires adds/removes points and records a
plain-English reason. Output: ranked models + explanations. No model is trained here.
"""
import numpy as np
from .evaluate import MODEL_NAMES

# tie-break order when two models have equal points (general robustness, most robust first)
PRIORITY = ["Logistic", "LDA", "KNN", "QDA", "NaiveBayes", "LinReg"]


def _nan(x):
    return x is None or (isinstance(x, float) and np.isnan(x))


def recommend(prof):
    s = {m: 0.0 for m in MODEL_NAMES}
    reasons = []          # (models affected, text)
    checks = []           # assumption checklist for the UI: (check, value, verdict, meaning)

    def add(models_pts, text):
        for m, pts in models_pts.items():
            s[m] += pts
        reasons.append((models_pts, text))

    n, p, k = prof["n_rows"], prof["n_features"], prof["n_classes"]
    rpf, mcr = prof["rows_per_feature"], prof["min_class_rows_per_feature"]

    # baseline: least-squares on labels is a known weaker classifier (not designed for classification)
    add({"LinReg": -0.5}, "Linear regression is fitted to class labels by least squares, which is not built "
                          "for classification, so it starts slightly behind.")

    # ---------------- 1. sample size & dimensionality ----------------
    checks.append(("Sample size per feature (smallest class)", f"{mcr:.1f} rows/feature",
                   "ok" if mcr >= 10 else "warn", "QDA must estimate a full covariance matrix per class"))
    if mcr < 3:
        add({"QDA": -3}, f"The smallest class has only {mcr:.1f} rows per feature, far too few for QDA to estimate "
                         f"a separate covariance matrix for every class.")
    elif mcr < 10:
        add({"QDA": -1.5}, f"The smallest class has {mcr:.1f} rows per feature, so QDA's per-class covariance "
                           f"estimates will be noisy (high variance).")
    if n < 120:
        add({"NaiveBayes": 1, "LDA": 0.5, "KNN": -1, "QDA": -0.5},
            f"Small sample (n = {n}): simple, low-variance models are favoured (bias-variance trade-off).")
    if rpf < 10:
        add({"KNN": -1.5}, f"Only {rpf:.1f} rows per feature: distances become unreliable in high dimensions, "
                           f"which hurts KNN (curse of dimensionality).")

    # ---------------- 2. normality ----------------
    pn, sk = prof["pct_normal"], prof["mean_abs_skew"]
    if not _nan(pn):
        normal_ok = pn >= 0.5 or sk < 0.5
        checks.append(("Normality within classes (Shapiro-Wilk)",
                       f"{pn:.0%} of features pass, |skew| = {sk:.2f}",
                       "ok" if normal_ok else "fail", "LDA, QDA and Gaussian Naive Bayes assume normal classes"))
        if normal_ok:
            add({"LDA": 1, "QDA": 1, "NaiveBayes": 0.5},
                f"Classes look approximately normal ({pn:.0%} of feature/class pairs pass Shapiro-Wilk, "
                f"mean |skewness| {sk:.2f}), so the Gaussian assumptions of LDA/QDA are reasonable.")
        elif pn < 0.3 and sk > 1.0:
            add({"LDA": -1, "QDA": -1.5, "NaiveBayes": -1, "Logistic": 1.5, "KNN": 0.5},
                f"Classes are clearly non-normal (only {pn:.0%} pass Shapiro-Wilk, mean |skewness| {sk:.2f}). "
                f"Logistic regression makes no distribution assumption, so it is preferred.")
        else:
            add({"Logistic": 0.5}, f"Normality is only partial ({pn:.0%} pass), so distribution-free logistic "
                                   f"regression gets a small edge.")

    # ---------------- 3. equal covariance (LDA vs QDA) ----------------
    bp, cd = prof["box_m_p"], prof["cov_dissimilarity"]
    qda_viable = mcr >= 5
    if not _nan(cd):
        unequal = (not _nan(bp) and bp < 0.001 and cd > 0.35) or cd > 0.6
        equal = (not _nan(bp) and bp > 0.05) or cd < 0.2
        checks.append(("Equal covariance across classes (Box's M)",
                       f"p = {bp:.3g}, dissimilarity = {cd:.2f}" if not _nan(bp) else f"dissimilarity = {cd:.2f}",
                       "ok" if equal else ("fail" if unequal else "warn"),
                       "LDA assumes equal covariances; QDA allows different ones"))
        if unequal and qda_viable:
            add({"QDA": 2.5, "LDA": -1, "Logistic": -0.5, "LinReg": -0.5},
                f"Class covariance matrices differ strongly (Box's M p = {bp:.2g}, relative difference {cd:.2f}). "
                f"The optimal boundary is curved (quadratic), which QDA models directly.")
        elif unequal:
            add({"LDA": -0.5}, "Covariances differ, but there is not enough data per class for QDA.")
        elif equal:
            add({"LDA": 2, "QDA": -1},
                f"Covariance matrices are similar (relative difference {cd:.2f}), matching LDA's shared-covariance "
                f"assumption; QDA would add variance for no gain.")

    # ---------------- 4. linearity of the boundary ----------------
    gap = prof["linearity_gap"]
    checks.append(("Linear class boundary (linear vs non-linear landmark)", f"gap = {gap:+.3f}",
                   "ok" if gap <= 0.02 else ("warn" if gap <= 0.05 else "fail"),
                   "Logistic, LDA and LinReg can only draw straight boundaries"))
    if gap > 0.05:
        add({"KNN": 3, "QDA": 1, "Logistic": -1.5, "LDA": -1.5, "LinReg": -1.5},
            f"A non-linear model beats a linear one by {gap:.1%} in a quick check, so the boundary is curved. "
            f"KNN adapts to any shape; QDA can draw curved (quadratic) boundaries.")
    elif gap > 0.02:
        add({"KNN": 1.5, "QDA": 0.5}, f"Mild non-linearity detected (gap {gap:.1%}); flexible models gain a little.")
    elif gap <= 0.01:
        add({"Logistic": 1.5, "LDA": 1, "LinReg": 0.5},
            f"A straight boundary is as good as a curved one (gap {gap:+.1%}), so linear models suffice and have "
            f"lower variance.")

    # ---------------- 5. feature independence (Naive Bayes) ----------------
    wc = prof["within_class_corr"]
    checks.append(("Feature independence within classes", f"mean |r| = {wc:.2f}",
                   "ok" if wc < 0.2 else ("warn" if wc < 0.4 else "fail"),
                   "Naive Bayes assumes features are independent given the class"))
    if wc < 0.15:
        add({"NaiveBayes": 2}, f"Features are nearly uncorrelated within each class (mean |r| = {wc:.2f}), "
                               f"so Naive Bayes' independence assumption holds.")
    elif wc > 0.4:
        add({"NaiveBayes": -2}, f"Features are strongly correlated (mean |r| = {wc:.2f}), violating Naive Bayes' "
                                f"independence assumption (evidence gets double-counted).")

    # ---------------- 6. multicollinearity ----------------
    vif = prof["max_vif"]
    checks.append(("Multicollinearity (max VIF)", f"{vif:.1f}", "ok" if vif < 10 else "warn",
                   "Very high VIF makes linear coefficients unstable; consider PCA"))
    if vif > 30:
        add({"Logistic": 0.5, "LinReg": -1, "NaiveBayes": -0.5},
            f"Severe multicollinearity (max VIF {vif:.0f}). Regularised logistic regression copes; unregularised "
            f"least squares becomes unstable.")

    # ---------------- 7. outliers ----------------
    op = prof["outlier_pct"]
    checks.append(("Multivariate outliers (Mahalanobis)", f"{op:.1%} of rows", "ok" if op < 0.03 else "warn",
                   "Means and covariances (LDA/QDA/LinReg) are pulled by outliers"))
    if op > 0.05:
        add({"LDA": -1, "QDA": -1, "LinReg": -1, "Logistic": 0.5, "KNN": 0.5},
            f"{op:.1%} of rows are multivariate outliers; models built on means and covariances are sensitive to them.")

    # ---------------- 8. imbalance ----------------
    ir = prof["imbalance_ratio"]
    checks.append(("Class balance", f"largest/smallest = {ir:.1f}", "ok" if ir <= 1.5 else "warn",
                   "Imbalanced data -> balanced accuracy is used instead of accuracy"))
    if ir > 3:
        add({"LinReg": -1, "KNN": -0.5}, f"Classes are imbalanced (ratio {ir:.1f}); least squares and majority-vote "
                                         f"KNN lean towards the big class.")

    ranking = sorted(MODEL_NAMES, key=lambda m: (-s[m], PRIORITY.index(m)))
    return {"ranking": ranking, "scores": s, "reasons": reasons, "checks": checks}


def explain(result, top=None):
    """Plain-English explanation for the recommended model."""
    best = top or result["ranking"][0]
    lines = [f"Recommended model: {best}  (score {result['scores'][best]:+.1f})"]
    for models_pts, text in result["reasons"]:
        if models_pts.get(best, 0) != 0:
            sign = "+" if models_pts[best] > 0 else "-"
            lines.append(f"  [{sign}] {text}")
    second = result["ranking"][1]
    lines.append(f"Second choice: {second} (score {result['scores'][second]:+.1f})")
    return "\n".join(lines)
