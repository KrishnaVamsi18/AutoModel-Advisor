"""
Stage 3 - Data profiling: statistical tests -> a vector of "meta-features".

Every check is a classical statistics tool from the syllabus:
  * Shapiro-Wilk normality test, skewness, kurtosis (distributions)
  * Box's M test (equality of covariance matrices -> LDA vs QDA)
  * Pearson correlation within each class (dependence/independence -> Naive Bayes)
  * Variance Inflation Factor (multicollinearity)
  * Mahalanobis distance + chi-square cut-off (multivariate outliers)
  * PCA (used to keep the covariance tests stable when there are many features)
  * Linear vs non-linear "landmark" fit (linearity of the class boundary)
"""
import warnings
import numpy as np
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

MAX_TEST_DIMS = 10   # covariance/normality tests run on at most this many principal components


def _standardize(X):
    sd = X.std(0)
    sd[sd == 0] = 1
    return (X - X.mean(0)) / sd


def _pca_space(Xs, max_dims=MAX_TEST_DIMS):
    """Project to the leading principal components if there are too many features."""
    if Xs.shape[1] <= max_dims:
        return Xs, False
    Z = PCA(n_components=max_dims, random_state=0).fit_transform(Xs)
    return _standardize(Z), True


def normality(Z, y, alpha=0.05, max_n=500, seed=0):
    """Shapiro-Wilk on every feature inside every class. Returns fraction of (class, feature) pairs that look normal."""
    rng = np.random.default_rng(seed)
    passed, total, pvals = 0, 0, []
    for c in np.unique(y):
        Zc = Z[y == c]
        if len(Zc) > max_n:
            Zc = Zc[rng.choice(len(Zc), max_n, replace=False)]
        for j in range(Z.shape[1]):
            v = Zc[:, j]
            if len(v) < 8 or np.std(v) == 0:
                continue
            p = stats.shapiro(v).pvalue
            pvals.append(p)
            total += 1
            passed += p > alpha
    skew = float(np.mean([abs(stats.skew(Z[y == c][:, j])) for c in np.unique(y) for j in range(Z.shape[1])
                          if (y == c).sum() > 2]))
    kurt = float(np.mean([stats.kurtosis(Z[y == c][:, j]) for c in np.unique(y) for j in range(Z.shape[1])
                          if (y == c).sum() > 3]))
    return {"pct_normal": passed / total if total else np.nan,
            "median_shapiro_p": float(np.median(pvals)) if pvals else np.nan,
            "mean_abs_skew": skew, "mean_excess_kurtosis": kurt}


def box_m_test(Z, y):
    """Box's M test for H0: all class covariance matrices are equal.
    Small p-value -> covariances differ -> QDA's assumption, not LDA's."""
    classes = np.unique(y)
    k, p, N = len(classes), Z.shape[1], len(y)
    ns, covs = [], []
    for c in classes:
        Zc = Z[y == c]
        ns.append(len(Zc))
        covs.append(np.cov(Zc, rowvar=False).reshape(p, p))
    ns = np.array(ns)
    if k < 2 or np.any(ns - 1 <= p):
        return {"box_m_p": np.nan, "cov_dissimilarity": np.nan}
    Sp = sum((n - 1) * S for n, S in zip(ns, covs)) / (N - k)
    sign_p, logdet_p = np.linalg.slogdet(Sp)
    logdets = [np.linalg.slogdet(S) for S in covs]
    # how different are the class covariance matrices? (relative Frobenius distance to pooled)
    dissim = float(np.mean([np.linalg.norm(S - Sp) / np.linalg.norm(Sp) for S in covs]))
    if sign_p <= 0 or any(s <= 0 for s, _ in logdets):
        return {"box_m_p": np.nan, "cov_dissimilarity": dissim}
    M = (N - k) * logdet_p - sum((n - 1) * ld for n, (_, ld) in zip(ns, logdets))
    c = ((2 * p**2 + 3 * p - 1) / (6 * (p + 1) * (k - 1))) * (np.sum(1 / (ns - 1)) - 1 / (N - k))
    df = p * (p + 1) * (k - 1) / 2
    chi2 = M * (1 - c)
    return {"box_m_p": float(stats.chi2.sf(chi2, df)), "cov_dissimilarity": dissim}


def within_class_correlation(Xs, y):
    """Mean |Pearson r| between features inside each class (0 = independent -> Naive Bayes OK)."""
    vals = []
    for c in np.unique(y):
        Xc = Xs[y == c]
        if len(Xc) < 5 or Xs.shape[1] < 2:
            continue
        sd = Xc.std(0)
        Xc = Xc[:, sd > 1e-8]
        if Xc.shape[1] < 2:
            continue
        R = np.corrcoef(Xc, rowvar=False)
        vals.append(np.nanmean(np.abs(R[np.triu_indices_from(R, 1)])))
    return float(np.mean(vals)) if vals else 0.0


def max_vif(Xs):
    """Variance Inflation Factor = diagonal of the inverse correlation matrix."""
    if Xs.shape[1] < 2:
        return 1.0
    R = np.corrcoef(Xs, rowvar=False)
    vif = np.diag(np.linalg.pinv(R))
    return float(min(np.max(vif), 1e4))


def outlier_fraction(Z, y, q=0.999):
    """Share of rows whose Mahalanobis distance to their class centre exceeds the chi-square 99.9% cut-off."""
    flags = np.zeros(len(y), bool)
    cut = stats.chi2.ppf(q, Z.shape[1])
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        Zc = Z[idx]
        if len(Zc) <= Z.shape[1]:
            continue
        mu = Zc.mean(0)
        Sinv = np.linalg.pinv(np.cov(Zc, rowvar=False).reshape(Z.shape[1], Z.shape[1]))
        d = Zc - mu
        md2 = np.einsum("ij,jk,ik->i", d, Sinv, d)
        flags[idx] = md2 > cut
    return float(flags.mean())


def linearity_gap(Xs, y, seed=0):
    """Landmarking: the SAME quick learner (logistic regression) fitted twice, 3-fold CV:
       (a) on the raw features   -> can only draw a straight boundary
       (b) on RBF kernel features (Nystroem) -> can draw curved boundaries
    gap = (b) - (a). A large positive gap means the class boundary is curved."""
    cv = StratifiedKFold(3, shuffle=True, random_state=seed)
    lin = LogisticRegression(max_iter=2000)
    nl = make_pipeline(Nystroem(gamma=1.0 / Xs.shape[1], n_components=min(300, len(y) - 1), random_state=seed),
                       LogisticRegression(max_iter=2000, C=10.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a_lin = cross_val_score(lin, Xs, y, cv=cv, scoring="balanced_accuracy").mean()
        a_nl = cross_val_score(nl, Xs, y, cv=cv, scoring="balanced_accuracy").mean()
    return {"linear_landmark": float(a_lin), "nonlinear_landmark": float(a_nl), "linearity_gap": float(a_nl - a_lin)}


def profile(X, y):
    """Compute every meta-feature for one (already cleaned) dataset."""
    X = np.asarray(X, float)
    y = np.asarray(y)
    Xs = _standardize(X)
    Z, used_pca = _pca_space(Xs)
    n, p = X.shape
    counts = np.bincount(y)
    counts = counts[counts > 0]
    prof = {
        "n_rows": n, "n_features": p, "n_classes": len(counts),
        "rows_per_feature": n / p,
        "min_class_rows_per_feature": counts.min() / p,
        "imbalance_ratio": counts.max() / counts.min(),
        "tests_on_pca": used_pca,
    }
    prof.update(normality(Z, y))
    prof.update(box_m_test(Z, y))
    prof["within_class_corr"] = within_class_correlation(Xs, y)
    prof["max_vif"] = max_vif(Xs)
    prof["outlier_pct"] = outlier_fraction(Z, y)
    prof.update(linearity_gap(Xs, y))
    return prof


# meta-features used by the learned advisor (numeric, comparable across datasets)
META_COLUMNS = ["n_rows", "n_features", "n_classes", "rows_per_feature", "min_class_rows_per_feature",
                "imbalance_ratio", "pct_normal", "mean_abs_skew", "mean_excess_kurtosis", "box_m_p",
                "cov_dissimilarity", "within_class_corr", "max_vif", "outlier_pct", "linear_landmark",
                "nonlinear_landmark", "linearity_gap"]
