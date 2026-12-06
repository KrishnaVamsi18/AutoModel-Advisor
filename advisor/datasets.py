"""
Stage 1 - Dataset collection.

Three sources:
  1. Synthetic datasets with a *known* theoretically-best model (to check the advisor's logic).
  2. Real datasets bundled with scikit-learn (work offline) and real tasks derived from them.
  3. Extra real datasets from OpenML (downloaded automatically when internet is available).

Every loader returns a dict: {name, X (DataFrame), y (Series), source, expected (or None), note}
"""
import numpy as np
import pandas as pd
from sklearn import datasets as skd
from sklearn.decomposition import PCA


def _pack(name, X, y, source, expected=None, note=""):
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X, columns=[f"x{i+1}" for i in range(X.shape[1])])
    y = pd.Series(np.asarray(y), name="target")
    return {"name": name, "X": X.reset_index(drop=True), "y": y.reset_index(drop=True),
            "source": source, "expected": expected, "note": note}


# --------------------------------------------------------------------------------------
# 1. Synthetic generators (each one is built so that one model's assumptions hold exactly)
# --------------------------------------------------------------------------------------
def _random_cov(p, rng, scale=1.0):
    A = rng.normal(size=(p, p))
    C = A @ A.T / p + 0.3 * np.eye(p)
    d = np.sqrt(np.diag(C))
    return scale * C / np.outer(d, d)


def gaussian_equal_cov(n=400, p=5, k=2, sep=1.4, seed=0):
    """All classes Gaussian with ONE shared covariance -> LDA is the Bayes-optimal rule."""
    rng = np.random.default_rng(seed)
    C = _random_cov(p, rng)
    means = rng.normal(size=(k, p)) * sep
    sizes = np.full(k, n // k)
    X = np.vstack([rng.multivariate_normal(means[i], C, sizes[i]) for i in range(k)])
    y = np.repeat(np.arange(k), sizes)
    return X, y


def gaussian_unequal_cov(n=400, p=5, k=2, sep=0.6, seed=0):
    """Gaussian classes with DIFFERENT covariances -> QDA is the Bayes-optimal rule."""
    rng = np.random.default_rng(seed)
    means = rng.normal(size=(k, p)) * sep
    sizes = np.full(k, n // k)
    parts = []
    for i in range(k):
        C = _random_cov(p, rng, scale=rng.uniform(0.3, 3.0))
        parts.append(rng.multivariate_normal(means[i], C, sizes[i]))
    return np.vstack(parts), np.repeat(np.arange(k), sizes)


def moons_noisy(n=400, noise=0.25, extra_dims=2, seed=0):
    """Interleaving half-moons: curved, non-Gaussian boundary -> KNN."""
    rng = np.random.default_rng(seed)
    X, y = skd.make_moons(n_samples=n, noise=noise, random_state=seed)
    if extra_dims:
        X = np.hstack([X, rng.normal(scale=0.3, size=(n, extra_dims))])
    return X, y


def checkerboard(n=600, cells=3, seed=0):
    """XOR / checkerboard pattern: no linear or quadratic rule works -> KNN."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, cells, size=(n, 2))
    y = ((np.floor(X[:, 0]) + np.floor(X[:, 1])) % 2).astype(int)
    flip = rng.random(n) < 0.05
    y[flip] = 1 - y[flip]
    return X, y


def circles(n=400, noise=0.1, seed=0):
    """Concentric circles: the boundary is exactly quadratic -> QDA (variances differ)."""
    X, y = skd.make_circles(n_samples=n, noise=noise, factor=0.5, random_state=seed)
    return X, y


def heavy_tailed_linear(n=400, p=5, seed=0):
    """Non-Gaussian (heavy-tailed, skewed) features but a linear log-odds -> Logistic Regression."""
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.standard_t(df=2, size=n) if j % 2 == 0 else rng.exponential(1.5, size=n)
                         for j in range(p)])
    w = rng.normal(size=p)
    logits = 1.5 * (X - np.median(X, 0)) @ w / np.sqrt(p)
    y = (rng.random(n) < 1 / (1 + np.exp(-logits))).astype(int)
    return X, y


def independent_small(n=60, p=15, k=2, seed=0):
    """Few rows, many INDEPENDENT Gaussian features -> Naive Bayes (its independence assumption holds)."""
    rng = np.random.default_rng(seed)
    means = rng.normal(size=(k, p)) * 0.45
    sd = rng.uniform(0.5, 2.0, size=(k, p))
    sizes = np.full(k, n // k)
    X = np.vstack([rng.normal(means[i], sd[i], size=(sizes[i], p)) for i in range(k)])
    return X, np.repeat(np.arange(k), sizes)


def linear_regression_friendly(n=300, p=4, seed=0):
    """Balanced binary classes, equal spherical covariance, wide margin -> least-squares (LinReg) ties with LDA."""
    rng = np.random.default_rng(seed)
    means = np.vstack([np.zeros(p), np.ones(p) * 0.9])
    X = np.vstack([rng.normal(means[i], 1.0, size=(n // 2, p)) for i in range(2)])
    return X, np.repeat([0, 1], n // 2)


SYNTHETIC_SPECS = [
    # (name, function, kwargs, expected winner)
    ("syn_lda_n400_p5", gaussian_equal_cov, dict(n=400, p=5, k=2), "LDA"),
    ("syn_lda_n150_p8_k3", gaussian_equal_cov, dict(n=150, p=8, k=3, seed=1), "LDA"),
    ("syn_lda_n1000_p10_k4", gaussian_equal_cov, dict(n=1000, p=10, k=4, sep=1.0, seed=2), "LDA"),
    ("syn_qda_n400_p5", gaussian_unequal_cov, dict(n=400, p=5), "QDA"),
    ("syn_qda_n900_p6_k3", gaussian_unequal_cov, dict(n=900, p=6, k=3, seed=3), "QDA"),
    ("syn_qda_n300_p3", gaussian_unequal_cov, dict(n=300, p=3, seed=4), "QDA"),
    ("syn_circles_n400", circles, dict(n=400), "QDA"),
    ("syn_moons_n400", moons_noisy, dict(n=400), "KNN"),
    ("syn_moons_n1000_lownoise", moons_noisy, dict(n=1000, noise=0.15, extra_dims=1, seed=5), "KNN"),
    ("syn_checker_n600", checkerboard, dict(n=600), "KNN"),
    ("syn_checker_n1200", checkerboard, dict(n=1200, cells=4, seed=6), "KNN"),
    ("syn_heavytail_n400_p5", heavy_tailed_linear, dict(n=400, p=5), "Logistic"),
    ("syn_heavytail_n800_p8", heavy_tailed_linear, dict(n=800, p=8, seed=7), "Logistic"),
    ("syn_nb_n60_p15", independent_small, dict(n=60, p=15), "NaiveBayes"),
    ("syn_nb_n80_p25", independent_small, dict(n=80, p=25, seed=8), "NaiveBayes"),
    ("syn_linreg_n300_p4", linear_regression_friendly, dict(n=300, p=4), "LDA"),
]


def load_synthetic():
    out = []
    for name, fn, kw, expected in SYNTHETIC_SPECS:
        X, y = fn(**kw)
        out.append(_pack(name, X, y, "synthetic", expected, fn.__doc__.strip().split("\n")[0]))
    return out


def random_synthetic(seed):
    """Random dataset from a random family - used to build the training set of the *learned* advisor."""
    rng = np.random.default_rng(seed)
    fam = rng.integers(0, 7)
    n = int(rng.choice([60, 120, 250, 500, 900]))
    p = int(rng.integers(2, 20))
    s = int(rng.integers(0, 10**6))
    if fam == 0:
        X, y = gaussian_equal_cov(n, p, int(rng.integers(2, 5)), sep=rng.uniform(0.6, 2.0), seed=s)
    elif fam == 1:
        X, y = gaussian_unequal_cov(n, p, int(rng.integers(2, 4)), sep=rng.uniform(0.2, 1.0), seed=s)
    elif fam == 2:
        X, y = moons_noisy(n, noise=rng.uniform(0.1, 0.4), extra_dims=int(rng.integers(0, 6)), seed=s)
    elif fam == 3:
        X, y = checkerboard(max(n, 200), cells=int(rng.integers(2, 5)), seed=s)
    elif fam == 4:
        X, y = heavy_tailed_linear(n, p, seed=s)
    elif fam == 5:
        X, y = independent_small(min(n, 150), max(p, 8), seed=s)
    else:
        X, y = circles(n, noise=rng.uniform(0.05, 0.2), seed=s)
    return _pack(f"rand_{seed}", X, y, "synthetic-random")


# --------------------------------------------------------------------------------------
# 2. Real datasets bundled with scikit-learn (offline) + real tasks derived from them
# --------------------------------------------------------------------------------------
def _sk(loader):
    b = loader(as_frame=True)
    return b.data.copy(), b.target.copy()


def load_real_offline():
    out = []
    X, y = _sk(skd.load_iris)
    out.append(_pack("iris", X, y, "sklearn/UCI", note="3 flower species, 4 measurements"))
    m = y != 0
    out.append(_pack("iris_versicolor_vs_virginica", X[m], y[m], "sklearn/UCI", note="hardest iris pair"))
    out.append(_pack("iris_sepal_only", X.iloc[:, :2], y, "sklearn/UCI", note="only 2 sepal features"))

    X, y = _sk(skd.load_wine)
    out.append(_pack("wine", X, y, "sklearn/UCI", note="3 cultivars, 13 chemical features"))
    m = y != 2
    out.append(_pack("wine_class0_vs_1", X[m], y[m], "sklearn/UCI"))
    out.append(_pack("wine_first5", X.iloc[:, :5], y, "sklearn/UCI", note="first 5 chemical features"))
    rng = np.random.default_rng(0)
    keep = (y != 2).values | (rng.random(len(y)) < 0.4)
    out.append(_pack("wine_imbalanced", X[keep], y[keep], "sklearn/UCI", note="class 2 under-sampled to 40% (imbalanced)"))

    X, y = _sk(skd.load_breast_cancer)
    out.append(_pack("breast_cancer", X, y, "sklearn/UCI", note="30 cell-nucleus features"))
    out.append(_pack("breast_cancer_mean10", X.iloc[:, :10], y, "sklearn/UCI", note="the 10 'mean' features"))
    out.append(_pack("breast_cancer_worst10", X.iloc[:, 20:], y, "sklearn/UCI", note="the 10 'worst' features"))
    idx = rng.choice(len(y), 100, replace=False)
    out.append(_pack("breast_cancer_small100", X.iloc[idx], y.iloc[idx], "sklearn/UCI", note="100-row subsample"))
    Xm = X.copy()
    mask = rng.random(Xm.shape) < 0.08
    Xm = Xm.mask(mask)
    out.append(_pack("breast_cancer_missing8pct", Xm, y, "sklearn/UCI", note="8% values removed -> imputation"))

    X, y = _sk(skd.load_digits)
    out.append(_pack("digits", X, y, "sklearn/UCI", note="8x8 handwritten digits, 10 classes"))
    for a, b in [(3, 8), (1, 7), (4, 9)]:
        m = y.isin([a, b])
        out.append(_pack(f"digits_{a}_vs_{b}", X[m], y[m], "sklearn/UCI"))
    Xp = PCA(n_components=10, random_state=0).fit_transform(X)
    out.append(_pack("digits_pca10", Xp, y, "sklearn/UCI", note="digits reduced to 10 principal components"))
    img = X.values.reshape(-1, 8, 8)
    small = img.reshape(-1, 4, 2, 4, 2).mean(axis=(2, 4)).reshape(-1, 16)
    m = (y < 5).values
    out.append(_pack("digits_0to4_4x4", small[m], y[m], "sklearn/UCI", note="digits 0-4 downsampled to 4x4 pixels"))

    Xd, yd = _sk(skd.load_diabetes)
    yb = (yd > yd.median()).astype(int)
    out.append(_pack("diabetes_progression_high", Xd, yb, "sklearn/Efron", note="disease progression above median"))
    out.append(_pack("diabetes_bmi_bp_s5", Xd[["bmi", "bp", "s5"]], yb, "sklearn/Efron", note="3 strongest predictors"))
    return out


# --------------------------------------------------------------------------------------
# 3. Extra real datasets from OpenML (needs internet; silently skipped when offline)
# --------------------------------------------------------------------------------------
OPENML_IDS = {
    "banknote_authentication": 1462, "pima_diabetes": 37, "ionosphere": 59, "sonar": 40,
    "glass": 41, "vehicle": 54, "heart_statlog": 53, "seeds_wheat": 1499, "blood_transfusion": 1464,
    "ilpd_liver": 1480, "climate_model_crashes": 1467, "wdbc": 1510, "spambase": 44,
    "phoneme": 1489, "vertebra_column": 1523, "balance_scale": 11, "credit_g": 31,
}


def load_real_openml(max_rows=3000, verbose=True):
    from sklearn.datasets import fetch_openml
    out = []
    for name, did in OPENML_IDS.items():
        try:
            b = fetch_openml(data_id=did, as_frame=True, parser="auto")
            X, y = b.data, b.target
            if len(y) > max_rows:
                idx = np.random.default_rng(0).choice(len(y), max_rows, replace=False)
                X, y = X.iloc[idx], y.iloc[idx]
            out.append(_pack(name, X, y.astype(str), "OpenML"))
        except Exception as e:  # offline or blocked
            if verbose:
                print(f"  [skip] OpenML {name}: {type(e).__name__}")
            if not out:  # first failure -> probably offline, stop trying
                break
    return out
