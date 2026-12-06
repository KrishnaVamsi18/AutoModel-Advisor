"""
Stage 2 - Data wrangling: de-duplication, imputation, encoding, scaling.
Returns a clean numeric matrix plus a log of what was done (shown in the app/report).
"""
import numpy as np
import pandas as pd


TARGET_NAMES = ["target", "class", "label", "labels", "y", "outcome", "diagnosis", "species", "category",
                "output", "result", "type", "status", "churn", "survived", "default"]


def guess_target(df: pd.DataFrame):
    """Guess which column is the target: a column with a typical target name, otherwise the last column."""
    lower = {str(c).strip().lower(): c for c in df.columns}
    for name in TARGET_NAMES:
        if name in lower:
            return lower[name], f"its name '{lower[name]}' is a typical name for a target column"
    return df.columns[-1], "no column has a typical target name, so the last column is used (the usual convention)"


def detect_task(y: pd.Series):
    """Decide whether a target column is a classification or a regression target, with the reason."""
    y = pd.Series(y).dropna()
    n_unique = y.nunique()
    if n_unique < 2:
        return "invalid", "the column has only one distinct value"
    if not pd.api.types.is_numeric_dtype(y):
        return "classification", f"the values are text labels ({n_unique} categories)"
    if n_unique == 2:
        return "classification", "the column has exactly two values (binary)"
    has_decimals = bool((y.astype(float) % 1 != 0).any())
    unique_ratio = n_unique / len(y)
    if has_decimals and (n_unique > 10 or unique_ratio > 0.05):
        return "regression", f"the values are decimal numbers with {n_unique} distinct values (a measured quantity)"
    if n_unique <= 20:
        return "classification", f"the column has only {n_unique} distinct whole-number values (category codes)"
    return "regression", f"the column has {n_unique} distinct numeric values ({unique_ratio:.0%} of rows), a quantity"


def numeric_to_classes(y: pd.Series, n_bins=2):
    """Turn a numeric (regression) target into classes by quantiles: 2 bins = below/above median."""
    labels = ["low", "high"] if n_bins == 2 else ["low", "medium", "high"]
    v = pd.to_numeric(pd.Series(y), errors="coerce")
    try:
        out = pd.qcut(v, q=n_bins, labels=labels)
    except ValueError:  # too many tied values for equal-size bins
        out = pd.qcut(v.rank(method="first"), q=n_bins, labels=labels)
    return out.astype(object).where(v.notna())


def preprocess(X: pd.DataFrame, y: pd.Series, max_categories=15):
    log = {}
    X = X.copy()
    y = pd.Series(y).copy()

    # drop rows with missing target
    keep = y.notna()
    log["rows_missing_target"] = int((~keep).sum())
    X, y = X[keep], y[keep]

    # drop ID-like columns (all values unique, non-numeric or integer index)
    id_cols = [c for c in X.columns
               if X[c].nunique() == len(X) and (not pd.api.types.is_numeric_dtype(X[c]) or str(c).lower() in ("id", "index"))]
    X = X.drop(columns=id_cols)
    log["id_columns_dropped"] = id_cols

    # missing values (count before imputing)
    log["missing_values"] = int(X.isna().sum().sum())
    log["missing_pct"] = float(X.isna().mean().mean()) if X.size else 0.0

    # categorical -> one-hot (high-cardinality ones are dropped)
    cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    too_many = [c for c in cat_cols if X[c].nunique() > max_categories]
    X = X.drop(columns=too_many)
    cat_cols = [c for c in cat_cols if c not in too_many]
    log["categorical_columns"] = cat_cols
    log["high_cardinality_dropped"] = too_many
    for c in cat_cols:  # mode imputation for categoricals
        if X[c].isna().any():
            X[c] = X[c].fillna(X[c].mode().iloc[0])
    if cat_cols:
        X = pd.get_dummies(X, columns=cat_cols, drop_first=True, dtype=float)

    # median imputation for numeric columns
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median()).fillna(0.0)

    # de-duplication (identical feature rows + same label)
    full = X.copy()
    full["__y__"] = y.values
    dup = full.duplicated()
    log["duplicates_removed"] = int(dup.sum())
    X, y = X[~dup.values], y[~dup.values]

    # constant columns carry no information and make covariance matrices singular
    const = [c for c in X.columns if X[c].std() == 0]
    X = X.drop(columns=const)
    log["constant_columns_dropped"] = len(const)

    # drop classes with fewer than 10 rows (cannot be cross-validated reliably)
    vc = y.value_counts()
    tiny = vc[vc < 10].index.tolist()
    if tiny:
        m = ~y.isin(tiny)
        X, y = X[m.values], y[m.values]
    log["tiny_classes_dropped"] = [str(t) for t in tiny]

    # encode labels 0..k-1
    classes, y_enc = np.unique(y.astype(str), return_inverse=True)
    log["classes"] = classes.tolist()

    # NOTE: scaling is NOT done here. The profiler standardizes its own copy, and every model
    # is a Pipeline(StandardScaler, model) so scaling is learned inside each CV fold (no leakage).
    Xv = X.values.astype(float)
    log["final_shape"] = list(Xv.shape)
    return Xv, y_enc, list(X.columns), log
