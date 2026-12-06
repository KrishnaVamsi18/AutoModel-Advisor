"""
Stage 4b - Ground truth: train every candidate model with 10-fold cross-validation
and find which model REALLY wins (plus which ones are statistically tied with it).

Stage 5 helpers - metrics that score the advisor against this ground truth.
"""
import warnings
import numpy as np
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score

MODEL_NAMES = ["Logistic", "LDA", "QDA", "NaiveBayes", "KNN", "LinReg"]


def make_models():
    """Six candidate models from the syllabus. Each is a pipeline so scaling is fit inside every fold."""
    return {
        "Logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
        "LDA": make_pipeline(StandardScaler(), LinearDiscriminantAnalysis()),
        # tiny ridge on QDA's covariance only to avoid crashing on singular matrices
        "QDA": make_pipeline(StandardScaler(), QuadraticDiscriminantAnalysis(reg_param=1e-3)),
        "NaiveBayes": make_pipeline(StandardScaler(), GaussianNB()),
        # k chosen by an inner 3-fold CV (fair to KNN)
        "KNN": GridSearchCV(make_pipeline(StandardScaler(), KNeighborsClassifier()),
                            {"kneighborsclassifier__n_neighbors": [1, 3, 5, 9, 15, 25]}, cv=3),
        # least-squares linear regression on the class labels (one-vs-rest), used as a classifier
        "LinReg": make_pipeline(StandardScaler(), RidgeClassifier(alpha=1e-6)),
    }


def choose_metric(y):
    counts = np.bincount(y)
    counts = counts[counts > 0]
    return "balanced_accuracy" if counts.max() / counts.min() > 1.5 else "accuracy"


def cross_validate_all(X, y, n_folds=10, seed=42):
    """Returns {model: array of per-fold scores} using the SAME folds for every model (needed for paired tests)."""
    metric = choose_metric(y)
    score_fn = balanced_accuracy_score if metric == "balanced_accuracy" else accuracy_score
    n_folds = int(min(n_folds, np.bincount(y)[np.bincount(y) > 0].min()))
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    scores = {m: [] for m in MODEL_NAMES}
    for tr, te in cv.split(X, y):
        for name, model in make_models().items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    model.fit(X[tr], y[tr])
                    scores[name].append(score_fn(y[te], model.predict(X[te])))
                except Exception:
                    scores[name].append(np.nan)
    return {k: np.array(v) for k, v in scores.items()}, metric, n_folds


def corrected_paired_ttest(a, b, n_folds):
    """Nadeau & Bengio corrected resampled paired t-test.
    A plain paired t-test on CV folds is too optimistic because training sets overlap;
    the correction inflates the variance by (1/k + n_test/n_train)."""
    d = a - b
    d = d[~np.isnan(d)]
    k = len(d)
    if k < 2 or np.var(d, ddof=1) == 0:
        return 1.0 if np.mean(d) == 0 else 0.0
    test_train = 1 / (n_folds - 1)
    t = d.mean() / np.sqrt((1 / k + test_train) * d.var(ddof=1))
    return float(2 * stats.t.sf(abs(t), df=k - 1))


def ground_truth(fold_scores, n_folds, alpha=0.05):
    means = {m: (float(np.nanmean(s)) if np.isfinite(s).any() else 0.0) for m, s in fold_scores.items()}
    best = max(means, key=means.get)
    tied, pvals = [best], {best: 1.0}
    for m in MODEL_NAMES:
        if m == best:
            continue
        p = corrected_paired_ttest(fold_scores[best], fold_scores[m], n_folds)
        pvals[m] = p
        if p > alpha:
            tied.append(m)
    ranking = sorted(means, key=means.get, reverse=True)
    return {"means": means, "best": best, "tied": tied, "pvals_vs_best": pvals, "true_ranking": ranking}


def score_pick(pick_ranking, gt):
    """Top-1 (pick is in tied-best set), top-2 (true best in advisor's top two), regret (accuracy lost)."""
    pick = pick_ranking[0]
    return {
        "top1_strict": pick == gt["best"],
        "top1_tied": pick in gt["tied"],
        "top2": gt["best"] in pick_ranking[:2],
        "regret": gt["means"][gt["best"]] - gt["means"][pick],
    }
