"""
Extension - the LEARNED advisor (meta-learning).

Instead of hand-written rules, we:
  1. generate many random synthetic datasets,
  2. compute the same meta-features (profile) for each,
  3. find the true best model on each by cross-validation,
  4. train a classifier: meta-features -> best model.
It is then tested on datasets it has never seen (the named synthetic set and the real datasets).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from .profiler import META_COLUMNS
from .evaluate import MODEL_NAMES


def meta_matrix(profiles):
    df = pd.DataFrame(profiles)[META_COLUMNS].astype(float)
    df["box_m_p"] = -np.log10(df["box_m_p"].clip(lower=1e-300))   # p-values spread over orders of magnitude
    df["max_vif"] = np.log10(df["max_vif"].clip(lower=1))
    df["n_rows"] = np.log10(df["n_rows"])
    df["rows_per_feature"] = np.log10(df["rows_per_feature"])
    return df.fillna(-1).values


class LearnedAdvisor:
    def __init__(self, seed=0):
        self.model = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced",
                                            random_state=seed)

    def fit(self, profiles, best_models):
        self.model.fit(meta_matrix(profiles), best_models)
        return self

    def rank(self, profile):
        proba = self.model.predict_proba(meta_matrix([profile]))[0]
        p = {m: 0.0 for m in MODEL_NAMES}
        p.update(dict(zip(self.model.classes_, proba)))
        return sorted(MODEL_NAMES, key=lambda m: -p[m]), p

    def importances(self):
        return dict(sorted(zip(META_COLUMNS, self.model.feature_importances_), key=lambda t: -t[1]))
