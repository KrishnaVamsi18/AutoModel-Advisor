"""
AutoModel Advisor - Streamlit demo app.

    streamlit run app.py
"""
import os
import numpy as np
import pandas as pd
import streamlit as st

from advisor.datasets import load_synthetic, load_real_offline
from advisor.preprocess import preprocess, guess_target, detect_task, numeric_to_classes
from advisor.profiler import profile, META_COLUMNS
from advisor.rules import recommend
from advisor.evaluate import cross_validate_all, ground_truth, MODEL_NAMES
from advisor.learned import LearnedAdvisor
from advisor import plots

st.set_page_config(page_title="AutoModel Advisor", layout="wide")
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
ICON = {"ok": "✅", "warn": "⚠️", "fail": "❌"}


@st.cache_data
def builtin_datasets():
    return {d["name"]: d for d in load_synthetic() + load_real_offline()}


@st.cache_resource
def learned_advisor():
    path = os.path.join(RESULTS, "meta_training_set.csv")
    if not os.path.exists(path):
        return None
    meta = pd.read_csv(path)
    return LearnedAdvisor().fit(meta[META_COLUMNS].to_dict("records"), meta["best_model"].values)


@st.cache_data(show_spinner="Running statistical tests ...")
def run_profile(X, y):
    return profile(X, y)


@st.cache_data(show_spinner="Training all 6 models with 10-fold cross-validation ...")
def run_cv(X, y):
    fs, metric, nf = cross_validate_all(X, y)
    return fs, metric, nf, ground_truth(fs, nf)


# ------------------------------------------------------------------ sidebar
st.sidebar.title("AutoModel Advisor")
page = st.sidebar.radio("Page", ["Analyse a dataset", "Validation results", "How it works"])

if page == "How it works":
    st.title("How the advisor works")
    st.markdown("""
1. **Clean** - remove duplicates and ID columns, impute missing values (median / mode), one-hot encode categoricals.
2. **Profile** - run statistical tests that check each model's assumptions:
   Shapiro-Wilk (normality), Box's M (equal covariances), within-class correlation (independence),
   VIF (multicollinearity), Mahalanobis distance (outliers), a linear-vs-non-linear landmark (boundary shape),
   sample size per feature (bias-variance), class balance.
3. **Recommend** - every rule that fires adds or removes points for each model. Highest score wins, and every
   point comes with a plain-English reason. **No model is trained in this step.**
4. **Verify** - all six models are trained with 10-fold cross-validation on identical folds. A corrected paired
   t-test (Nadeau-Bengio) decides which models are statistically tied with the winner.
5. **Validate the advisor itself** - repeat on 36 datasets and measure how often its pick is correct and how much
   accuracy is lost by trusting it (see *Validation results*).

| Model | Assumes / does well when |
|---|---|
| Logistic Regression | boundary is linear; no distribution assumption |
| LDA | classes Gaussian with a **shared** covariance matrix |
| QDA | classes Gaussian with **different** covariance matrices, enough rows per class |
| Naive Bayes | features independent within each class |
| KNN | any boundary shape, but needs many rows and few features |
| Linear Regression (least squares on labels) | baseline linear classifier |
""")
    st.stop()

if page == "Validation results":
    st.title("Validation: how good is the advisor?")
    sp = os.path.join(RESULTS, "summary.csv")
    if not os.path.exists(sp):
        st.warning("Run `python run_validation.py` first.")
        st.stop()
    summ = pd.read_csv(sp)
    grp = st.selectbox("Datasets", summ.group.unique().tolist(), index=1)
    view = summ[summ.group == grp].drop(columns="group").set_index("method")
    st.dataframe(view.style.format({c: "{:.1%}" for c in ["top1_strict", "top1_tied", "top2", "mean_regret",
                                                          "max_regret"]}))
    st.caption("top1_tied = advisor's pick is statistically tied with the best model; top1_strict = exactly the best; "
               "top2 = true best is in the advisor's top two; regret = accuracy lost by following the advisor.")
    fig_dir = os.path.join(RESULTS, "figures")
    for f, cap in [("methods_regret.png", "Regret by method"), ("methods_top1_strict.png", "Exact top-1 accuracy"),
                   ("confusion_real.png", "Advisor pick vs true best (real)"),
                   ("regret_per_dataset.png", "Regret per dataset"),
                   ("cv_accuracy_heatmap.png", "Every model on every dataset"),
                   ("meta_features_by_winner.png", "Data characteristics of each winner"),
                   ("learned_feature_importance.png", "Learned advisor - important statistics")]:
        p = os.path.join(fig_dir, f)
        if os.path.exists(p):
            st.image(p, caption=cap)
    vp = os.path.join(RESULTS, "validation_results.csv")
    if os.path.exists(vp):
        st.subheader("Per-dataset results")
        st.dataframe(pd.read_csv(vp)[["dataset", "group", "theory_expects", "advisor_pick", "learned_pick",
                                      "true_best", "statistically_tied", "advisor_regret"]])
    st.stop()

# ------------------------------------------------------------------ page: analyse
st.title("AutoModel Advisor")
st.caption("Upload a classification dataset. The advisor tests the data's statistical properties and recommends a "
           "model before training anything - then you can verify it.")

src = st.sidebar.radio("Data source", ["Built-in dataset", "Upload CSV"])
if src == "Upload CSV":
    up = st.sidebar.file_uploader("CSV file", type=["csv"])
    if up is None:
        st.info("Upload a CSV in the sidebar (one row per sample, one column is the class label), "
                "or switch to a built-in dataset.")
        st.stop()
    raw = pd.read_csv(up)

    # ---------------- 0. choose the target ----------------
    st.header("0. Choose the target column")
    st.caption("The target is the column you want to predict. All other columns become features.")
    st.dataframe(raw.head(8))
    guess, why = guess_target(raw)
    columns = raw.columns.tolist()
    target = st.selectbox("Target column", columns, index=columns.index(guess))
    if target == guess:
        st.caption(f"Suggested automatically because {why}. Change it if this is not what you want to predict.")

    task, reason = detect_task(raw[target])
    if task == "invalid":
        st.error(f"'{target}' cannot be a target: {reason}. Choose another column.")
        st.stop()
    tc1, tc2 = st.columns([2, 3])
    with tc1:
        st.info(f"Detected task: **{task.capitalize()}**  \nReason: {reason}.")
        task = st.radio("Treat the target as", ["Classification", "Regression"],
                        index=0 if task == "classification" else 1, horizontal=True).lower()
    with tc2:
        vc = raw[target].value_counts()
        if task == "classification":
            st.write(f"{len(vc)} classes in '{target}':")
            st.bar_chart(vc.head(30))
        else:
            st.write(f"'{target}' summary:")
            st.dataframe(raw[target].describe().to_frame().T)

    yraw = raw[target]
    if task == "regression":
        st.warning("The advisor compares classification models, so a numeric target is turned into classes "
                   "by quantiles (the same way the 'diabetes' dataset was made).")
        bins = st.radio("Convert the number into", ["2 classes: low / high (split at the median)",
                                                    "3 classes: low / medium / high (terciles)"])
        yraw = numeric_to_classes(raw[target], 2 if bins.startswith("2") else 3)
        st.caption(f"New class counts: {yraw.value_counts().to_dict()}")
    elif raw[target].nunique() > 30:
        st.error(f"'{target}' has {raw[target].nunique()} different values - too many classes. "
                 "Choose another column, or switch to Regression to group it into low/high classes.")
        st.stop()
    Xraw = raw.drop(columns=[target])
    expected = None
else:
    ds = builtin_datasets()
    name = st.sidebar.selectbox("Dataset", list(ds.keys()), index=list(ds.keys()).index("wine"))
    d = ds[name]
    Xraw, yraw, expected = d["X"], d["y"], d["expected"]
    st.sidebar.caption(d["note"])

X, y, cols, log = preprocess(Xraw, yraw)
if len(np.unique(y)) < 2:
    st.error("Need at least two classes with 10+ rows each.")
    st.stop()

# ---------------- 1. data overview ----------------
st.header("1. Data overview and cleaning")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows (after cleaning)", X.shape[0])
c2.metric("Features", X.shape[1])
c3.metric("Classes", len(np.unique(y)))
c4.metric("Duplicates removed", log["duplicates_removed"])
with st.expander("Raw data and descriptive statistics"):
    st.dataframe(Xraw.head(20))
    st.dataframe(Xraw.describe().T)
    st.write("Class counts:", pd.Series(yraw).value_counts().to_dict())
with st.expander("Data wrangling log"):
    st.json(log)

# ---------------- 2. EDA ----------------
st.header("2. Exploratory data analysis")
t1, t2, t3, t4, t5 = st.tabs(["Histograms", "Q-Q plots", "Box plots", "Correlation heat map", "PCA scatter"])
with t1:
    st.pyplot(plots.plot_histograms(X, y, cols))
with t2:
    st.pyplot(plots.plot_qq(X, y, cols))
with t3:
    st.pyplot(plots.plot_boxplots(X, cols))
with t4:
    st.pyplot(plots.plot_corr_heatmap(X, cols))
with t5:
    st.pyplot(plots.plot_pca_scatter(X, y))

# ---------------- 3. assumption checklist ----------------
prof = run_profile(X, y)
rec = recommend(prof)
st.header("3. Assumption checklist")
if prof["tests_on_pca"]:
    st.caption("More than 10 features: normality and covariance tests run on the first 10 principal components.")
st.dataframe(pd.DataFrame([{"": ICON[v], "Check": c, "Result": r, "Why it matters": m} for c, r, v, m in rec["checks"]]),
             hide_index=True)
with st.expander("All meta-features (raw numbers)"):
    st.json({k: (round(v, 4) if isinstance(v, float) else v) for k, v in prof.items()})

# ---------------- 4. recommendation ----------------
st.header("4. Recommendation")
best = rec["ranking"][0]
left, right = st.columns([3, 2])
with left:
    st.success(f"### Recommended model: {best}\nSecond choice: **{rec['ranking'][1]}**, "
               f"third: **{rec['ranking'][2]}**")
    st.markdown("**Why:**")
    for pts, text in rec["reasons"]:
        if pts.get(best, 0):
            st.markdown(f"- {'➕' if pts[best] > 0 else '➖'} {text}")
    with st.expander("Every rule that fired (all models)"):
        for pts, text in rec["reasons"]:
            st.markdown(f"- {text}  \n  `{', '.join(f'{m} {v:+g}' for m, v in pts.items())}`")
with right:
    try:
        st.bar_chart(pd.Series(rec["scores"]).reindex(rec["ranking"]), horizontal=True)
    except TypeError:  # older Streamlit versions have no horizontal option
        st.bar_chart(pd.Series(rec["scores"]).reindex(rec["ranking"]))
    la = learned_advisor()
    if la is not None:
        lr, lp = la.rank(prof)
        st.info(f"Learned (meta-learning) advisor says: **{lr[0]}** ({lp[lr[0]]:.0%} confidence), then {lr[1]}.")
    if expected:
        st.caption(f"This synthetic dataset was generated so that **{expected}** is theoretically optimal.")

# ---------------- 5. verify ----------------
st.header("5. Verify with real training")
if st.button("Train all 6 models (10-fold cross-validation)", type="primary"):
    fs, metric, nf, gt = run_cv(X, y)
    rows = []
    for m in gt["true_ranking"]:
        s = fs[m]
        rows.append({"Model": m, f"Mean {metric}": np.nanmean(s), "Std": np.nanstd(s),
                     "p-value vs best": gt["pvals_vs_best"][m],
                     "Tied with best?": "yes" if m in gt["tied"] else "no",
                     "Advisor rank": rec["ranking"].index(m) + 1})
    tab = pd.DataFrame(rows)
    st.dataframe(tab.style.format({f"Mean {metric}": "{:.3f}", "Std": "{:.3f}", "p-value vs best": "{:.3f}"}),
                 hide_index=True)
    regret = gt["means"][gt["best"]] - gt["means"][best]
    if best in gt["tied"]:
        st.success(f"The advisor's pick **{best}** is statistically tied with the true best **{gt['best']}** "
                   f"(accuracy lost: {regret:.2%}).")
    else:
        st.error(f"The advisor picked **{best}** but **{gt['best']}** is significantly better "
                 f"(accuracy lost: {regret:.2%}). See the checklist for which assumption misled it.")
    st.caption("p-values from the corrected resampled paired t-test (Nadeau & Bengio), which accounts for "
               "overlapping training folds.")
    st.subheader("Decision boundaries (first two principal components)")
    st.pyplot(plots.plot_decision_boundaries(X, y, "Decision regions of each model in PCA space"))
