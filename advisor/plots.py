"""
Visualisations (matplotlib). Used by the validation script, the notebook and the Streamlit app.
Colours: fixed categorical order; every model keeps the same colour in every chart.
"""
import sys
import numpy as np
import matplotlib
if "ipykernel" not in sys.modules:   # inside Jupyter keep the inline backend so plots show in the notebook
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from scipy import stats
from sklearn.decomposition import PCA
from .evaluate import MODEL_NAMES, make_models

CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MODEL_COLORS = dict(zip(MODEL_NAMES, CAT))
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f3f7fd", "#2a78d6", "#0d3a73"])
DIV = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f1f0ee", "#eb6834"])

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def _class_colors(k):
    return [CAT[i % len(CAT)] for i in range(k)]


# --------------------------------------------------------------------------------------
# Data-profile plots (EDA)
# --------------------------------------------------------------------------------------
def plot_histograms(X, y, cols, max_feats=6):
    p = min(max_feats, X.shape[1])
    fig, axes = plt.subplots(1, p, figsize=(3.0 * p, 2.6), squeeze=False)
    cc = _class_colors(len(np.unique(y)))
    for j in range(p):
        ax = axes[0, j]
        bins = np.histogram_bin_edges(X[:, j], bins=20)
        for i, c in enumerate(np.unique(y)):
            ax.hist(X[y == c, j], bins=bins, histtype="step", linewidth=1.8, color=cc[i], label=f"class {c}")
        ax.set_title(str(cols[j])[:22], fontsize=9)
        ax.set_yticks([])
    axes[0, 0].legend(fontsize=8, loc="upper right")
    fig.suptitle("Histograms by class (frequency polygons)", x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    return fig


def plot_qq(X, y, cols, max_feats=4):
    p = min(max_feats, X.shape[1])
    fig, axes = plt.subplots(1, p, figsize=(3.0 * p, 2.8), squeeze=False)
    c0 = np.unique(y)[0]
    for j in range(p):
        v = X[y == c0, j]
        (osm, osr), (slope, icpt, _) = stats.probplot(v, dist="norm")
        ax = axes[0, j]
        ax.scatter(osm, osr, s=10, color=CAT[0], alpha=0.7)
        ax.plot(osm, slope * osm + icpt, color=INK2, linewidth=1.2)
        pval = stats.shapiro(v[:500]).pvalue if len(v) >= 8 else np.nan
        ax.set_title(f"{str(cols[j])[:16]}  (Shapiro p={pval:.2g})", fontsize=9)
    fig.suptitle(f"Normal Q-Q plots (class {c0}): points on the line = normal", x=0.01, ha="left",
                 fontweight="bold", color=INK)
    fig.tight_layout()
    return fig


def plot_boxplots(X, cols, max_feats=12):
    p = min(max_feats, X.shape[1])
    Z = (X[:, :p] - X[:, :p].mean(0)) / X[:, :p].std(0)
    fig, ax = plt.subplots(figsize=(max(5, 0.7 * p + 2), 3.2))
    ax.boxplot(Z, widths=0.5, patch_artist=True, boxprops=dict(facecolor="#dbe8f8", color=CAT[0]),
               medianprops=dict(color=INK, linewidth=1.5), whiskerprops=dict(color=INK2),
               capprops=dict(color=INK2), flierprops=dict(marker="o", markersize=3, markerfacecolor=CAT[1],
                                                          markeredgecolor="none"))
    ax.set_xticks(range(1, p + 1), [str(c)[:10] for c in cols[:p]], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("z-score")
    ax.set_title("Box plots (standardised): quartiles and outliers")
    fig.tight_layout()
    return fig


def plot_corr_heatmap(X, cols, max_feats=20):
    p = min(max_feats, X.shape[1])
    R = np.corrcoef(X[:, :p], rowvar=False)
    fig, ax = plt.subplots(figsize=(0.35 * p + 2.5, 0.35 * p + 2))
    im = ax.imshow(R, cmap=DIV, vmin=-1, vmax=1)
    ax.set_xticks(range(p), [str(c)[:10] for c in cols[:p]], rotation=90, fontsize=7)
    ax.set_yticks(range(p), [str(c)[:10] for c in cols[:p]], fontsize=7)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
    ax.set_title("Correlation heat map")
    fig.tight_layout()
    return fig


def plot_pca_scatter(X, y):
    Z = (X - X.mean(0)) / np.where(X.std(0) == 0, 1, X.std(0))
    pca = PCA(n_components=2).fit(Z)
    P = pca.transform(Z)
    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    for i, c in enumerate(np.unique(y)):
        ax.scatter(P[y == c, 0], P[y == c, 1], s=14, alpha=0.75, color=_class_colors(len(np.unique(y)))[i],
                   edgecolors="white", linewidths=0.4, label=f"class {c}")
    ev = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({ev[0]:.0%} variance)")
    ax.set_ylabel(f"PC2 ({ev[1]:.0%} variance)")
    ax.set_title("PCA projection (2-D view of all features)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_decision_boundaries(X, y, title=""):
    """Decision regions of all six models on 2-D data (first two PCs if more features)."""
    if X.shape[1] > 2:
        Z = (X - X.mean(0)) / np.where(X.std(0) == 0, 1, X.std(0))
        X = PCA(n_components=2).fit_transform(Z)
    k = len(np.unique(y))
    cc = _class_colors(k)
    x0, x1 = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y0, y1 = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x0, x1, 200), np.linspace(y0, y1, 200))
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6))
    light = ListedColormap([c + "40" for c in cc])
    for ax, (name, model) in zip(axes.ravel(), make_models().items()):
        model.fit(X, y)
        Zp = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
        ax.contourf(xx, yy, Zp, levels=np.arange(-0.5, k), cmap=light)
        for i, c in enumerate(np.unique(y)):
            ax.scatter(X[y == c, 0], X[y == c, 1], s=9, color=cc[i], edgecolors="white", linewidths=0.3)
        acc = (model.predict(X) == y).mean()
        ax.set_title(f"{name}  (train acc {acc:.0%})", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.suptitle(title or "Decision boundaries", x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------------------
# Validation plots
# --------------------------------------------------------------------------------------
def plot_confusion(picks, truths, title):
    idx = {m: i for i, m in enumerate(MODEL_NAMES)}
    M = np.zeros((6, 6), int)
    for p, t in zip(picks, truths):
        M[idx[t], idx[p]] += 1
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    ax.imshow(M, cmap=SEQ)
    for i in range(6):
        for j in range(6):
            if M[i, j]:
                ax.text(j, i, M[i, j], ha="center", va="center", fontsize=10,
                        color="white" if M[i, j] > M.max() * 0.55 else INK)
    ax.set_xticks(range(6), MODEL_NAMES, rotation=30, ha="right")
    ax.set_yticks(range(6), MODEL_NAMES)
    ax.set_xlabel("Advisor's pick")
    ax.set_ylabel("True best (cross-validation)")
    ax.grid(False)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_method_comparison(summary_df, metric, title, ylabel):
    groups = list(summary_df["group"].unique())
    methods = list(summary_df["method"].unique())
    fig, ax = plt.subplots(figsize=(8, 3.6))
    w = 0.8 / len(groups)
    shades = ["#2a78d6", "#9cc1ee", "#0d3a73"]
    for gi, g in enumerate(groups):
        sub = summary_df[summary_df["group"] == g].set_index("method").loc[methods]
        xs = np.arange(len(methods)) + gi * w - 0.4 + w / 2
        bars = ax.bar(xs, sub[metric], width=w - 0.04, color=shades[gi % 3], label=g)
        for b, v in zip(bars, sub[metric]):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.0%}" if metric != "mean_regret" else f"{v:.1%}",
                    ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xticks(range(len(methods)), methods, fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper right", ncol=len(groups))
    if metric == "mean_regret":
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_ylim(0, summary_df[metric].max() * 1.35)
    else:
        ax.set_ylim(0, 1.12)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.tight_layout()
    return fig


def plot_regret(names, regrets, ok):
    order = np.argsort(regrets)[::-1]
    fig, ax = plt.subplots(figsize=(8, max(3, 0.22 * len(names))))
    cols = [CAT[0] if ok[i] else CAT[1] for i in order]
    ax.barh(range(len(order)), [regrets[i] for i in order], color=cols, height=0.7)
    ax.set_yticks(range(len(order)), [names[i] for i in order], fontsize=7.5)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=1))
    ax.set_xlabel("Accuracy lost by following the advisor (regret)")
    ax.set_title("Regret per dataset  (blue = pick statistically tied with best, orange = not)")
    fig.tight_layout()
    return fig


def plot_accuracy_heatmap(names, acc_matrix):
    A = np.array(acc_matrix)
    rel = A - A.max(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.8, max(3, 0.24 * len(names))))
    im = ax.imshow(rel, cmap=SEQ.reversed(), vmin=-0.15, vmax=0, aspect="auto")
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color=INK if rel[i, j] > -0.07 else "white")
    ax.set_xticks(range(6), MODEL_NAMES, rotation=30, ha="right")
    ax.set_yticks(range(len(names)), names, fontsize=7.5)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.6, label="gap to best model")
    ax.set_title("10-fold CV score of every model on every dataset")
    fig.tight_layout()
    return fig


def plot_meta_by_winner(meta_df, winners, features):
    """Average (standardised) meta-feature value for datasets won by each model."""
    df = meta_df[features].astype(float).copy()
    df = (df - df.mean()) / df.std().replace(0, 1)
    df["winner"] = winners
    tab = df.groupby("winner")[features].mean().reindex([m for m in MODEL_NAMES if m in set(winners)])
    fig, ax = plt.subplots(figsize=(0.55 * len(features) + 2.5, 0.45 * len(tab) + 1.8))
    im = ax.imshow(tab.values, cmap=DIV, vmin=-1.5, vmax=1.5, aspect="auto")
    ax.set_xticks(range(len(features)), features, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(tab)), tab.index)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="z-score (mean over datasets)")
    ax.set_title("What the data looks like when each model wins")
    fig.tight_layout()
    return fig


def plot_importances(imp, top=12):
    items = list(imp.items())[:top][::-1]
    fig, ax = plt.subplots(figsize=(6, 0.3 * len(items) + 1))
    ax.barh([k for k, _ in items], [v for _, v in items], color=CAT[0], height=0.6)
    ax.set_xlabel("Random-forest importance")
    ax.set_title("Learned advisor: which statistics matter most")
    fig.tight_layout()
    return fig
