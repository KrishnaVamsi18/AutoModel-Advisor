"""
End-to-end validation of the AutoModel Advisor.

    python run_validation.py              # offline: synthetic + bundled real datasets
    python run_validation.py --openml     # also downloads ~17 extra real datasets from OpenML (needs internet)
    python run_validation.py --n-meta 300 # size of the learned advisor's training set (default 200)

Pipeline per dataset:  collect -> clean -> profile -> (a) advisor predicts | (b) all models cross-validated -> compare
Outputs go to results/ (CSV tables, summary.md, figures/*.png).
"""
import argparse
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from advisor.datasets import load_synthetic, load_real_offline, load_real_openml, random_synthetic, gaussian_equal_cov, \
    gaussian_unequal_cov, moons_noisy, circles
from advisor.preprocess import preprocess
from advisor.profiler import profile, META_COLUMNS
from advisor.rules import recommend, explain, PRIORITY
from advisor.evaluate import cross_validate_all, ground_truth, score_pick, MODEL_NAMES
from advisor.learned import LearnedAdvisor
from advisor import plots

warnings.filterwarnings("ignore")
OUT = "results"
FIG = os.path.join(OUT, "figures")


def analyse(d):
    """Run stages 2-4 on one dataset and return everything we need for evaluation."""
    t = time.time()
    X, y, cols, log = preprocess(d["X"], d["y"])
    prof = profile(X, y)
    rule = recommend(prof)
    fold_scores, metric, n_folds = cross_validate_all(X, y)
    gt = ground_truth(fold_scores, n_folds)
    return {"name": d["name"], "source": d["source"], "expected": d.get("expected"), "note": d.get("note", ""),
            "profile": prof, "rule": rule, "gt": gt, "metric": metric, "log": log, "seconds": time.time() - t}


def meta_example(seed):
    d = random_synthetic(seed)
    try:
        X, y, _, _ = preprocess(d["X"], d["y"])
        prof = profile(X, y)
        fs, _, nf = cross_validate_all(X, y, n_folds=5)
        return prof, ground_truth(fs, nf)["best"]
    except Exception:
        return None


def baseline_scores(gt, fixed):
    ranking = [fixed] + [m for m in PRIORITY if m != fixed]
    return score_pick(ranking, gt)


def random_scores(gt):
    best = gt["means"][gt["best"]]
    return {"top1_strict": 1 / 6, "top1_tied": len(gt["tied"]) / 6, "top2": 2 / 6,
            "regret": float(np.mean([best - v for v in gt["means"].values()]))}


def summarise(rows, method_key, group_name):
    return {"group": group_name, "method": method_key, "n_datasets": len(rows),
            "top1_strict": np.mean([r["top1_strict"] for r in rows]),
            "top1_tied": np.mean([r["top1_tied"] for r in rows]),
            "top2": np.mean([r["top2"] for r in rows]),
            "mean_regret": np.mean([r["regret"] for r in rows]),
            "max_regret": np.max([r["regret"] for r in rows])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--openml", action="store_true", help="also download extra real datasets from OpenML")
    ap.add_argument("--n-meta", type=int, default=200, help="random synthetic datasets for the learned advisor")
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)

    # ---------------- Stage 1: collect ----------------
    print("Stage 1: collecting datasets")
    datasets = load_synthetic() + load_real_offline()
    if args.openml:
        extra = load_real_openml()
        print(f"  + {len(extra)} OpenML datasets")
        datasets += extra
    n_syn = sum(d["source"] == "synthetic" for d in datasets)
    print(f"  {len(datasets)} datasets ({n_syn} synthetic, {len(datasets) - n_syn} real)")

    # ---------------- Stages 2-4 on every evaluation dataset ----------------
    print("Stages 2-4: clean -> profile -> advisor predicts -> 10-fold CV ground truth")
    results = Parallel(n_jobs=args.jobs)(delayed(analyse)(d) for d in datasets)

    # ---------------- Learned advisor (trained ONLY on random synthetic data) ----------------
    meta_path = os.path.join(OUT, "meta_training_set.csv")
    if os.path.exists(meta_path) and len(pd.read_csv(meta_path)) >= args.n_meta:
        meta = pd.read_csv(meta_path)
        print(f"Learned advisor: re-using {len(meta)} cached meta-examples")
    else:
        print(f"Learned advisor: building {args.n_meta} random synthetic meta-examples ...")
        ex = Parallel(n_jobs=args.jobs)(delayed(meta_example)(1000 + s) for s in range(args.n_meta))
        ex = [e for e in ex if e is not None]
        meta = pd.DataFrame([p for p, _ in ex])
        meta["best_model"] = [b for _, b in ex]
        meta.to_csv(meta_path, index=False)
    learned = LearnedAdvisor().fit(meta[META_COLUMNS].to_dict("records"), meta["best_model"].values)

    # ---------------- Stage 5: compare ----------------
    rows, per_method = [], {k: {"synthetic": [], "real": []} for k in
                            ["Rule advisor", "Learned advisor", "Always Logistic", "Always LDA", "Always KNN", "Random pick"]}
    for r in results:
        gt, prof = r["gt"], r["profile"]
        grp = "synthetic" if r["source"] == "synthetic" else "real"
        l_rank, _ = learned.rank(prof)
        sc = {"Rule advisor": score_pick(r["rule"]["ranking"], gt),
              "Learned advisor": score_pick(l_rank, gt),
              "Always Logistic": baseline_scores(gt, "Logistic"),
              "Always LDA": baseline_scores(gt, "LDA"),
              "Always KNN": baseline_scores(gt, "KNN"),
              "Random pick": random_scores(gt)}
        for k, v in sc.items():
            per_method[k][grp].append(v)
        row = {"dataset": r["name"], "group": grp, "source": r["source"], "note": r["note"],
               "theory_expects": r["expected"] or "",
               "advisor_pick": r["rule"]["ranking"][0], "advisor_2nd": r["rule"]["ranking"][1],
               "learned_pick": l_rank[0], "true_best": gt["best"], "statistically_tied": ", ".join(gt["tied"]),
               "advisor_correct_tied": sc["Rule advisor"]["top1_tied"],
               "advisor_correct_strict": sc["Rule advisor"]["top1_strict"],
               "advisor_regret": sc["Rule advisor"]["regret"], "learned_regret": sc["Learned advisor"]["regret"],
               "metric": r["metric"]}
        row.update({f"cv_{m}": gt["means"][m] for m in MODEL_NAMES})
        row.update({f"meta_{k}": prof[k] for k in META_COLUMNS})
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "validation_results.csv"), index=False)

    summary = []
    for k, g in per_method.items():
        for grp, label in [("synthetic", "Synthetic (known answer)"), ("real", "Real datasets")]:
            if g[grp]:
                summary.append(summarise(g[grp], k, label))
        summary.append(summarise(g["synthetic"] + g["real"], k, "All datasets"))
    summ = pd.DataFrame(summary)
    summ.to_csv(os.path.join(OUT, "summary.csv"), index=False)

    # explanations for every dataset
    with open(os.path.join(OUT, "explanations.txt"), "w", encoding="utf-8") as f:
        for r in results:
            f.write(f"=== {r['name']} ({r['source']}) ===\n{explain(r['rule'])}\n")
            f.write(f"True best by 10-fold CV: {r['gt']['best']}  | tied: {', '.join(r['gt']['tied'])}\n\n")

    # ---------------- Figures ----------------
    print("Drawing figures ...")
    save = lambda fig, name: (fig.savefig(os.path.join(FIG, name)), plots.plt.close(fig))
    real = res[res.group == "real"]
    syn = res[res.group == "synthetic"]
    save(plots.plot_confusion(real.advisor_pick, real.true_best, "Rule advisor vs truth - real datasets"),
         "confusion_real.png")
    save(plots.plot_confusion(syn.advisor_pick, syn.true_best, "Rule advisor vs truth - synthetic datasets"),
         "confusion_synthetic.png")
    for metric, ttl, yl, fn in [("top1_tied", "Top-1 accuracy (pick statistically tied with the best)", "datasets", "methods_top1_tied.png"),
                                ("top1_strict", "Top-1 accuracy (pick is exactly the best)", "datasets", "methods_top1_strict.png"),
                                ("mean_regret", "Average accuracy lost vs always choosing the best (lower is better)", "regret", "methods_regret.png")]:
        save(plots.plot_method_comparison(summ[summ.group != "All datasets"], metric, ttl, yl), fn)
    save(plots.plot_regret(res.dataset.tolist(), res.advisor_regret.tolist(), res.advisor_correct_tied.tolist()),
         "regret_per_dataset.png")
    save(plots.plot_accuracy_heatmap(res.dataset.tolist(), res[[f"cv_{m}" for m in MODEL_NAMES]].values),
         "cv_accuracy_heatmap.png")
    feat = ["pct_normal", "mean_abs_skew", "-log10(box_m_p)", "cov_dissimilarity", "linearity_gap", "within_class_corr",
            "max_vif", "outlier_pct", "rows_per_feature", "n_classes"]
    allmeta = pd.concat([meta[META_COLUMNS], res[[f"meta_{k}" for k in META_COLUMNS]].set_axis(META_COLUMNS, axis=1)])
    allmeta["box_m_p"] = -np.log10(allmeta["box_m_p"].astype(float).clip(lower=1e-300))
    allmeta["max_vif"] = np.log10(allmeta["max_vif"].astype(float).clip(lower=1))
    allmeta["rows_per_feature"] = np.log10(allmeta["rows_per_feature"].astype(float))
    allmeta = allmeta.rename(columns={"box_m_p": "-log10(box_m_p)"})
    winners = list(meta.best_model) + list(res.true_best)
    save(plots.plot_meta_by_winner(allmeta.reset_index(drop=True), winners, feat), "meta_features_by_winner.png")
    save(plots.plot_importances(learned.importances()), "learned_feature_importance.png")

    # decision-boundary gallery on 3 synthetic datasets + EDA panels for wine
    for fn, kw, nm, t in [(gaussian_equal_cov, dict(n=300, p=2, sep=1.6, seed=3), "boundaries_equal_cov.png",
                           "Equal covariance (LDA's assumption): straight boundaries are enough"),
                          (gaussian_unequal_cov, dict(n=300, p=2, sep=0.5, seed=4), "boundaries_unequal_cov.png",
                           "Unequal covariance (QDA's assumption): curved boundary needed"),
                          (moons_noisy, dict(n=300, noise=0.2, extra_dims=0), "boundaries_moons.png",
                           "Moons: no linear/quadratic rule fits, KNN adapts"),
                          (circles, dict(n=300), "boundaries_circles.png", "Circles: an exactly quadratic boundary")]:
        X, y = fn(**kw)
        save(plots.plot_decision_boundaries(X, y, t), nm)
    wine = [d for d in datasets if d["name"] == "wine"][0]
    X, y, cols, _ = preprocess(wine["X"], wine["y"])
    save(plots.plot_histograms(X, y, cols), "eda_wine_histograms.png")
    save(plots.plot_qq(X, y, cols), "eda_wine_qq.png")
    save(plots.plot_boxplots(X, cols), "eda_wine_boxplots.png")
    save(plots.plot_corr_heatmap(X, cols), "eda_wine_correlation.png")
    save(plots.plot_pca_scatter(X, y), "eda_wine_pca.png")

    # ---------------- Console + markdown summary ----------------
    show = summ.copy()
    for c in ["top1_strict", "top1_tied", "top2"]:
        show[c] = (show[c] * 100).round(1).astype(str) + "%"
    for c in ["mean_regret", "max_regret"]:
        show[c] = (show[c] * 100).round(2).astype(str) + "%"
    md = ["# Validation summary", "",
          f"Datasets: {len(res)} ({(res.group == 'synthetic').sum()} synthetic, {(res.group == 'real').sum()} real). "
          f"Learned advisor trained on {len(meta)} random synthetic datasets (none of the evaluation datasets).", "",
          show.to_markdown(index=False), "",
          "## Per-dataset results", "",
          res[["dataset", "group", "theory_expects", "advisor_pick", "learned_pick", "true_best", "statistically_tied",
               "advisor_regret"]].assign(advisor_regret=lambda d: (d.advisor_regret * 100).round(2).astype(str) + "%")
          .to_markdown(index=False)]
    if (res.theory_expects != "").any():
        s = res[res.theory_expects != ""]
        agree = (s.apply(lambda r: r.theory_expects in r.statistically_tied.split(", "), axis=1)).mean()
        md += ["", f"Synthetic sanity check: the theoretically expected model is in the CV tied-best set on "
                   f"{agree:.0%} of synthetic datasets."]
    open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8").write("\n".join(md))
    print("\n" + show.to_string(index=False))
    print(f"\nDone. Results in {OUT}/  (total {sum(r['seconds'] for r in results):.0f}s of model fitting)")


if __name__ == "__main__":
    main()
