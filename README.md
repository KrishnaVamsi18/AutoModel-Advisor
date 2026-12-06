# AutoModel Advisor

**Picks the best classification model from the statistical properties of the data — before training anything — and then proves whether it was right.**

DSF course project. Covers: distributions, hypothesis tests (Shapiro-Wilk, Box's M, paired t-test), correlation & covariance,
PCA, linear & logistic regression, LDA, QDA, Naive Bayes (Bayesian learning), KNN, bias-variance trade-off,
model accuracy, EDA visualisation (histograms, Q-Q plots, box plots, heat maps, scatter plots), imputation and de-duplication.

---

## 1. How to run (Anaconda + Jupyter Notebook)


|---|---|
| Full validation only | `python run_validation.py` |
| Same + 17 extra real datasets from OpenML (needs internet) | `python run_validation.py --openml` |
| Website only | `python -m streamlit run app.py` |

## 3. Demo script (for presentation)

1. Run the notebook to the end and open the website link → built-in dataset **syn_qda_n400_p5**: checklist shows ❌ equal covariance → advisor recommends **QDA** → press *Train all 6 models* → QDA wins, statistically better than all others.
2. Switch to **syn_moons_n400**: show a *failure* (advisor picks LDA, KNN wins) and explain why (see REPORT.md §6).
3. *Upload CSV* → `sample_data/breast_cancer_messy.csv`: section 0 picks the target column automatically (you can change it) and detects *classification*; then show the wrangling log (ID column dropped, 15 duplicates removed, missing values imputed, categorical encoded).
   Upload `sample_data/diabetes_regression.csv`: the target is a number, so it is detected as *regression* and turned into low / high classes.
4. *Validation results* page: advisor vs baselines charts.

## 4. Project structure

```
automodel_advisor/
├── advisor/
│   ├── datasets.py     Stage 1  synthetic generators (known answer) + real datasets (+ OpenML)
│   ├── preprocess.py   Stage 2  de-duplication, ID removal, imputation, one-hot encoding
│   ├── profiler.py     Stage 3  statistical tests -> 17 meta-features
│   ├── rules.py        Stage 4a rule-based advisor (scores + plain-English reasons)
│   ├── evaluate.py     Stage 4b 6 models, 10-fold CV, corrected paired t-test, metrics
│   ├── learned.py      Extension: meta-learning advisor (random forest on meta-features)
│   └── plots.py        all charts
├── run_validation.py   Stage 5  end-to-end evaluation -> results/
├── app.py              Streamlit demo website
├── AutoModel_Advisor.ipynb   main notebook: runs everything + launches the website
├── sample_data/        CSVs for the demo (incl. a deliberately messy one)
├── results/            summary.md, summary.csv, validation_results.csv, explanations.txt, figures/
└── REPORT.md           project report (method, results, failure analysis, viva Q&A)
```

## 5. Headline results (36 datasets: 16 synthetic, 20 real)

| Method | Exact best | Tied with best | Avg. accuracy lost |
|---|---|---|---|
| **Rule advisor** | **61.1%** | **94.4%** | **0.51%** |
| Learned advisor | 55.6% | 97.2% | 0.80% |
| Always Logistic | 27.8% | 72.2% | 6.00% |
| Always KNN | 22.2% | 80.6% | 2.82% |
| Random pick | 16.7% | 67.6% | 5.75% |

Full tables: `results/summary.md`. Discussion: `REPORT.md`.
