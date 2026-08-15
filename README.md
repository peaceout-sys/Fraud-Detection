# Credit Card Fraud Detection

A full ML pipeline for detecting fraudulent credit card transactions on
the [Kaggle Credit Card Fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
(284,807 transactions, ~0.17% fraud rate).

## What this project does

- **Data pipeline**: loading, sanity checks (nulls, duplicates, class balance),
  feature engineering (log-transformed Amount, hour-of-day from Time),
  stratified train/test split, scaling.
- **Imbalance handling**: compares two standard strategies head-to-head —
  class weighting (`class_weight='balanced'` / sample weights) vs.
  SMOTE oversampling (implemented from scratch with `NearestNeighbors`,
  no external imbalance library required), applied only to the training
  set to avoid data leakage.
- **Models**: Logistic Regression (baseline), Random Forest, Histogram
  Gradient Boosting (sklearn's boosting implementation) — 6 total
  model/strategy combinations trained and compared.
- **Evaluation**: Precision, Recall, F1, ROC-AUC, and PR-AUC (the metric
  that actually matters on a ~0.17% positive class), plus confusion
  matrices and PR/ROC curve plots for every combination.

## Why PR-AUC, not accuracy

With 492 frauds out of 284,807 transactions, a model that predicts
"not fraud" every single time scores 99.83% accuracy while catching
zero fraud. Precision-Recall AUC (and Recall specifically) is the metric
that reflects whether the model is actually useful for a fraud team.

## Usage

```bash
pip install -r requirements.txt
python main.py --csv creditcard.csv --out results/
```

Outputs (in `results/`):
- `results_table.csv` — metrics for every model/strategy combination
- `evaluation_report.md` — written summary with the best model highlighted
- `confusion_matrices.png`
- `pr_roc_curves.png`

## Project structure

```
fraud_detection/
├── data_pipeline.py   # loading, cleaning, feature engineering, splitting
├── models.py           # model zoo + imbalance strategies (class_weight, SMOTE)
├── evaluate.py          # metrics, plots, report generation
├── main.py              # CLI entry point, runs everything end to end
├── requirements.txt
└── README.md
```

## Dataset

Download `creditcard.csv` from Kaggle:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Features V1–V28 are PCA components (anonymized for confidentiality);
`Time` is seconds elapsed since the first transaction; `Amount` is the
transaction amount; `Class` is 1 for fraud, 0 otherwise.
