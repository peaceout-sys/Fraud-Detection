# Fraud Detection - Model Evaluation Report

## Summary

Trained 3 model types x 2 imbalance-handling
strategies (class weighting vs SMOTE oversampling) on the Kaggle Credit
Card Fraud dataset (284,807 transactions, ~0.17% fraud rate).

**Best model by PR-AUC:** Random Forest (class_weight) -
PR-AUC = 0.8520, Recall = 0.7755,
Precision = 0.9048

PR-AUC (Precision-Recall AUC) is the primary metric here rather than
accuracy or plain ROC-AUC, because with a ~0.17% positive rate a model
that predicts "not fraud" for everything scores 99.8% accuracy while
being useless. PR-AUC and Recall better reflect real-world cost: missing
fraud (false negative) is expensive, so recall matters, but too many
false positives creates alert fatigue for the fraud team, so precision
still needs to be tracked alongside it.

## Full Results

| Model               | Strategy     |   Precision |   Recall |     F1 |   ROC-AUC |   PR-AUC |
|:--------------------|:-------------|------------:|---------:|-------:|----------:|---------:|
| Random Forest       | class_weight |      0.9048 |   0.7755 | 0.8352 |    0.9617 |   0.8520 |
| Gradient Boosting   | smote        |      0.3465 |   0.8980 | 0.5000 |    0.9777 |   0.8519 |
| Random Forest       | smote        |      0.6723 |   0.8163 | 0.7373 |    0.9594 |   0.8427 |
| Logistic Regression | smote        |      0.0544 |   0.9184 | 0.1027 |    0.9698 |   0.7186 |
| Logistic Regression | class_weight |      0.0555 |   0.9082 | 0.1045 |    0.9710 |   0.7127 |
| Gradient Boosting   | class_weight |      0.2591 |   0.8673 | 0.3991 |    0.9758 |   0.6427 |

## Files

- `confusion_matrices.png` - per-model confusion matrices on the test set
- `pr_roc_curves.png` - Precision-Recall and ROC curves for all models

## Note on this run

Trained and evaluated on the real 284,807-row dataset in a single-core
sandbox. `Random Forest` used 100 trees (class_weight) / 60 trees (SMOTE)
here to keep runtime reasonable on 1 CPU core, instead of the 300 in the
shipped default config — on a normal multi-core machine you can push
`n_estimators` back up to 300, which should push Random Forest's
already-leading PR-AUC even higher.
