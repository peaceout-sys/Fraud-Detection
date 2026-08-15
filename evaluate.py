"""
evaluate.py
-----------
Evaluates every trained model on the held-out test set and produces
a comparison table + confusion matrices + PR/ROC curves.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)


def evaluate_model(model, X_test, y_test, name: str, strategy: str) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    return {
        "Model": name,
        "Strategy": strategy,
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_proba),
        "PR-AUC": average_precision_score(y_test, y_proba),
        "_y_pred": y_pred,
        "_y_proba": y_proba,
    }


def evaluate_all(trained_models, X_test, y_test) -> pd.DataFrame:
    rows = []
    for tm in trained_models:
        result = evaluate_model(tm.model, X_test, y_test, tm.name, tm.strategy)
        rows.append(result)

    results_df = pd.DataFrame(rows).drop(columns=["_y_pred", "_y_proba"])
    results_df = results_df.sort_values("PR-AUC", ascending=False).reset_index(drop=True)
    return results_df, rows


def plot_confusion_matrices(rows, y_test, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    n = len(rows)
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(5 * ((n + 1) // 2), 9))
    axes = axes.flatten()

    for i, r in enumerate(rows):
        cm = confusion_matrix(y_test, r["_y_pred"])
        ax = axes[i]
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(f'{r["Model"]}\n({r["Strategy"]})', fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Legit", "Fraud"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Legit", "Fraud"])
        for x in range(2):
            for y in range(2):
                ax.text(y, x, cm[x, y], ha="center", va="center",
                         color="white" if cm[x, y] > cm.max() / 2 else "black")

    for j in range(len(rows), len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    path = os.path.join(out_dir, "confusion_matrices.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")


def plot_pr_roc_curves(rows, y_test, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    for r in rows:
        precision, recall, _ = precision_recall_curve(y_test, r["_y_proba"])
        ax1.plot(recall, precision, label=f'{r["Model"]} ({r["Strategy"]})')

        fpr, tpr, _ = roc_curve(y_test, r["_y_proba"])
        ax2.plot(fpr, tpr, label=f'{r["Model"]} ({r["Strategy"]})')

    ax1.set_xlabel("Recall"); ax1.set_ylabel("Precision")
    ax1.set_title("Precision-Recall Curves")
    ax1.legend(fontsize=7)

    ax2.plot([0, 1], [0, 1], "k--", alpha=0.3)
    ax2.set_xlabel("False Positive Rate"); ax2.set_ylabel("True Positive Rate")
    ax2.set_title("ROC Curves")
    ax2.legend(fontsize=7)

    plt.tight_layout()
    path = os.path.join(out_dir, "pr_roc_curves.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")


def write_report(results_df: pd.DataFrame, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    best = results_df.iloc[0]
    report = f"""# Fraud Detection - Model Evaluation Report

## Summary

Trained {results_df['Model'].nunique()} model types x 2 imbalance-handling
strategies (class weighting vs SMOTE oversampling) on the Kaggle Credit
Card Fraud dataset (284,807 transactions, ~0.17% fraud rate).

**Best model by PR-AUC:** {best['Model']} ({best['Strategy']}) -
PR-AUC = {best['PR-AUC']:.4f}, Recall = {best['Recall']:.4f},
Precision = {best['Precision']:.4f}

PR-AUC (Precision-Recall AUC) is the primary metric here rather than
accuracy or plain ROC-AUC, because with a ~0.17% positive rate a model
that predicts "not fraud" for everything scores 99.8% accuracy while
being useless. PR-AUC and Recall better reflect real-world cost: missing
fraud (false negative) is expensive, so recall matters, but too many
false positives creates alert fatigue for the fraud team, so precision
still needs to be tracked alongside it.

## Full Results

{results_df.to_markdown(index=False, floatfmt=".4f")}

## Files

- `confusion_matrices.png` - per-model confusion matrices on the test set
- `pr_roc_curves.png` - Precision-Recall and ROC curves for all models
"""
    path = os.path.join(out_dir, "evaluation_report.md")
    with open(path, "w") as f:
        f.write(report)
    print(f"Saved {path}")
