"""
main.py
-------
Entry point: run the full credit card fraud detection pipeline
end to end.

Usage:
    python main.py --csv path/to/creditcard.csv --out results/

This trains 3 model families (Logistic Regression, Random Forest,
XGBoost) under 2 imbalance-handling strategies (class weighting, SMOTE),
evaluates all 6 combinations on a held-out stratified test set, and
writes a comparison table + plots + markdown report to --out.
"""

import argparse
import os

from data_pipeline import load_data, basic_sanity_checks, engineer_features, split_and_scale
from models import train_all
from evaluate import evaluate_all, plot_confusion_matrices, plot_pr_roc_curves, write_report


def main():
    parser = argparse.ArgumentParser(description="Credit card fraud detection pipeline")
    parser.add_argument("--csv", required=True, help="Path to creditcard.csv")
    parser.add_argument("--out", default="results", help="Output directory for report/plots")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    print("=" * 60)
    print("STEP 1: Loading data")
    print("=" * 60)
    df = load_data(args.csv)
    basic_sanity_checks(df)

    print("\n" + "=" * 60)
    print("STEP 2: Feature engineering")
    print("=" * 60)
    df = engineer_features(df)

    print("\n" + "=" * 60)
    print("STEP 3: Train/test split + scaling")
    print("=" * 60)
    X_train, X_test, y_train, y_test, scaler = split_and_scale(
        df, test_size=args.test_size, random_state=args.seed
    )
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    print("\n" + "=" * 60)
    print("STEP 4: Training models (class_weight + SMOTE strategies)")
    print("=" * 60)
    trained_models = train_all(X_train, y_train, random_state=args.seed)

    print("\n" + "=" * 60)
    print("STEP 5: Evaluation")
    print("=" * 60)
    results_df, rows = evaluate_all(trained_models, X_test, y_test)
    print("\n" + results_df.to_string(index=False))

    plot_confusion_matrices(rows, y_test, args.out)
    plot_pr_roc_curves(rows, y_test, args.out)
    write_report(results_df, args.out)

    results_df.to_csv(os.path.join(args.out, "results_table.csv"), index=False)
    print(f"\nAll done. See {args.out}/ for the full report, plots, and results table.")


if __name__ == "__main__":
    main()
