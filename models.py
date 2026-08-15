"""
models.py
---------
Trains and compares several models + imbalance-handling strategies.

Why this matters for fraud detection specifically:
  - Accuracy is meaningless here (predicting "not fraud" always gets 99.8%).
  - We care about Precision, Recall, F1, ROC-AUC, and especially PR-AUC
    (Precision-Recall AUC is the standard metric for heavily imbalanced
    problems since ROC-AUC can look deceptively good).
  - We compare: class weighting vs SMOTE oversampling, and Logistic
    Regression (fast, interpretable baseline), Random Forest, and
    Histogram Gradient Boosting (sklearn's boosting implementation,
    very competitive with XGBoost on tabular data and dependency-free).

Note on SMOTE: implemented from scratch here with sklearn's
NearestNeighbors rather than pulling in imbalanced-learn, so the whole
project only depends on scikit-learn/pandas/numpy/matplotlib.
"""

from dataclasses import dataclass
from typing import Dict, Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import NearestNeighbors


@dataclass
class TrainedModel:
    name: str
    model: Any
    strategy: str  # 'class_weight' or 'smote'


def get_model_zoo(random_state: int = 42) -> Dict[str, Any]:
    """Return unfitted model instances, each configured to handle
    class imbalance via class_weight where supported."""
    return {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=random_state
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state,
        ),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_depth=6,
            random_state=random_state,
            # class_weight set dynamically per-strategy below
        ),
    }


def smote_oversample(X: pd.DataFrame, y: pd.Series, k: int = 5, random_state: int = 42):
    """
    From-scratch SMOTE (Synthetic Minority Over-sampling Technique).

    For each minority-class sample, find its k nearest minority-class
    neighbors and generate a synthetic point somewhere along the line
    segment to a randomly chosen neighbor. Repeat until the minority
    class matches the majority class count.

    Only ever applied to the training set - applying it before the
    train/test split (or to the test set) would leak synthetic fraud
    patterns into evaluation and inflate scores artificially.
    """
    rng = np.random.RandomState(random_state)

    X_arr = X.to_numpy()
    y_arr = y.to_numpy()

    minority_class = 1
    X_min = X_arr[y_arr == minority_class]
    n_min = X_min.shape[0]
    n_maj = (y_arr != minority_class).sum()
    n_to_generate = n_maj - n_min

    if n_to_generate <= 0:
        return X.copy(), y.copy()

    k_eff = min(k, n_min - 1)
    nn = NearestNeighbors(n_neighbors=k_eff + 1).fit(X_min)
    _, neighbor_idx = nn.kneighbors(X_min)

    synthetic = np.empty((n_to_generate, X_arr.shape[1]), dtype=X_arr.dtype)
    for i in range(n_to_generate):
        sample_idx = rng.randint(0, n_min)
        neighbor_choice = rng.randint(1, k_eff + 1)  # skip index 0 (itself)
        neighbor = X_min[neighbor_idx[sample_idx, neighbor_choice]]
        base = X_min[sample_idx]
        gap = rng.rand()
        synthetic[i] = base + gap * (neighbor - base)

    X_res = np.vstack([X_arr, synthetic])
    y_res = np.concatenate([y_arr, np.full(n_to_generate, minority_class)])

    # shuffle so the synthetic block isn't all at the end
    shuffle_idx = rng.permutation(len(y_res))
    X_res = pd.DataFrame(X_res[shuffle_idx], columns=X.columns)
    y_res = pd.Series(y_res[shuffle_idx], name=y.name)

    print(f"After SMOTE: {y_res.value_counts().to_dict()}")
    return X_res, y_res


def train_all(X_train, y_train, random_state: int = 42):
    """
    Trains every model in the zoo under two imbalance strategies:
      1. class_weight='balanced' (model-level reweighting, no extra data)
      2. SMOTE oversampling (data-level, synthetic minority samples)

    Returns a list of TrainedModel so the evaluation step can compare
    all combinations side by side.
    """
    trained = []

    # --- Strategy 1: class weighting, train on original imbalanced data ---
    models = get_model_zoo(random_state)
    sample_weight = np.where(y_train == 1,
                              (y_train == 0).sum() / (y_train == 1).sum(),
                              1.0)

    for name, model in models.items():
        print(f"Training {name} (class_weight strategy)...")
        if name == "Gradient Boosting":
            model.fit(X_train, y_train, sample_weight=sample_weight)
        else:
            model.fit(X_train, y_train)
        trained.append(TrainedModel(name, model, "class_weight"))

    # --- Strategy 2: SMOTE oversampling ---
    X_res, y_res = smote_oversample(X_train, y_train, random_state=random_state)
    models_smote = get_model_zoo(random_state)

    for name, model in models_smote.items():
        print(f"Training {name} (SMOTE strategy)...")
        model.fit(X_res, y_res)
        trained.append(TrainedModel(name, model, "smote"))

    return trained
