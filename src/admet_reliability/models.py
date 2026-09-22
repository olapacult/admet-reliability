"""
Baseline models: Random Forest and XGBoost.

Deliberately simple, with default/lightly-tuned hyperparameters -- this is
a study of EVALUATION reliability, not a race for the best model. The same
model (same hyperparameters) is used in Pillar 2 to compare splits, so it's
essential that training is deterministic (seed) and identical every time
you call it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor

TaskType = Literal["regression", "classification"]
ModelName = Literal["random_forest", "xgboost"]


@dataclass
class TrainedModel:
    """Container for a trained model + metadata, so you don't lose context
    (which task, which model) along the way when comparing results."""

    model: object
    model_name: ModelName
    task_type: TaskType


def build_model(
    model_name: ModelName,
    task_type: TaskType,
    seed: int = 42,
    class_weight_balanced: bool = False,
):
    """Creates a model with the given configuration, but does NOT train it.

    class_weight_balanced: set True for imbalanced classification tasks
    (your case: hERG) -- makes the model penalize errors on the rarer
    class more heavily, instead of treating it as "noise".
    """
    if model_name == "random_forest":
        if task_type == "regression":
            return RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=-1)
        else:
            kwargs = {"n_estimators": 200, "random_state": seed, "n_jobs": -1}
            if class_weight_balanced:
                kwargs["class_weight"] = "balanced"
            return RandomForestClassifier(**kwargs)

    elif model_name == "xgboost":
        if task_type == "regression":
            return XGBRegressor(
                n_estimators=200, random_state=seed, n_jobs=-1, verbosity=0
            )
        else:
            kwargs = {
                "n_estimators": 200,
                "random_state": seed,
                "n_jobs": -1,
                "verbosity": 0,
            }
            if class_weight_balanced:
                # XGBoost has no class_weight -- the equivalent is
                # scale_pos_weight, but that requires knowing the class
                # ratio, so we compute it in train_model
                kwargs["_needs_scale_pos_weight"] = True
            return XGBClassifier(**{k: v for k, v in kwargs.items() if not k.startswith("_")})

    raise ValueError(f"Unknown model_name: {model_name}")


def train_model(
    model_name: ModelName,
    task_type: TaskType,
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
    class_weight_balanced: bool = False,
) -> TrainedModel:
    """Builds and trains a model on the training data.

    This is the function you'll use in the orchestration script
    (load data -> featurize -> HERE -> evaluate).
    """
    model = build_model(model_name, task_type, seed, class_weight_balanced)

    if (
        model_name == "xgboost"
        and task_type == "classification"
        and class_weight_balanced
    ):
        # manually compute the minority-class weight for XGBoost
        n_pos = int(np.sum(y_train == 1))
        n_neg = int(np.sum(y_train == 0))
        scale_pos_weight = n_neg / max(n_pos, 1)
        model.set_params(scale_pos_weight=scale_pos_weight)

    model.fit(X_train, y_train)
    return TrainedModel(model=model, model_name=model_name, task_type=task_type)


def predict(trained: TrainedModel, X: np.ndarray) -> np.ndarray:
    """Predicts. For classification, returns the PROBABILITY of class 1
    (not the 0/1 label itself) -- needed for AUROC/AUPRC in evaluate.py."""
    if trained.task_type == "classification":
        return trained.model.predict_proba(X)[:, 1]
    return trained.model.predict(X)
