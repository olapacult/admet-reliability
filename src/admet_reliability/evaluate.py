"""
Evaluation metrics: regression (MAE, Spearman) and classification (AUROC, AUPRC).

YOUR TASK: fill in the three functions below (evaluate_regression,
evaluate_classification, evaluate) -- the signatures and docstrings are
already there, only the body (`...`) is missing.

Tests are ready in tests/test_evaluate.py -- run them as you go:
    python -m pytest tests/test_evaluate.py -v
Red until you're done. Keep adding code until it's green.

Useful imports from scikit-learn (see below) -- the rest is your logic.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score,  # this is AUPRC
    mean_absolute_error,
    roc_auc_score,
)


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute metrics for a regression task.

    Return a dict with two keys:
    - "mae": Mean Absolute Error (use sklearn's mean_absolute_error)
    - "spearman": Spearman rank correlation coefficient (use scipy's
      spearmanr -- NOTE: spearmanr returns an object with two fields,
      .statistic and .pvalue; you only need .statistic)

    Reminder from our conversation: MAE is the TDC-convention absolute
    error metric. Spearman tells you whether the MODEL RANKS molecules
    correctly (whether the one predicted "higher" is actually higher in
    reality), even if the raw numbers aren't perfectly matched -- robust
    to nonlinearity and outliers.
    """
    mea = mean_absolute_error(y_true, y_pred)
    spearman_result = spearmanr(y_true, y_pred)
    return{
        "mae": mea,
        "spearman": spearman_result.statistic,
    }

def evaluate_classification(y_true: np.ndarray, y_pred_proba: np.ndarray) -> dict[str, float]:
    """Compute metrics for a classification task.

    NOTE: y_pred_proba holds PROBABILITIES (numbers 0-1), NOT 0/1 labels
    -- exactly what models.predict() returns for classification. Both
    AUROC and AUPRC need probabilities, not hard labels.

    Return a dict with two keys:
    - "auroc": use sklearn's roc_auc_score
    - "auprc": use sklearn's average_precision_score (the mathematical
      equivalent of AUPRC in scikit-learn -- different name, same metric)

    Reminder from our conversation: why is AUPRC MORE IMPORTANT than AUROC
    for hERG (imbalanced: few cardiotoxic compounds)? (answer this
    yourself in a one-sentence code comment -- good exercise to check
    whether you can actually explain it)
    """
    auroc = roc_auc_score(y_true, y_pred_proba)
    auprc = average_precision_score(y_true, y_pred_proba)
    return {
        "auroc": auroc,
        "auprc": auprc,
    }



def evaluate(
    y_true: np.ndarray, y_pred: np.ndarray, task_type: str
) -> dict[str, float]:
    """Dispatcher function: calls evaluate_regression or
    evaluate_classification depending on task_type.

    task_type: "regression" or "classification"

    This is the function you'll use in the orchestration script --
    you don't need to remember which of the two functions above to call,
    this function decides for you based on task_type.

    If task_type is neither "regression" nor "classification", raise
    a ValueError with a clear message.
    """
    if task_type == "regression":
        return evaluate_regression(y_true, y_pred)
    elif task_type == "classification":
        return evaluate_classification(y_true, y_pred)
    else:
        raise ValueError(f"Unknown task_type: {task_type}")
