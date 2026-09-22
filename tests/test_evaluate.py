"""
Tests for the evaluate module. These tests are ALREADY DONE -- your job is
to write the code in evaluate.py so that these tests pass.

Run them as you go:
    python -m pytest tests/test_evaluate.py -v
"""

import numpy as np
import pytest

from admet_reliability.evaluate import evaluate, evaluate_classification, evaluate_regression


# ---- Regression tests ----

def test_evaluate_regression_returns_expected_keys():
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.1, 2.1, 2.9, 4.2, 4.8])
    result = evaluate_regression(y_true, y_pred)
    assert "mae" in result
    assert "spearman" in result


def test_evaluate_regression_perfect_prediction():
    # perfect prediction -- MAE=0, Spearman=1.0
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    result = evaluate_regression(y_true, y_pred)
    assert result["mae"] == pytest.approx(0.0, abs=1e-6)
    assert result["spearman"] == pytest.approx(1.0, abs=1e-6)


def test_evaluate_regression_known_mae():
    # hand-computed example: |1-2| + |2-2| + |3-5| = 1+0+2 = 3, MAE = 3/3 = 1.0
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([2.0, 2.0, 5.0])
    result = evaluate_regression(y_true, y_pred)
    assert result["mae"] == pytest.approx(1.0, abs=1e-6)


def test_evaluate_regression_perfect_rank_but_imperfect_values():
    # the values aren't identical, but the ORDER (ranking) is perfectly
    # preserved -- Spearman should be 1.0 even though MAE > 0
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([10.0, 20.0, 30.0])  # different scale, but same order
    result = evaluate_regression(y_true, y_pred)
    assert result["spearman"] == pytest.approx(1.0, abs=1e-6)
    assert result["mae"] > 0  # because the values aren't identical


# ---- Classification tests ----

def test_evaluate_classification_returns_expected_keys():
    y_true = np.array([0, 0, 1, 1])
    y_pred_proba = np.array([0.1, 0.4, 0.6, 0.9])
    result = evaluate_classification(y_true, y_pred_proba)
    assert "auroc" in result
    assert "auprc" in result


def test_evaluate_classification_perfect_separation():
    # model perfectly separates the classes -- AUROC=1.0
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_pred_proba = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    result = evaluate_classification(y_true, y_pred_proba)
    assert result["auroc"] == pytest.approx(1.0, abs=1e-6)


def test_evaluate_classification_random_guessing():
    # random guessing on balanced data -- AUROC close to 0.5
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, 2, size=1000)
    y_pred_proba = rng.random(1000)  # completely random predictions
    result = evaluate_classification(y_true, y_pred_proba)
    assert 0.4 < result["auroc"] < 0.6


def test_evaluate_classification_values_in_valid_range():
    y_true = np.array([0, 1, 0, 1, 1])
    y_pred_proba = np.array([0.2, 0.8, 0.3, 0.6, 0.9])
    result = evaluate_classification(y_true, y_pred_proba)
    assert 0.0 <= result["auroc"] <= 1.0
    assert 0.0 <= result["auprc"] <= 1.0


# ---- Tests for the evaluate() dispatcher ----

def test_evaluate_dispatches_to_regression():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 3.0])
    result = evaluate(y_true, y_pred, task_type="regression")
    assert "mae" in result
    assert "auroc" not in result


def test_evaluate_dispatches_to_classification():
    y_true = np.array([0, 1, 0, 1])
    y_pred_proba = np.array([0.1, 0.9, 0.2, 0.8])
    result = evaluate(y_true, y_pred_proba, task_type="classification")
    assert "auroc" in result
    assert "mae" not in result


def test_evaluate_raises_on_invalid_task_type():
    y_true = np.array([1.0, 2.0])
    y_pred = np.array([1.0, 2.0])
    with pytest.raises(ValueError):
        evaluate(y_true, y_pred, task_type="unknown_type")
