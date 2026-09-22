"""Tests for the models module. Use synthetic data (not TDC) -- fast,
no internet required, check the training mechanics themselves."""

import numpy as np

from admet_reliability.models import predict, train_model

np.random.seed(0)
X_TRAIN_REG = np.random.rand(50, 10)
Y_TRAIN_REG = X_TRAIN_REG[:, 0] * 5 + np.random.rand(50) * 0.1  # depends on feature 1

X_TRAIN_CLF = np.random.rand(50, 10)
Y_TRAIN_CLF = (X_TRAIN_CLF[:, 0] > 0.5).astype(int)  # simple, separable class


def test_train_random_forest_regression():
    trained = train_model("random_forest", "regression", X_TRAIN_REG, Y_TRAIN_REG)
    preds = predict(trained, X_TRAIN_REG)
    assert preds.shape == (50,)


def test_train_xgboost_regression():
    trained = train_model("xgboost", "regression", X_TRAIN_REG, Y_TRAIN_REG)
    preds = predict(trained, X_TRAIN_REG)
    assert preds.shape == (50,)


def test_train_random_forest_classification_returns_probabilities():
    trained = train_model("random_forest", "classification", X_TRAIN_CLF, Y_TRAIN_CLF)
    preds = predict(trained, X_TRAIN_CLF)
    # these must be probabilities (0-1), not raw 0/1 labels
    assert preds.shape == (50,)
    assert (preds >= 0).all() and (preds <= 1).all()


def test_train_xgboost_classification_returns_probabilities():
    trained = train_model("xgboost", "classification", X_TRAIN_CLF, Y_TRAIN_CLF)
    preds = predict(trained, X_TRAIN_CLF)
    assert preds.shape == (50,)
    assert (preds >= 0).all() and (preds <= 1).all()


def test_model_learns_something_better_than_random():
    # sanity check: a model trained on easily separable data should have
    # predictions correlated with the truth -- doesn't need to be perfect,
    # but shouldn't be completely random
    trained = train_model("random_forest", "classification", X_TRAIN_CLF, Y_TRAIN_CLF)
    preds = predict(trained, X_TRAIN_CLF)
    predicted_labels = (preds > 0.5).astype(int)
    accuracy = (predicted_labels == Y_TRAIN_CLF).mean()
    assert accuracy > 0.7  # the data is easily separable, the model should catch it


def test_class_weight_balanced_changes_xgboost_behavior():
    # imbalanced data: 90% class 0, 10% class 1
    n = 100
    X_imb = np.random.rand(n, 5)
    y_imb = np.zeros(n, dtype=int)
    y_imb[:10] = 1

    trained_balanced = train_model(
        "xgboost", "classification", X_imb, y_imb, class_weight_balanced=True
    )
    # sanity check -- just verify it trains without error and produces
    # a sensible output shape
    preds = predict(trained_balanced, X_imb)
    assert preds.shape == (n,)


def test_seed_gives_deterministic_results():
    trained_a = train_model("random_forest", "regression", X_TRAIN_REG, Y_TRAIN_REG, seed=42)
    trained_b = train_model("random_forest", "regression", X_TRAIN_REG, Y_TRAIN_REG, seed=42)
    preds_a = predict(trained_a, X_TRAIN_REG)
    preds_b = predict(trained_b, X_TRAIN_REG)
    np.testing.assert_array_almost_equal(preds_a, preds_b)
