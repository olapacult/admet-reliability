"""
Shared code for the analysis scripts (bootstrap.py, diagnostics.py).

Reproduces exactly the same splits and models as run_caco2_baseline.py
(Morgan fingerprint, test_size=0.2, similarity threshold=0.4), so the
analyses use exactly the same predictions that produced the results in
results/. The endpoint is a parameter (the ENDPOINTS list and
result_path() come from run_caco2_baseline.py).

Predictions are cached in cache/predictions/ (git-ignored), because
training RF on the larger endpoints takes minutes. The cache can never
silently go stale: every use checks MAE against the JSON files in
results/ (check_against_results).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from tdc.single_pred import ADME

from admet_reliability.featurization import featurize_batch
from admet_reliability.models import predict, train_model
from admet_reliability.splits import (
    random_split,
    scaffold_split,
    similarity_threshold_split,
)

from run_caco2_baseline import ENDPOINTS, result_path  # noqa: E402  (single source of truth)

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = REPO_ROOT / "cache" / "predictions"
SEEDS = [0, 1, 42, 123]
SPLITS = ["random", "scaffold", "similarity"]
MODELS = ["random_forest", "xgboost"]
TEST_SIZE = 0.2
THRESHOLD = 0.4


def add_endpoint_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--endpoint", choices=sorted(ENDPOINTS), default="Caco2_Wang")


def load_data(endpoint: str) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Returns (X, smiles, y) after filtering out invalid SMILES."""
    df = ADME(name=endpoint, path=str(REPO_ROOT / "data")).get_data()
    smiles_all = df["Drug"].tolist()
    X, valid_idx = featurize_batch(smiles_all, representation="fingerprint")
    smiles = [smiles_all[i] for i in valid_idx]
    y = df["Y"].to_numpy(dtype=float)[valid_idx]
    return X, smiles, y


def make_splits(smiles: list[str], seed: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The three splits for one seed: {name: (train_idx, test_idx)}."""
    return {
        "random": random_split(len(smiles), TEST_SIZE, seed),
        "scaffold": scaffold_split(smiles, TEST_SIZE, seed),
        "similarity": similarity_threshold_split(smiles, TEST_SIZE, THRESHOLD, seed),
    }


def split_predictions(
    endpoint: str, model_name: str, X: np.ndarray, y: np.ndarray,
    splits: dict[str, tuple[np.ndarray, np.ndarray]], seed: int,
    refresh: bool = False,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Trains a model on each split and returns {split: (test_idx, y_pred)}.

    scaffold and similarity share an identical training set, so we train
    the model once and reuse it for both (same result as training
    separately). The result is cached in cache/predictions/; refresh=True
    forces retraining. The cache is only valid if the test indices match
    the current splits.
    """
    cache_path = CACHE_DIR / f"{endpoint.lower()}_{model_name}_seed{seed}.npz"
    if cache_path.exists() and not refresh:
        with np.load(cache_path) as z:
            if all(name + "_test" in z and np.array_equal(z[name + "_test"], te)
                   for name, (_, te) in splits.items()):
                return {name: (splits[name][1], z[name + "_pred"]) for name in splits}

    trained_by_train_set: dict[tuple, object] = {}
    out = {}
    for name, (train_idx, test_idx) in splits.items():
        key = tuple(train_idx.tolist())
        if key not in trained_by_train_set:
            trained_by_train_set[key] = train_model(
                model_name, ENDPOINTS[endpoint], X[train_idx], y[train_idx], seed=seed)
        out[name] = (test_idx, predict(trained_by_train_set[key], X[test_idx]))

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **{f"{n}_{k}": v for n, (te, p) in out.items()
                            for k, v in (("test", te), ("pred", p))})
    return out


def check_against_results(endpoint: str, model_name: str, split: str, seed: int,
                          y_test: np.ndarray, y_pred: np.ndarray) -> None:
    """Sanity check: MAE reproduced here must match the JSON in results/."""
    path = result_path(endpoint, split, model_name, seed)
    expected = json.loads(path.read_text())["metrics"]["mae"]
    got = float(np.abs(y_test - y_pred).mean())
    if abs(got - expected) > 1e-9:
        raise AssertionError(
            f"{path.name}: reproduced MAE {got:.6f} != saved {expected:.6f}")
