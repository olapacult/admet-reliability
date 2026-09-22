"""
Project baseline (Pillar 1): one run of endpoint x model x split x seed.

TDC (raw data) -> featurization (Morgan) -> split -> model ->
metrics (MAE, Spearman). The result is printed and saved to results/.
Defaults to Caco2_Wang; regression endpoints from ENDPOINTS are supported.

Usage (from the repo root):
    python scripts/run_caco2_baseline.py
    python scripts/run_caco2_baseline.py --model xgboost --seed 7
    python scripts/run_caco2_baseline.py --split random
    python scripts/run_caco2_baseline.py --split similarity --threshold 0.4
    python scripts/run_caco2_baseline.py --endpoint Lipophilicity_AstraZeneca
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from tdc.single_pred import ADME

from admet_reliability.evaluate import evaluate
from admet_reliability.featurization import featurize_batch
from admet_reliability.models import predict, train_model
from admet_reliability.splits import (
    get_scaffold,
    random_split,
    scaffold_split,
    similarity_threshold_split,
)

# TDC endpoint -> task type. Regression only: the reference point in the
# result (baseline_mean_predictor_mae) is computed for MAE and doesn't
# make sense for classification.
ENDPOINTS = {
    "Caco2_Wang": "regression",
    "Lipophilicity_AstraZeneca": "regression",
}
REPO_ROOT = Path(__file__).resolve().parents[1]


def result_path(endpoint: str, split: str, model_name: str, seed: int) -> Path:
    return REPO_ROOT / "results" / f"{endpoint.lower()}_{split}_{model_name}_seed{seed}.json"


def run(endpoint: str, model_name: str, seed: int, test_size: float, split: str,
        threshold: float) -> dict:
    task_type = ENDPOINTS[endpoint]

    # 1. Data: raw DataFrame (Drug, Y columns). We do the split ourselves.
    df = ADME(name=endpoint, path=str(REPO_ROOT / "data")).get_data()
    smiles_all = df["Drug"].tolist()
    y_all = df["Y"].to_numpy(dtype=float)

    # 2. Featurization. We filter SMILES and y by valid_indices BEFORE the
    #    split, so that split indices line up with the rows of X.
    X, valid_idx = featurize_batch(smiles_all, representation="fingerprint")
    smiles = [smiles_all[i] for i in valid_idx]
    y = y_all[valid_idx]
    n_dropped = len(smiles_all) - len(valid_idx)

    # 3. Split. For scaffold, a hard check for zero scaffold leakage;
    #    for random, scaffolds overlap on purpose (that's the point of the
    #    comparison). similarity = scaffold + dropping test molecules with
    #    Tanimoto > threshold to train.
    n_test_removed = 0  # test dropped by the similarity filter (similarity split only)
    if split == "random":
        train_idx, test_idx = random_split(len(smiles), test_size=test_size, seed=seed)
    elif split == "scaffold":
        train_idx, test_idx = scaffold_split(smiles, test_size=test_size, seed=seed)
    else:
        train_idx, test_idx = similarity_threshold_split(
            smiles, test_size=test_size, threshold=threshold, seed=seed)
        _, scaffold_test_idx = scaffold_split(smiles, test_size=test_size, seed=seed)
        n_test_removed = len(scaffold_test_idx) - len(test_idx)
    train_scaf = {get_scaffold(smiles[i]) for i in train_idx}
    test_scaf = {get_scaffold(smiles[i]) for i in test_idx}
    if split != "random":
        assert not (train_scaf & test_scaf), "Scaffold leakage between train and test!"

    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # 4. Model + prediction + metrics
    trained = train_model(model_name, task_type, X_train, y_train, seed=seed)
    metrics = evaluate(y_test, predict(trained, X_test), task_type)
    metrics = {k: float(v) for k, v in metrics.items()}

    # Reference point: an "always predict the training mean" model --
    # shows how much the model actually adds over having no information.
    baseline = evaluate(y_test, np.full_like(y_test, y_train.mean()), task_type)

    return {
        "endpoint": endpoint,
        "split": split,
        "representation": "morgan_fingerprint",
        "model": model_name,
        "seed": seed,
        "test_size": test_size,
        "n_total": len(smiles_all),
        "n_dropped_invalid": n_dropped,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "n_scaffolds_train": len(train_scaf),
        "n_scaffolds_test": len(test_scaf),
        "similarity_threshold": threshold if split == "similarity" else None,
        "n_test_removed_by_similarity": n_test_removed,
        "n_scaffolds_shared": len(train_scaf & test_scaf),
        "metrics": metrics,
        "baseline_mean_predictor_mae": float(baseline["mae"]),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--endpoint", choices=sorted(ENDPOINTS), default="Caco2_Wang")
    parser.add_argument("--model", choices=["random_forest", "xgboost"],
                        default="random_forest")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", choices=["scaffold", "random", "similarity"],
                        default="scaffold")
    parser.add_argument("--threshold", type=float, default=0.4,
                        help="Tanimoto threshold for --split similarity")
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()

    result = run(args.endpoint, args.model, args.seed, args.test_size, args.split,
                 args.threshold)

    m = result["metrics"]
    print(f"\n=== {result['endpoint']} | {result['split']} split | {result['model']} "
          f"| seed={result['seed']} ===")
    print(f"Molecules: {result['n_total']} "
          f"(dropped as invalid: {result['n_dropped_invalid']})")
    print(f"Train: {result['n_train']} ({result['n_scaffolds_train']} scaffolds) | "
          f"Test: {result['n_test']} ({result['n_scaffolds_test']} scaffolds) | "
          f"shared scaffolds: {result['n_scaffolds_shared']}")
    if result["split"] == "similarity":
        print(f"Removed from test (Tanimoto > {result['similarity_threshold']}): "
              f"{result['n_test_removed_by_similarity']}")
    print(f"MAE      : {m['mae']:.4f}   (baseline: train mean = "
          f"{result['baseline_mean_predictor_mae']:.4f})")
    print(f"Spearman : {m['spearman']:.4f}")

    out_path = result_path(args.endpoint, args.split, args.model, args.seed)
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(f"Saved: {out_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
