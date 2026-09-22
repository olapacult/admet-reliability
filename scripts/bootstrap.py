"""
Bootstrap confidence intervals for MAE and Spearman (RF vs XGBoost, three splits).

We resample MOLECULES with replacement from the full dataset, and apply
the same resampling (multiplicity vector) to all seeds' test sets at once.
This accounts for the overlap between test sets across seeds (especially
scaffold, Jaccard ~0.35), instead of treating the 4 seeds as independent
samples. The estimate is the mean over seeds; intervals are the 2.5-97.5
percentiles. The same resampling is applied to all model x split
combinations, so differences (split vs split, model vs model) are paired.

NOTE: the bootstrap only accounts for test-set variability -- not
training-set variability or model randomness. This is a lower-bound
estimate of the uncertainty.

Predictions come from deterministic training (cached in
cache/predictions/, --refresh forces retraining) and are checked against
the MAE in results/.

Usage (from the repo root, ~1-2 min for B=5000 on Caco2_Wang):
    python scripts/bootstrap.py
    python scripts/bootstrap.py --endpoint Lipophilicity_AstraZeneca
    python scripts/bootstrap.py --n-boot 1000 --seed 7
"""

from __future__ import annotations

import argparse

import numpy as np
from scipy.stats import rankdata

from _common import (MODELS, SEEDS, SPLITS, add_endpoint_arg, check_against_results,
                     load_data, make_splits, split_predictions)

DELTAS = [("random", "scaffold"), ("scaffold", "similarity"), ("random", "similarity")]
METRICS = ["MAE", "Spearman"]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    add_endpoint_arg(parser)
    parser.add_argument("--refresh", action="store_true",
                        help="ignore the prediction cache and retrain models")
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=2026, help="seed for the bootstrap resampling")
    args = parser.parse_args()

    endpoint = args.endpoint
    X, smiles, y = load_data(endpoint)
    n = len(y)

    # predictions (test_idx, y_pred) for each (model, split, seed)
    preds: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]] = {}
    for s in SEEDS:
        splits = make_splits(smiles, s)
        for m in MODELS:
            for name, (te, p) in split_predictions(
                    endpoint, m, X, y, splits, s, refresh=args.refresh).items():
                check_against_results(endpoint, m, name, s, y[te], p)
                preds[(m, name, s)] = (te, p)
    print("Predictions reproduce every saved MAE from results/.\n")

    def metrics(mult: np.ndarray) -> dict[tuple[str, str], tuple[float, float]]:
        """(MAE, Spearman) averaged over seeds for molecule multiplicity `mult`."""
        out = {}
        for m in MODELS:
            for name in SPLITS:
                mae, rho = [], []
                for s in SEEDS:
                    te, p = preds[(m, name, s)]
                    idx = np.repeat(np.arange(len(te)), mult[te])
                    yt, pp = y[te][idx], p[idx]
                    mae.append(np.abs(yt - pp).mean())
                    rho.append(spearman(yt, pp))
                out[(m, name)] = (float(np.mean(mae)), float(np.mean(rho)))
        return out

    rng = np.random.default_rng(args.seed)
    point = metrics(np.ones(n, dtype=int))
    boot = [metrics(np.bincount(rng.integers(0, n, n), minlength=n))
            for _ in range(args.n_boot)]

    def draws(m: str, name: str, i: int) -> np.ndarray:
        return np.array([b[(m, name)][i] for b in boot])

    def ci(x: np.ndarray) -> np.ndarray:
        return np.percentile(x, [2.5, 97.5])

    def line(label: str, x: np.ndarray, est: float) -> None:
        lo, hi = ci(x)
        star = "*" if (lo > 0 or hi < 0) else " "
        print(f"  {label:34s} {est:+.3f} [{lo:+.3f}, {hi:+.3f}] {star}")

    print(f"{endpoint}: bootstrap B={args.n_boot}, seed={args.seed}; estimate = mean over "
          f"seeds {SEEDS}; 95% percentile interval\n")
    print("| model | split | MAE [95% CI] | Spearman [95% CI] |")
    print("|---|---|---|---|")
    for m in MODELS:
        for name in SPLITS:
            a, b = ci(draws(m, name, 0)), ci(draws(m, name, 1))
            print(f"| {m} | {name} | {point[(m, name)][0]:.3f} [{a[0]:.3f}, {a[1]:.3f}] "
                  f"| {point[(m, name)][1]:.3f} [{b[0]:.3f}, {b[1]:.3f}] |")

    print("\nPaired differences (same resampling draws); '*' = 95% interval excludes 0")
    for i, metric in enumerate(METRICS):
        print(f"\n{metric}: differences between splits within a model")
        for m in MODELS:
            for a, b in DELTAS:
                line(f"{m} {a}->{b}", draws(m, b, i) - draws(m, a, i),
                     point[(m, b)][i] - point[(m, a)][i])
        print(f"{metric}: XGBoost - RF within a split")
        for name in SPLITS:
            line(name, draws("xgboost", name, i) - draws("random_forest", name, i),
                 point[("xgboost", name)][i] - point[("random_forest", name)][i])
        print(f"{metric}: does the split effect depend on the model? (XGBoost delta - RF delta)")
        for a, b in DELTAS:
            x = ((draws("xgboost", b, i) - draws("xgboost", a, i))
                 - (draws("random_forest", b, i) - draws("random_forest", a, i)))
            est = ((point[("xgboost", b)][i] - point[("xgboost", a)][i])
                   - (point[("random_forest", b)][i] - point[("random_forest", a)][i]))
            line(f"{a}->{b}", x, est)

    print("\nShare of resampling draws with the full ordering "
          "(MAE random<scaffold<similarity; Spearman random>scaffold>similarity)")
    for m in MODELS:
        r, s_, si = (draws(m, k, 0) for k in SPLITS)
        mae_ok = np.mean((r < s_) & (s_ < si))
        r, s_, si = (draws(m, k, 1) for k in SPLITS)
        rho_ok = np.mean((r > s_) & (s_ > si))
        print(f"  {m:14s} MAE {mae_ok:.3f} | Spearman {rho_ok:.3f}")


if __name__ == "__main__":
    main()
