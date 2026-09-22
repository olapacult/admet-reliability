"""
Aggregation of results from results/: RF vs XGBoost, three splits, mean ± sd
across seeds. Endpoint is chosen with --endpoint (default Caco2_Wang).

Reads only fields from the JSON files (doesn't parse filenames) and trains
nothing. Prints: an RF-vs-XGBoost table, paired differences between splits
and models, and a check of the random > scaffold > similarity ordering in
each seed.

Usage (from the repo root):
    python scripts/aggregate.py
    python scripts/aggregate.py --endpoint Lipophilicity_AstraZeneca
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from _common import MODELS, SEEDS, SPLITS, add_endpoint_arg, result_path


def load_results(endpoint: str) -> dict[tuple[str, str, int], dict]:
    """Loads the full model x split x seed grid; any missing cell is an error."""
    results, missing = {}, []
    for m in MODELS:
        for s in SPLITS:
            for k in SEEDS:
                path = result_path(endpoint, s, m, k)
                if path.exists():
                    results[(m, s, k)] = json.loads(path.read_text())
                else:
                    missing.append(path.name)
    if missing:
        raise SystemExit(f"Missing {len(missing)} results, e.g.: {missing[:3]}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    add_endpoint_arg(parser)
    endpoint = parser.parse_args().endpoint
    R = load_results(endpoint)

    def arr(model: str, split: str, key: str) -> np.ndarray:
        return np.array([R[(model, split, k)]["metrics"][key] for k in SEEDS])

    print(f"{endpoint}, seeds {SEEDS}; sd = sample standard deviation (n-1)\n")
    print("| model | split | n_test (per seed) | MAE | Spearman |")
    print("|---|---|---|---|---|")
    for m in MODELS:
        for s in SPLITS:
            mae, rho = arr(m, s, "mae"), arr(m, s, "spearman")
            n_test = [R[(m, s, k)]["n_test"] for k in SEEDS]
            print(f"| {m} | {s} | {n_test} | {mae.mean():.3f} ± {mae.std(ddof=1):.3f} "
                  f"| {rho.mean():.3f} ± {rho.std(ddof=1):.3f} |")

    print("\nDifferences between splits (mean of paired per-seed differences ± sd)")
    for m in MODELS:
        for key in ("mae", "spearman"):
            for a, b in [("random", "scaffold"), ("scaffold", "similarity"),
                         ("random", "similarity")]:
                d = arr(m, b, key) - arr(m, a, key)
                print(f"{m:14s} {key:9s} {a}->{b}: {d.mean():+.3f} ± {d.std(ddof=1):.3f}"
                      f"  per-seed {np.round(d, 3)}")

    print("\nXGBoost - RF on the same split and seed")
    for key in ("mae", "spearman"):
        for s in SPLITS:
            d = arr("xgboost", s, key) - arr("random_forest", s, key)
            print(f"{key:9s} {s:10s}: {d.mean():+.3f} ± {d.std(ddof=1):.3f} {np.round(d, 3)}")

    print("\nOrdering in each seed (MAE increases, Spearman decreases: random -> scaffold -> similarity)")
    for m in MODELS:
        for k in SEEDS:
            mae = [R[(m, s, k)]["metrics"]["mae"] for s in SPLITS]
            rho = [R[(m, s, k)]["metrics"]["spearman"] for s in SPLITS]
            mae_ok = "OK" if mae[0] < mae[1] < mae[2] else f"FAIL {np.round(mae, 3)}"
            rho_ok = "OK" if rho[0] > rho[1] > rho[2] else f"FAIL {np.round(rho, 3)}"
            print(f"{m:14s} seed={k:<4d} MAE: {mae_ok} | Spearman: {rho_ok}")

    print("\nGain over the 'train mean' predictor: 1 - MAE/baseline")
    for m in MODELS:
        for s in SPLITS:
            v = [1 - R[(m, s, k)]["metrics"]["mae"]
                 / R[(m, s, k)]["baseline_mean_predictor_mae"] for k in SEEDS]
            print(f"{m:14s} {s:10s} {np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}")


if __name__ == "__main__":
    main()
