"""
Split diagnostics: are the differences between splits artifacts? (--endpoint)

1. Overlap between test/train sets across seeds (Jaccard).
2. Distribution of Y in the test sets (sd, range, IQR, error of the 'mean'
   predictor).
3. Splitting the scaffold test set into molecules KEPT and REMOVED by the
   similarity filter. The scaffold and similarity training sets are
   identical, so this is the same model evaluated on two parts of the
   same test set.
3b. The effect of size alone: Spearman on random subsets of the scaffold
   test set with the size of that seed's similarity test set (how much
   drop a smaller test set alone would cause).

Predictions come from deterministic training (cached in
cache/predictions/, --refresh forces retraining) and are checked against
the MAE saved in results/ -- a mismatch aborts the script.

Usage (from the repo root):
    python scripts/diagnostics.py
    python scripts/diagnostics.py --endpoint Lipophilicity_AstraZeneca
"""

from __future__ import annotations

import argparse
import itertools

import numpy as np
from scipy.stats import spearmanr

from _common import (MODELS, SEEDS, add_endpoint_arg, check_against_results,
                     load_data, make_splits, split_predictions)

N_SUBSETS = 500


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    A, B = set(a.tolist()), set(b.tolist())
    return len(A & B) / len(A | B)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    add_endpoint_arg(parser)
    parser.add_argument("--refresh", action="store_true",
                        help="ignore the prediction cache and retrain models")
    args = parser.parse_args()
    endpoint = args.endpoint

    X, smiles, y = load_data(endpoint)
    splits = {s: make_splits(smiles, s) for s in SEEDS}
    print(f"{endpoint}. Full dataset: n={len(y)}, range=[{y.min():.2f}, {y.max():.2f}], sd={y.std():.3f}\n")

    # 1. overlap across seeds
    print("== 1. Overlap across seeds (Jaccard, mean over 6 pairs; min-max) ==")
    for name in ("random", "scaffold", "similarity"):
        te = [jaccard(splits[a][name][1], splits[b][name][1])
              for a, b in itertools.combinations(SEEDS, 2)]
        tr = [jaccard(splits[a][name][0], splits[b][name][0])
              for a, b in itertools.combinations(SEEDS, 2)]
        print(f"{name:10s} test {np.mean(te):.3f} [{min(te):.3f}-{max(te):.3f}] "
              f"| train {np.mean(tr):.3f}")
    in_all = set.intersection(*[set(splits[s]["scaffold"][1].tolist()) for s in SEEDS])
    print(f"molecules in the scaffold test set for ALL seeds: {len(in_all)}")
    print("similarity test set is a subset of the scaffold test set:",
          all(set(splits[s]["similarity"][1].tolist())
              <= set(splits[s]["scaffold"][1].tolist()) for s in SEEDS))
    print("scaffold train == similarity train:",
          all(np.array_equal(splits[s]["scaffold"][0], splits[s]["similarity"][0])
              for s in SEEDS))

    # 2. Y distribution in the test sets
    print("\n== 2. Y in the test sets (mean over seeds) ==")
    print("split        n_test  mean(y)  sd(y)  range   IQR  | MAE of 'mean' predictor")
    for name in ("random", "scaffold", "similarity"):
        rows = []
        for s in SEEDS:
            train_idx, test_idx = splits[s][name]
            yt = y[test_idx]
            rows.append((len(yt), yt.mean(), yt.std(), np.ptp(yt),
                         np.subtract(*np.percentile(yt, [75, 25])),
                         np.abs(yt - y[train_idx].mean()).mean()))
        r = np.mean(rows, axis=0)
        print(f"{name:10s}  {r[0]:7.1f}  {r[1]:7.3f}  {r[2]:5.3f}  {r[3]:6.2f}  "
              f"{r[4]:4.2f}  | {r[5]:.3f}")

    # 3. kept vs removed + 3b. effect of size
    print("\n== 3. Scaffold test set: KEPT (= similarity test set) vs REMOVED by the filter ==")
    print("model    seed | n_kept n_rem | sd(y) kept/rem | MAE whole/kept/rem | Spearman whole/kept/rem")
    rng = np.random.default_rng(0)
    summary: dict[str, list] = {}
    subset_rho: dict[str, list] = {}
    for m in MODELS:
        for s in SEEDS:
            preds = split_predictions(endpoint, m, X, y, splits[s], s, refresh=args.refresh)
            for name, (te, p) in preds.items():
                check_against_results(endpoint, m, name, s, y[te], p)

            te, p = preds["scaffold"]
            kept_mask = np.isin(te, splits[s]["similarity"][1])
            yt = y[te]

            def mae_rho(mask: np.ndarray) -> tuple[float, float]:
                return (float(np.abs(yt[mask] - p[mask]).mean()),
                        float(spearmanr(yt[mask], p[mask]).statistic))

            whole, kept, rem = mae_rho(np.ones_like(kept_mask)), mae_rho(kept_mask), mae_rho(~kept_mask)
            print(f"{m[:8]:8s} {s:4d} | {kept_mask.sum():5d} {(~kept_mask).sum():5d} "
                  f"| {yt[kept_mask].std():.2f}/{yt[~kept_mask].std():.2f} "
                  f"| {whole[0]:.3f}/{kept[0]:.3f}/{rem[0]:.3f} "
                  f"| {whole[1]:.3f}/{kept[1]:.3f}/{rem[1]:.3f}")
            summary.setdefault(m, []).append(
                (*whole, *kept, *rem, yt[kept_mask].std(), yt[~kept_mask].std()))

            subset_rho.setdefault(m, []).append([
                spearmanr(yt[idx], p[idx]).statistic
                for idx in (rng.choice(len(te), int(kept_mask.sum()), replace=False)
                            for _ in range(N_SUBSETS))])
    print("\nMean over seeds")
    print("model           MAE whole/kept/rem   | Spearman whole/kept/rem | sd(y) kept/rem")
    for m, rows in summary.items():
        v = np.mean(rows, axis=0)
        print(f"{m:14s}  {v[0]:.3f}/{v[2]:.3f}/{v[4]:.3f}     | "
              f"{v[1]:.3f}/{v[3]:.3f}/{v[5]:.3f}        | {v[6]:.2f}/{v[7]:.2f}")

    print("\n== 3b. Spearman on random subsets of the scaffold test set at similarity-test-set size ==")
    for m, per_seed in subset_rho.items():
        means = [np.mean(r) for r in per_seed]
        sds = [np.std(r) for r in per_seed]
        print(f"{m:14s} mean Spearman per seed {np.round(means, 3)} "
              f"| sd across subsets {np.round(sds, 3)}")


if __name__ == "__main__":
    main()
