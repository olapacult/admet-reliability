"""
Applicability domain analysis (Pillar 3): does similarity to the training
set predict prediction error?

For each (model, seed), reuses the cached predictions from Pillar 1-2
(scripts/_common.py) -- no retraining. For every test molecule, computes
its max Tanimoto similarity to ITS split's training set (train differs by
split, so similarity is always relative to the model that actually
produced the prediction), then asks three questions:

1. Correlation: are lower-similarity molecules predicted worse? (pooled
   Spearman between similarity and |error| across seeds, with a bootstrap
   CI -- pooling seeds is a simplification, see the caveat printed below).
2. Binned reliability curve: mean |error| by similarity quartile.
3. Coverage-risk: if predictions below a similarity threshold are
   withheld ("don't trust this one"), how much of the test set is kept
   (coverage) and how much does MAE improve on what's kept (risk
   reduction)? Coverage=1.0 (threshold=0.0) must reproduce the whole-test
   MAE in results/ -- checked explicitly.

Usage (from the repo root):
    python scripts/applicability_analysis.py
    python scripts/applicability_analysis.py --endpoint Lipophilicity_AstraZeneca --split random
"""

from __future__ import annotations

import argparse

import numpy as np
from scipy.stats import spearmanr

from admet_reliability.applicability import max_train_similarity_batch, train_fingerprints
from _common import MODELS, SEEDS, add_endpoint_arg, check_against_results, load_data, make_splits, split_predictions

THRESHOLDS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
N_BOOT = 2000


def pooled_similarity_and_error(
    endpoint: str, model: str, split: str, smiles: list[str],
    X: np.ndarray, y: np.ndarray, refresh: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Pools (similarity_to_train, |error|) pairs for one (model, split)
    across all seeds. NOTE: pooling means the same molecule can appear
    more than once (it can land in the test set under several seeds) --
    points aren't independent. Flagged as a caveat in the printed output,
    not hidden.
    """
    sims_all, err_all = [], []
    for seed in SEEDS:
        splits = make_splits(smiles, seed)
        train_idx, _ = splits[split]
        preds = split_predictions(endpoint, model, X, y, splits, seed, refresh=refresh)
        test_idx, y_pred = preds[split]
        check_against_results(endpoint, model, split, seed, y[test_idx], y_pred)

        train_fps = train_fingerprints([smiles[i] for i in train_idx])
        test_smiles = [smiles[i] for i in test_idx]
        sims = max_train_similarity_batch(test_smiles, train_fps)

        sims_all.append(sims)
        err_all.append(np.abs(y[test_idx] - y_pred))
    return np.concatenate(sims_all), np.concatenate(err_all)


def bootstrap_spearman_ci(sims: np.ndarray, errs: np.ndarray, seed: int = 2026) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(sims)
    draws = np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        draws[b] = spearmanr(sims[idx], errs[idx]).statistic
    return tuple(np.percentile(draws, [2.5, 97.5]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    add_endpoint_arg(parser)
    parser.add_argument("--split", choices=["random", "scaffold", "similarity"],
                        default="scaffold")
    parser.add_argument("--refresh", action="store_true",
                        help="ignore the prediction cache and retrain models")
    args = parser.parse_args()

    X, smiles, y = load_data(args.endpoint)
    print(f"{args.endpoint} | split={args.split} | seeds={SEEDS}\n")

    for model in MODELS:
        sims, errs = pooled_similarity_and_error(
            args.endpoint, model, args.split, smiles, X, y, args.refresh)
        n = len(sims)

        print(f"=== {model} (n={n} pooled test points across {len(SEEDS)} seeds) ===")

        # 1. correlation
        rho = spearmanr(sims, errs).statistic
        lo, hi = bootstrap_spearman_ci(sims, errs)
        sig = "*" if (lo < 0 and hi < 0) else " "
        print(f"Spearman(similarity, |error|) = {rho:+.3f} [{lo:+.3f}, {hi:+.3f}] {sig}"
              "  (negative = more similar to train -> lower error, as expected)")

        # 2. binned reliability curve (quartiles of the pooled similarities)
        edges = np.quantile(sims, [0, 0.25, 0.5, 0.75, 1.0])
        edges[0] -= 1e-9  # include the minimum in the first bin
        print("\nSimilarity quartile     n   mean|error|    sd")
        for lo_e, hi_e in zip(edges[:-1], edges[1:]):
            mask = (sims > lo_e) & (sims <= hi_e)
            print(f"  ({lo_e + 1e-9:.3f}, {hi_e:.3f}]   {mask.sum():4d}   "
                  f"{errs[mask].mean():.3f}        {errs[mask].std():.3f}")

        # 3. coverage-risk
        print("\nthreshold  coverage  n_kept  MAE_kept")
        for t in THRESHOLDS:
            keep = sims > t
            cov = keep.mean()
            mae_kept = errs[keep].mean() if keep.any() else float("nan")
            print(f"  {t:.1f}      {cov:.3f}     {keep.sum():5d}   {mae_kept:.3f}")
        print(f"(threshold=0.0, coverage=1.0 -> pooled MAE = {errs.mean():.3f}."
              " Per-seed check against results/ already ran via"
              " check_against_results above; this pooled number is an"
              " unweighted average over molecules, not over seeds, so for"
              " similarity split -- where n_test varies by seed -- it can"
              " differ slightly from aggregate.py's mean-of-per-seed-MAE.)")
        print()

    print("Caveat: seeds are pooled by concatenation, so the same molecule can\n"
          "appear more than once across the 4 seeds' test sets (not independent\n"
          "draws) -- the bootstrap CI above is a lower-bound estimate, same\n"
          "caveat as in bootstrap.py.")


if __name__ == "__main__":
    main()
