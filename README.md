# ADMET Reliability Study — when can you trust the model?

> Status: 🚧 in progress — Pillars 1–3 done (baseline, split matters, applicability domain)

A critical assessment of ADMET prediction reliability on the Therapeutics
Data Commons benchmark. This project isn't chasing the best metric — it
shows where standard ADMET evaluation overstates real-world performance,
and how to fix that.

Inspired by observations from Koleiev et al. (bioRxiv, 2026), who audited
the reproducibility of models from the TDC leaderboard. This project is
complementary: instead of auditing other people's models, it builds its
own and provides a tool for assessing the reliability of a single
prediction.

## Key findings (TL;DR)

Pillars 1–3 (baseline, "split matters", applicability domain), two TDC
endpoints (Caco2_Wang, Lipophilicity_AstraZeneca), Random Forest and
XGBoost, 4 seeds:

- **The stricter the split, the worse the result: random > scaffold >
  similarity.** The ordering holds in every seed and is supported by the
  bootstrap on both endpoints and both models.
- **The Spearman drop from random → similarity is ~−0.25 on both
  endpoints** (Caco2: −0.27, Lipophilicity: −0.25). The model's gain over
  the "train mean" predictor drops from ~46% to ~28–30% (Caco2) and from
  ~37–38% to ~12–13% (Lipophilicity).
- **No dependence of the split effect on the model was detected** (RF vs
  XGBoost): the differences fall within the noise. This isn't proof of no
  difference, and the finding only applies to these two tree-based models
  on Morgan fingerprints.
- **Scaffold split also overstates performance**: 52–66% of its test set
  has a close analog in training (Tanimoto > 0.4) and is predicted
  noticeably better than the rest.
- **Similarity to the training set predicts prediction error**, in 10 of
  12 (endpoint × split × model) checks, independent of the model. The 2
  exceptions (Caco2, similarity split) are explained by that split
  mechanically truncating the similarity range, not by the effect
  vanishing — see Pillar 3 below.

_(Pillar 4+ — interpretability, uncertainty calibration, GNN vs baseline —
still to come.)_

## Results: effect of split and model (Caco2_Wang)

Random Forest and XGBoost (default hyperparameters, `n_estimators=200`) on
Morgan fingerprints, three splits, seeds 0, 1, 42, 123
(`results/caco2_wang_*.json`, 910 molecules, 20% test). Values are the
mean over 4 seeds with a 95% confidence interval from bootstrapping over
the test molecules.

| Model | Split | n_test | MAE ↓ | Spearman ↑ |
|---|---|---|---|---|
| RF | random | 182 | 0.351 [0.324, 0.380] | 0.817 [0.778, 0.845] |
| RF | scaffold | 182 | 0.395 [0.359, 0.433] | 0.711 [0.640, 0.769] |
| RF | similarity | 86–89 | 0.447 [0.395, 0.500] | 0.547 [0.417, 0.658] |
| XGBoost | random | 182 | 0.353 [0.326, 0.380] | 0.795 [0.752, 0.827] |
| XGBoost | scaffold | 182 | 0.392 [0.358, 0.425] | 0.723 [0.659, 0.774] |
| XGBoost | similarity | 86–89 | 0.434 [0.382, 0.487] | 0.555 [0.430, 0.656] |

The "always predict the train mean" predictor has MAE ≈ 0.62–0.66, so the
model's gain over it drops from ~46% (random) to ~28–30% (similarity).

**Findings**

- **The ordering random > scaffold > similarity is supported and identical
  for both models.** It holds in each of the 4 seeds individually (16 of
  16 checks), and in the paired bootstrap no interval for the difference
  between splits contains zero (12 of 12).
- **No dependence of the effect on the model was detected.** Differences
  between RF and XGBoost on the same split, and the difference "split
  effect for XGBoost minus for RF", fall within intervals that contain
  zero. This means "no difference detected", not "proven absence of a
  difference".
- **Scaffold split also overstates performance.** About half of its test
  set (94 of 182) has a close analog in training (Tanimoto > 0.4) and is
  predicted as well as under random split (RF: MAE 0.346, Spearman
  0.813); the rest (no such analog) has Spearman ~0.55. The drop on
  similarity isn't explained by test-set size alone (random subsets of
  the scaffold test set at the similarity-test-set size, 86–89, give
  Spearman ~0.69–0.76) or by a narrower Y range (sd ~7% smaller).

**Caveats**

- **The random → scaffold step in MAE is the weakest-supported one.** The
  lower bound of the difference interval barely clears zero (RF +0.044
  [+0.007, +0.082], XGBoost +0.039 [+0.003, +0.075]). The other steps are
  more solid.
- **The Spearman interval on similarity is wide: ±0.12.** The test set
  has only 86–89 molecules (about half the scaffold test set is
  discarded), so the exact value of ~0.55 is approximate. The direction
  of the effect is certain, the magnitude isn't.
- **The bootstrap is a lower-bound uncertainty estimate.** It only
  accounts for test-set variability (and overlap between seeds' test
  sets), not training-set variability or model randomness.
- **Seeds aren't fully independent.** In the scaffold split, the seed only
  breaks ties among equal-sized groups; different seeds' test sets
  overlap by ~35% (Jaccard 0.35, random: 0.11).
- **The seed barely affects XGBoost itself** (no subsampling), so its
  spread across seeds mostly comes from the split.
- **Scope:** one dataset (910 molecules), two tree-based models, one
  representation, default hyperparameters. The finding doesn't extend to
  models with a different inductive bias (e.g. GNNs). Second endpoint —
  see the next section.
- The Tanimoto threshold of 0.4 is arbitrary; sensitivity to the threshold
  wasn't checked.

**How to reproduce** (from the repo root, after running
`scripts/run_caco2_baseline.py` to populate `results/`):

```bash
python scripts/aggregate.py      # mean ± sd table, differences, per-seed ordering
python scripts/diagnostics.py    # test-set overlap, Y range, kept/removed
python scripts/bootstrap.py      # confidence intervals (~1–2 min, B=5000, seed=2026)
```

## Second endpoint: Lipophilicity_AstraZeneca

The same grid as above (RF and XGBoost × 3 splits × seeds 0, 1, 42, 123,
same model configuration and Tanimoto threshold of 0.4), 4200 molecules,
20% test (`results/lipophilicity_astrazeneca_*.json`). Values: mean over 4
seeds with a 95% confidence interval from bootstrapping over the test
molecules.

| Model | Split | n_test | MAE ↓ | Spearman ↑ |
|---|---|---|---|---|
| RF | random | 840 | 0.608 [0.586, 0.630] | 0.723 [0.698, 0.744] |
| RF | scaffold | 840 | 0.736 [0.706, 0.767] | 0.607 [0.571, 0.639] |
| RF | similarity | 278–297 | 0.906 [0.849, 0.963] | 0.477 [0.411, 0.538] |
| XGBoost | random | 840 | 0.594 [0.574, 0.616] | 0.728 [0.705, 0.749] |
| XGBoost | scaffold | 840 | 0.733 [0.707, 0.760] | 0.610 [0.577, 0.639] |
| XGBoost | similarity | 278–297 | 0.900 [0.847, 0.953] | 0.484 [0.422, 0.539] |

**Comparison with Caco2_Wang** (random → similarity change; MAE is in
different units for the two endpoints, so I compare relative magnitudes
and Spearman):

| | Caco2 RF | Caco2 XGBoost | Lipo RF | Lipo XGBoost |
|---|---|---|---|---|
| Δ Spearman | −0.270 [−0.392, −0.159] | −0.240 [−0.361, −0.136] | −0.246 [−0.309, −0.185] | −0.244 [−0.303, −0.189] |
| MAE increase | +27% | +23% | +49% | +52% |
| Gain vs "train mean" | 0.465 → 0.277 | 0.461 → 0.297 | 0.366 → 0.123 | 0.379 → 0.130 |

**Findings**

- **The split pattern holds beyond Caco2.** The ordering random > scaffold
  > similarity holds in each of the 4 seeds, for both models and both
  metrics (16 of 16), and in the paired bootstrap all 12 differences
  between splits exclude zero (the full ordering holds in 100% of the
  resampling draws). The intervals are ~2× narrower than on Caco2
  (Spearman on similarity ±0.06 vs ±0.12), because the test set is
  larger.
- **No dependence on the model was detected here either.** All the
  "XGBoost − RF" difference intervals, and "split effect for XGBoost
  minus for RF", contain zero. The closest to the boundary is MAE on
  random (−0.013 [−0.027, +0.000]); with this many comparisons, I don't
  draw a conclusion from that.
- **The Spearman drop is similar across both endpoints** (~−0.25;
  intervals overlap heavily). The MAE increase and the loss of gain over
  baseline are larger on Lipophilicity, but this partly reflects a
  different test population: the similarity test set has a wider Y range
  (sd 1.275 vs 1.198 in scaffold), so the "mean" predictor has a higher
  error there (1.03 vs 0.97). On Caco2 it was the opposite (narrower
  range). I don't compare absolute MAE magnitudes.
- **Scaffold split also leaves close analogs.** About 66% of its test set
  (543–562 of 840) has a neighbor in training with Tanimoto > 0.4 (Caco2:
  ~52%). This part is predicted more easily (MAE 0.647, Spearman
  0.674–0.676) than the part without such a neighbor (0.906,
  0.477–0.484), but — unlike on Caco2 — not as easily as under random
  split (0.608, 0.723). So the direction of the finding replicates, not
  its magnitude.
- **The drop on similarity isn't an artifact of size or Y range.** Random
  subsets of the scaffold test set at the similarity-test-set size give
  Spearman ~0.56–0.66 (RF) and ~0.59–0.62 (XGBoost), and the kept part has
  a wider, not narrower, Y range.

**Caveats**

- Two endpoints is more than one, but still not many; both are
  regression. Classification (hERG, CYP) wasn't checked, because the
  reference point in the results (`baseline_mean_predictor_mae`) is only
  computed for MAE.
- The caveats from the Caco2 section apply here too: the bootstrap is a
  lower-bound uncertainty estimate (test-set variability only),
  scaffold/similarity seeds overlap partially (scaffold test-set Jaccard
  0.29, random 0.11; 76 of 840 molecules are in the test set for every
  seed), and XGBoost barely depends on the seed. The Tanimoto threshold
  of 0.4 is arbitrary.
- Models use default hyperparameters; the finding about the (absence of)
  model dependence applies to these configurations.

**How to reproduce:**

```bash
python scripts/run_caco2_baseline.py --endpoint Lipophilicity_AstraZeneca \
    --model xgboost --split similarity --seed 0          # one grid cell
python scripts/aggregate.py   --endpoint Lipophilicity_AstraZeneca
python scripts/diagnostics.py --endpoint Lipophilicity_AstraZeneca
python scripts/bootstrap.py   --endpoint Lipophilicity_AstraZeneca
```

Note: an RF run on this endpoint takes ~2 min (XGBoost ~10–30 s). The
first run of `diagnostics.py`/`bootstrap.py` trains the models from
scratch (tens of minutes); predictions are then cached in
`cache/predictions/`.

## Pillar 3: Applicability domain

**Question:** does a molecule's similarity to the training set predict
whether the model gets it right — as a single, split-agnostic per-molecule
number, usable to flag "don't trust this prediction"?

**Method** (`scripts/applicability_analysis.py`, `src/admet_reliability/applicability.py`):
for every test molecule, the max Tanimoto similarity to *its own split's*
training set (train differs by split and seed), correlated (Spearman, with
a bootstrap CI) against the model's absolute error on that molecule. No
retraining — reuses the predictions cached in Pillar 1–2. Pooled across the
4 seeds per (endpoint, split, model); pooling means a molecule that lands
in the test set under more than one seed is counted more than once (see
caveats).

| Endpoint | Split | RF ρ(similarity, \|error\|) [95% CI] | XGBoost ρ [95% CI] | Significant? |
|---|---|---|---|---|
| Caco2 | random | −0.236 [−0.297, −0.169] | −0.237 [−0.301, −0.166] | ✅ both |
| Caco2 | scaffold | −0.231 [−0.302, −0.159] | −0.197 [−0.271, −0.122] | ✅ both |
| Caco2 | similarity | −0.035 [−0.143, +0.064] | −0.067 [−0.171, +0.032] | ❌ both |
| Lipophilicity | random | −0.326 [−0.357, −0.296] | −0.324 [−0.357, −0.291] | ✅ both |
| Lipophilicity | scaffold | −0.249 [−0.280, −0.217] | −0.248 [−0.279, −0.216] | ✅ both |
| Lipophilicity | similarity | −0.155 [−0.210, −0.100] | −0.155 [−0.210, −0.098] | ✅ both |

Negative ρ is the expected direction: more similar to train → lower error.

**Coverage–risk** (two illustrative cases, RF; full 9-threshold tables for
all 12 combinations are printed by the script, not reproduced here):

| Threshold | Caco2 scaffold: coverage | MAE | Lipophilicity random: coverage | MAE |
|---|---|---|---|---|
| 0.0 (whole test) | 100% | 0.395 | 100% | 0.608 |
| 0.4 | 52% | 0.347 | 82% | 0.540 |
| 0.6 | 32% | 0.277 | 62% | 0.479 |
| 0.8 | 13% | 0.237 | 24% | 0.409 |

**Findings**

- **The core hypothesis holds in 10 of 12 checks**, consistently for both
  models — RF and XGBoost give near-identical ρ in every cell, same as in
  Pillar 2.
- **The 2 exceptions are a range-restriction artifact, not a vanishing
  effect.** `similarity_threshold_split` keeps only test molecules with
  similarity ≤0.4 to train, by construction — so within that split, the
  similarity axis is truncated to ~[0.15, 0.40] instead of the full
  [0.15, 1.0] range in random/scaffold. Truncating the range of a variable
  mechanically shrinks its correlation with anything, even if the
  underlying relationship is unchanged. Lipophilicity's similarity split
  has enough pooled points (1147) to still detect the weaker
  within-band effect (ρ=−0.155, significant); Caco2's (352) doesn't — a
  power difference, not a qualitative one.
- **Coverage–risk trades off cleanly outside the similarity split.**
  Keeping only the most-similar 13–24% of predictions cuts MAE by
  ~33–40% in the two cases shown above; the same monotonic pattern holds
  in all 4 random/scaffold combinations. For similarity split, thresholds
  ≥0.4 give 0% coverage by construction (the split already removed
  everything above 0.4), so the curve is truncated and less informative
  there.
- **Independent cross-check against Pillar 2's diagnostics.** For
  Caco2/scaffold at threshold 0.4: coverage 51.6%, MAE 0.347 (RF) — matches
  `diagnostics.py`'s "removed by similarity filter" group (94/182 = 51.6%,
  MAE 0.346) to the third decimal. Same match for Lipophilicity/scaffold
  (coverage 65.9% vs "≈66% has a close analog" from the Lipophilicity
  section above, MAE 0.648 vs 0.647). Two independently-coded analyses
  (a binary kept/removed split vs. a continuous threshold sweep) agree
  almost exactly, which is a meaningful correctness check on both.

**Caveats**

- **Pooling seeds isn't a clean independent sample.** A molecule that ends
  up in the test set under more than one seed is counted once per seed it
  appears in (same issue as the seed-overlap caveat in Pillar 2); the
  bootstrap CIs above are a lower-bound uncertainty estimate for that
  reason, same spirit as `bootstrap.py`.
- **The similarity threshold of 0.4** ties this analysis back to Pillar
  2's `similarity_threshold_split` for comparability, but is itself
  arbitrary; the coverage–risk curve is reported across a grid of
  thresholds (0.0–0.8) rather than a single cutoff for exactly this
  reason.
- **Correlation, not calibration.** This shows similarity is *associated*
  with error, not that it gives a calibrated confidence number (e.g. "0.9
  similarity → ±X error at 95% confidence"). That's closer to Pillar 5
  (uncertainty calibration, still planned).
- **Same scope as Pillars 1–2:** two regression endpoints, two tree-based
  models, Morgan fingerprints, default hyperparameters.

**How to reproduce:**

```bash
python scripts/applicability_analysis.py                                            # Caco2_Wang, scaffold
python scripts/applicability_analysis.py --split random
python scripts/applicability_analysis.py --split similarity
python scripts/applicability_analysis.py --endpoint Lipophilicity_AstraZeneca --split scaffold
python scripts/applicability_analysis.py --endpoint Lipophilicity_AstraZeneca --split random
python scripts/applicability_analysis.py --endpoint Lipophilicity_AstraZeneca --split similarity
```

Fast if `cache/predictions/` is already populated from Pillar 1–2 (seconds);
otherwise trains from scratch first, same cost as `bootstrap.py`.

## What this project shows

1. **Split matters** — how the way you split data changes the result (data leakage)
2. **Applicability domain** — when a prediction can NOT be trusted
3. **Error analysis** — where and why the model is wrong
4. **Interpretability** *(planned)* — why the model made a given decision
5. **Uncertainty calibration** *(planned)* — whether the model's stated confidence is real
6. **GNN vs baseline** *(planned)* — whether deep learning pays off on small datasets

## How to run

```bash
pip install -e .
pytest tests/
```

## Repo structure

```
src/admet_reliability/   -- package source code
notebooks/                -- step-by-step exploration
scripts/                   -- runs (run_caco2_baseline.py) and result analyses
                              (aggregate.py, diagnostics.py, bootstrap.py,
                              applicability_analysis.py)
tests/                     -- unit tests
results/                   -- run results (JSON)
results/figures/           -- charts for the README
```

## Stack

Python · RDKit · scikit-learn · XGBoost · Therapeutics Data Commons
