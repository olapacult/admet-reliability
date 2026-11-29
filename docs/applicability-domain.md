# Can you tell in advance which predictions to distrust?

Pillar 3. The question: does a molecule's similarity to the training set
predict whether the model gets it right, as a single per-molecule number
that does not depend on knowing which split produced the model?

## Method

Code: `scripts/applicability_analysis.py`, with the similarity machinery
in `src/admet_reliability/applicability.py`.

For every test molecule I take the maximum Tanimoto similarity to its own
split's training set, since train differs by split and by seed, and
correlate that against the model's absolute error on that molecule
(Spearman, with a bootstrap confidence interval). Nothing is retrained:
this reuses the predictions cached during Pillars 1 and 2. Results are
pooled across the 4 seeds for each endpoint, split and model, which means
a molecule landing in the test set under more than one seed is counted
more than once. See the caveats.

## Correlation between similarity and error

| Endpoint | Split | RF ρ(similarity, \|error\|) | XGBoost ρ | Excludes zero |
|---|---|---|---|---|
| Caco2 | random | −0.236 [−0.297, −0.169] | −0.237 [−0.301, −0.166] | both |
| Caco2 | scaffold | −0.231 [−0.302, −0.159] | −0.197 [−0.271, −0.122] | both |
| Caco2 | similarity | −0.035 [−0.143, +0.064] | −0.067 [−0.171, +0.032] | neither |
| Lipophilicity | random | −0.326 [−0.357, −0.296] | −0.324 [−0.357, −0.291] | both |
| Lipophilicity | scaffold | −0.249 [−0.280, −0.217] | −0.248 [−0.279, −0.216] | both |
| Lipophilicity | similarity | −0.155 [−0.210, −0.100] | −0.155 [−0.210, −0.098] | both |

Negative ρ is the expected direction: closer to training data means lower
error.

## Coverage against risk

Two illustrative cases, both RF. The script prints full 9-threshold tables
for all 12 combinations.

| Threshold | Caco2 scaffold: coverage | MAE | Lipo random: coverage | MAE |
|---|---|---|---|---|
| 0.0 (whole test set) | 100% | 0.395 | 100% | 0.608 |
| 0.4 | 52% | 0.347 | 82% | 0.540 |
| 0.6 | 32% | 0.277 | 62% | 0.479 |
| 0.8 | 13% | 0.237 | 24% | 0.409 |

## What the runs show

The hypothesis holds in 10 of the 12 checks, and holds consistently across
models: RF and XGBoost give near-identical ρ in every cell, as they did in
Pillar 2.

The two exceptions look like range restriction rather than a vanishing
effect. By construction `similarity_threshold_split` keeps only test
molecules with similarity at or below 0.4 to train, so inside that split
the similarity axis spans roughly 0.15 to 0.40 instead of the full 0.15 to
1.0 available under random and scaffold. Truncating a variable's range
shrinks its correlation with anything else even when the underlying
relationship is unchanged. Lipophilicity's similarity split has enough
pooled points, 1147, to still detect the weaker within-band effect
(ρ = −0.155, interval excluding zero); Caco2's 352 points do not. That
reads as a power difference, not a qualitative one.

Outside the similarity split the coverage-risk tradeoff is clean. Keeping
only the most similar 13-24% of predictions cuts MAE by 33-40% in the two
cases above, and the same monotonic pattern appears in all 4
random/scaffold combinations. Under similarity split, thresholds at or
above 0.4 give zero coverage by construction, since the split already
removed everything above 0.4, so the curve is truncated and tells you
little there.

One result I find more convincing than the correlations: the numbers
cross-check against Pillar 2's diagnostics, which were written
independently. For Caco2 scaffold at threshold 0.4 this analysis reports
coverage 51.6% and MAE 0.347 (RF), against `diagnostics.py`'s
"removed by similarity filter" group at 94/182 = 51.6% and MAE 0.346. For
Lipophilicity scaffold, coverage 65.9% against the roughly 66% with a
close analog, and MAE 0.648 against 0.647. A binary kept/removed split and
a continuous threshold sweep, coded separately, agree to the third
decimal.

## Caveats

Pooling seeds is not a clean independent sample. A molecule in the test
set under several seeds is counted once per seed, the same problem as the
seed-overlap caveat in Pillar 2, which is why the bootstrap intervals here
should be read as a lower bound on uncertainty.

The threshold of 0.4 ties this analysis back to Pillar 2's
`similarity_threshold_split` so the two are comparable, but it is still
arbitrary. That is exactly why the coverage-risk curve is reported across
a grid from 0.0 to 0.8 rather than at a single cutoff.

This is correlation, not calibration. It shows that similarity is
associated with error. It does not give a calibrated confidence number of
the form "similarity 0.9 means ±X error at 95% confidence". That belongs
to the uncertainty calibration pillar, which is not done yet.

Scope is the same as Pillars 1 and 2: two regression endpoints, two
tree-based models, Morgan fingerprints, default hyperparameters.

## Reproducing

```bash
python scripts/applicability_analysis.py                      # Caco2_Wang, scaffold
python scripts/applicability_analysis.py --split random
python scripts/applicability_analysis.py --split similarity
python scripts/applicability_analysis.py --endpoint Lipophilicity_AstraZeneca --split scaffold
python scripts/applicability_analysis.py --endpoint Lipophilicity_AstraZeneca --split random
python scripts/applicability_analysis.py --endpoint Lipophilicity_AstraZeneca --split similarity
```

Seconds per command if `cache/predictions/` is already populated from
Pillars 1 and 2. Otherwise it trains from scratch first, at the same cost
as `bootstrap.py`.
