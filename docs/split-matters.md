# Does the split change the result?

Pillars 1 and 2. Two TDC regression endpoints, Random Forest and XGBoost
on Morgan fingerprints (default hyperparameters, `n_estimators=200`),
three splits, seeds 0, 1, 42 and 123. That is 48 runs, one JSON per run
in `results/`.

The three splits, from permissive to strict:

| Split | How the test set is chosen |
|---|---|
| `random` | uniformly at random, 20% of molecules |
| `scaffold` | by Bemis-Murcko scaffold, so a scaffold sits in train or test but not both |
| `similarity` | scaffold split, then drop every test molecule with Tanimoto > 0.4 to anything in train |

All numbers below are the mean over the 4 seeds, with a 95% confidence
interval from bootstrapping over test molecules.

## Caco2_Wang

910 molecules, 20% test.

| Model | Split | n_test | MAE ↓ | Spearman ↑ |
|---|---|---|---|---|
| RF | random | 182 | 0.351 [0.324, 0.380] | 0.817 [0.778, 0.845] |
| RF | scaffold | 182 | 0.395 [0.359, 0.433] | 0.711 [0.640, 0.769] |
| RF | similarity | 86-89 | 0.447 [0.395, 0.500] | 0.547 [0.417, 0.658] |
| XGBoost | random | 182 | 0.353 [0.326, 0.380] | 0.795 [0.752, 0.827] |
| XGBoost | scaffold | 182 | 0.392 [0.358, 0.425] | 0.723 [0.659, 0.774] |
| XGBoost | similarity | 86-89 | 0.434 [0.382, 0.487] | 0.555 [0.430, 0.656] |

A predictor that always returns the training mean has MAE around
0.62-0.66 here, so the model's advantage over it falls from roughly 46%
under random split to 28-30% under similarity.

What the runs show:

The ordering random > scaffold > similarity is identical for both models.
It holds in each of the 4 seeds individually (16 of 16 checks), and in the
paired bootstrap none of the 12 between-split differences has an interval
containing zero.

RF and XGBoost behave the same way. Differences between the two models on
the same split, and the difference of differences (split effect for
XGBoost minus for RF), all have intervals containing zero. That means no
difference was detected, which is weaker than showing there is none.

Scaffold split still flatters the model. About half of its test set, 94 of
182 molecules, has a close analog in training at Tanimoto > 0.4, and that
half is predicted about as well as under random split (RF: MAE 0.346,
Spearman 0.813). The remaining half sits near Spearman 0.55. The drop
under similarity split is not explained by the smaller test set alone:
random subsets of the scaffold test set cut down to 86-89 molecules still
reach Spearman 0.69-0.76. Nor by a narrower Y range, which is only about
7% smaller in standard deviation.

Where the evidence is thin:

The random to scaffold step in MAE is the weakest result in this section.
The lower bound of the difference barely clears zero (RF +0.044 [+0.007,
+0.082], XGBoost +0.039 [+0.003, +0.075]). The other steps are firmer.

The Spearman interval under similarity split is wide, about ±0.12, because
that test set holds only 86-89 molecules after roughly half the scaffold
test set is discarded. The direction is solid; the value of 0.55 is not
precise.

## Lipophilicity_AstraZeneca

Same grid, same model configuration and Tanimoto threshold. 4200
molecules, 20% test.

| Model | Split | n_test | MAE ↓ | Spearman ↑ |
|---|---|---|---|---|
| RF | random | 840 | 0.608 [0.586, 0.630] | 0.723 [0.698, 0.744] |
| RF | scaffold | 840 | 0.736 [0.706, 0.767] | 0.607 [0.571, 0.639] |
| RF | similarity | 278-297 | 0.906 [0.849, 0.963] | 0.477 [0.411, 0.538] |
| XGBoost | random | 840 | 0.594 [0.574, 0.616] | 0.728 [0.705, 0.749] |
| XGBoost | scaffold | 840 | 0.733 [0.707, 0.760] | 0.610 [0.577, 0.639] |
| XGBoost | similarity | 278-297 | 0.900 [0.847, 0.953] | 0.484 [0.422, 0.539] |

Side by side with Caco2, for the random to similarity change. MAE is in
different units on the two endpoints, so only relative changes and
Spearman are comparable.

| | Caco2 RF | Caco2 XGB | Lipo RF | Lipo XGB |
|---|---|---|---|---|
| Δ Spearman | −0.270 [−0.392, −0.159] | −0.240 [−0.361, −0.136] | −0.246 [−0.309, −0.185] | −0.244 [−0.303, −0.189] |
| MAE increase | +27% | +23% | +49% | +52% |
| Gain over train mean | 0.465 → 0.277 | 0.461 → 0.297 | 0.366 → 0.123 | 0.379 → 0.130 |

What the runs show:

The pattern is not specific to Caco2. The ordering holds in all 4 seeds
for both models and both metrics (16 of 16), all 12 paired bootstrap
differences exclude zero, and the full ordering survives in 100% of the
resampling draws. Intervals are roughly twice as narrow as on Caco2
(Spearman under similarity ±0.06 against ±0.12) because the test set is
larger.

Again no model dependence was detected. Every "XGBoost minus RF" interval
contains zero, as does the difference of split effects. The closest to the
edge is MAE under random split, −0.013 [−0.027, +0.000]; with this many
comparisons I would not read anything into that.

The Spearman drop is similar on both endpoints, around −0.25, with heavily
overlapping intervals. The MAE increase and the lost advantage over the
baseline are larger on Lipophilicity, but that partly reflects a different
test population rather than a worse model: the similarity test set has a
wider Y range here (sd 1.275 against 1.198 under scaffold), so the mean
predictor also does worse on it (1.03 against 0.97). On Caco2 the range
went the other way. This is why I do not compare absolute MAE between
endpoints.

Scaffold split leaves close analogs here too, more of them: about 66% of
its test set (543-562 of 840) has a training neighbor above Tanimoto 0.4,
against roughly 52% on Caco2. That part is easier to predict (MAE 0.647,
Spearman 0.674-0.676) than the part without a neighbor (0.906,
0.477-0.484), but unlike on Caco2 it does not reach random-split
performance (0.608, 0.723). So the direction replicates and the magnitude
does not.

The similarity drop is not an artifact of test-set size or Y range.
Random subsets of the scaffold test set at matching size give Spearman
0.56-0.66 (RF) and 0.59-0.62 (XGBoost), and the retained part has a wider
rather than narrower Y range.

## Caveats for this section

Two endpoints is better than one but still not many, and both are
regression. I did not check classification (hERG, CYP) because the
reference point I use in the results, `baseline_mean_predictor_mae`, is
only computed for MAE.

The bootstrap is a lower bound on uncertainty. It accounts for test-set
variability only, not for training-set variability or model randomness.

Seeds are not fully independent. Under scaffold split the seed only breaks
ties between equal-sized groups, so different seeds' test sets overlap:
Jaccard 0.35 on Caco2 and 0.29 on Lipophilicity, against 0.11 under random
split. On Lipophilicity, 76 of 840 molecules are in the test set for every
seed. XGBoost also barely depends on the seed itself, having no
subsampling, so most of its spread across seeds comes from the split.

The Tanimoto threshold of 0.4 is a convention, not a derived value, and I
did not test sensitivity to it.

Both models use default hyperparameters, so the finding about model
independence applies to these configurations rather than to the
algorithms in general. One dataset size, one representation, two
tree-based models: nothing here extends to models with a different
inductive bias, such as GNNs.

## Reproducing

From the repo root. One grid cell at a time:

```bash
python scripts/run_caco2_baseline.py --endpoint Lipophilicity_AstraZeneca \
    --model xgboost --split similarity --seed 0
```

Then the analyses, which read `results/`:

```bash
python scripts/aggregate.py      # mean ± sd, between-split differences, per-seed ordering
python scripts/diagnostics.py    # test-set overlap, Y range, kept/removed by the filter
python scripts/bootstrap.py      # confidence intervals, B=5000, seed=2026
```

Each takes `--endpoint Lipophilicity_AstraZeneca` to switch endpoints;
without it they default to Caco2_Wang.

An RF run on Lipophilicity takes about 2 minutes, XGBoost 10-30 seconds.
The first run of `diagnostics.py` or `bootstrap.py` trains from scratch
and takes tens of minutes; predictions are then cached in
`cache/predictions/` and later runs are fast.
