# ADMET reliability: when can you trust the model?

Standard ADMET benchmarks report one number per model on one split. This
project asks a different question: how much of that number survives
contact with molecules the model has not seen anything like before, and
can you tell in advance which predictions to distrust?

Two TDC regression endpoints (Caco2_Wang, Lipophilicity_AstraZeneca),
Random Forest and XGBoost on Morgan fingerprints, three splits of
increasing strictness, 4 seeds. 48 runs, with bootstrap confidence
intervals on everything.

Two results so far:

**Stricter splits cost about 0.25 Spearman.** Going from a random split to
one that removes every test molecule with a close training analog costs
−0.27 Spearman on Caco2 and −0.25 on Lipophilicity. The model's advantage
over a predict-the-training-mean baseline falls from 46% to 28-30% on
Caco2, and from 37% to 12-13% on Lipophilicity. The ordering random >
scaffold > similarity holds in every seed, both models and both metrics.
Scaffold split, the usual "hard" choice, is milder than it looks: 52% of
its Caco2 test set and 66% of its Lipophilicity test set still has a
training neighbor above Tanimoto 0.4, and that portion is predicted
noticeably better than the rest.

**Similarity to the training set predicts error, so it works as a trust
signal.** In 10 of 12 endpoint × split × model checks, a molecule's
maximum Tanimoto similarity to train correlates negatively with the
model's absolute error on it. Keeping only the most similar 13-24% of
predictions cuts MAE by 33-40%. The 2 exceptions come from one split
mechanically truncating the similarity range, not from the effect
disappearing.

RF and XGBoost were statistically indistinguishable throughout, on every
split and every metric.

Details, full tables and caveats:

- [Does the split change the result?](docs/split-matters.md)
- [Can you tell in advance which predictions to distrust?](docs/applicability-domain.md)

## Scope and limits

Worth stating up front, since it bounds everything above: two regression
endpoints, two tree-based models, one molecular representation, default
hyperparameters. The bootstrap intervals cover test-set variability only,
so they are a lower bound on real uncertainty. The Tanimoto threshold of
0.4 is a convention rather than a derived value. Nothing here transfers to
models with a different inductive bias, which is why a GNN comparison is
on the list below.

## Planned

Interpretability (why a given prediction), uncertainty calibration
(whether a model's stated confidence is real), and GNN against baseline
(whether deep learning pays off at these dataset sizes).

## Running it

```bash
pip install -e .
pytest tests/
```

PyTDC pins outdated dependencies and needs a two-stage install on Python
3.12+; [INSTALL.md](INSTALL.md) has the working sequence. Datasets are
downloaded automatically on first use.

Reproduction commands for each result are in the two documents linked
above.

## Layout

```
src/admet_reliability/  package source
scripts/                runs (run_caco2_baseline.py) and analyses
                        (aggregate.py, diagnostics.py, bootstrap.py,
                        applicability_analysis.py)
tests/                  unit tests
results/                run results, one JSON per run
notebooks/              exploration
docs/                   write-ups of each result
```

## Stack

Python, RDKit, scikit-learn, XGBoost, Therapeutics Data Commons.

## Context

The angle was prompted by Koleiev et al. (bioRxiv, 2026), who audited
reproducibility of models on the TDC leaderboard. This goes the other
direction: rather than auditing published models, it builds its own and
tries to judge the reliability of a single prediction.
