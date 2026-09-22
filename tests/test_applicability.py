"""Tests for the applicability module (Pillar 3)."""

import numpy as np

from admet_reliability.applicability import (
    flag_out_of_domain,
    max_train_similarity_batch,
    train_fingerprints,
)
from admet_reliability.splits import max_train_similarity

TRAIN = [
    "c1ccccc1",                    # benzene
    "Cc1ccccc1",                   # toluene
    "CC(=O)Oc1ccccc1C(=O)O",       # aspirin
]
QUERY_CLOSE = "Cc1ccc(C)cc1"       # xylene -- same scaffold as benzene/toluene
QUERY_FAR = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"  # caffeine -- structurally unrelated
INVALID_SMILES = "i_am_not_a_smiles((("


def test_batch_matches_pairwise_version():
    # the batched version must agree with the existing per-molecule
    # max_train_similarity for every query, not just on average
    fps = train_fingerprints(TRAIN)
    queries = [QUERY_CLOSE, QUERY_FAR, TRAIN[0]]
    batch = max_train_similarity_batch(queries, fps)
    pairwise = [max_train_similarity(q, TRAIN) for q in queries]
    np.testing.assert_allclose(batch, pairwise, atol=1e-9)


def test_close_query_has_higher_similarity_than_far_query():
    fps = train_fingerprints(TRAIN)
    sims = max_train_similarity_batch([QUERY_CLOSE, QUERY_FAR], fps)
    assert sims[0] > sims[1]


def test_molecule_identical_to_a_training_molecule_has_similarity_one():
    fps = train_fingerprints(TRAIN)
    sims = max_train_similarity_batch([TRAIN[0]], fps)
    assert abs(sims[0] - 1.0) < 1e-9


def test_invalid_test_smiles_gets_zero_similarity():
    fps = train_fingerprints(TRAIN)
    sims = max_train_similarity_batch([INVALID_SMILES], fps)
    assert sims[0] == 0.0


def test_empty_training_set_gives_zero_similarity_for_everyone():
    sims = max_train_similarity_batch([QUERY_CLOSE, QUERY_FAR], train_fps=[])
    assert (sims == 0.0).all()


def test_invalid_training_smiles_are_skipped_not_counted_as_zero_fingerprint():
    fps = train_fingerprints(TRAIN + [INVALID_SMILES])
    assert len(fps) == len(TRAIN)  # the invalid one contributed no fingerprint


def test_flag_out_of_domain_uses_threshold_correctly():
    sims = np.array([0.0, 0.39, 0.4, 0.41, 1.0])
    flags = flag_out_of_domain(sims, threshold=0.4)
    # "<= threshold" is out of domain (matches similarity_threshold_split's
    # own "<= threshold" keep-rule for the *kept*/in-domain side, negated)
    np.testing.assert_array_equal(flags, [True, True, True, False, False])
