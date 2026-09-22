"""
Tests for the splits module.

test_scaffold_split_no_leakage is the MOST IMPORTANT test in the whole
project -- it checks that no molecular scaffold appears in both train and
test at once. If this test ever stops passing, the entire Pillar 2 result
is invalid.
"""

import numpy as np

from admet_reliability.featurization import canonical_smiles
from admet_reliability.splits import (
    get_scaffold,
    random_split,
    scaffold_split,
    similarity_threshold_split,
)

# Test set: a few pairs of "close relatives" (same scaffold, different
# substituents) + a few unrelated molecules.
SMILES_TEST_SET = [
    "c1ccccc1",                    # benzene
    "Cc1ccccc1",                   # toluene -- same scaffold as benzene
    "Cc1ccc(C)cc1",                # xylene -- same scaffold as benzene
    "CC(=O)Oc1ccccc1C(=O)O",       # aspirin
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",  # ibuprofen
    "COc1ccc2cc(ccc2c1)C(C)C(=O)O",# naproxen
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",  # caffeine
    "CC(=O)Nc1ccc(O)cc1",          # paracetamol
    "CCO",                          # ethanol
    "CCN",                          # ethylamine
]


def test_random_split_covers_all_indices():
    train_idx, test_idx = random_split(n=10, test_size=0.2, seed=42)
    all_idx = set(train_idx.tolist()) | set(test_idx.tolist())
    assert all_idx == set(range(10))
    assert len(set(train_idx.tolist()) & set(test_idx.tolist())) == 0


def test_random_split_respects_test_size():
    train_idx, test_idx = random_split(n=100, test_size=0.2, seed=42)
    assert len(test_idx) == 20
    assert len(train_idx) == 80


def test_random_split_is_deterministic_with_seed():
    train_a, test_a = random_split(n=50, test_size=0.2, seed=123)
    train_b, test_b = random_split(n=50, test_size=0.2, seed=123)
    assert np.array_equal(train_a, train_b)
    assert np.array_equal(test_a, test_b)


def test_get_scaffold_groups_related_molecules():
    # benzene, toluene, and xylene should share the same scaffold (the
    # benzene ring)
    scaffold_benzene = get_scaffold("c1ccccc1")
    scaffold_toluene = get_scaffold("Cc1ccccc1")
    scaffold_xylene = get_scaffold("Cc1ccc(C)cc1")
    assert scaffold_benzene == scaffold_toluene == scaffold_xylene


def test_get_scaffold_invalid_smiles_returns_none():
    assert get_scaffold("i_am_not_a_smiles(((") is None


def test_scaffold_split_no_leakage():
    """MOST IMPORTANT TEST: no scaffold may appear in both train and test
    at once. This is the guarantee that your scaffold split really splits
    the data the way README claims."""
    train_idx, test_idx = scaffold_split(SMILES_TEST_SET, test_size=0.3, seed=42)

    train_scaffolds = {get_scaffold(SMILES_TEST_SET[i]) for i in train_idx}
    test_scaffolds = {get_scaffold(SMILES_TEST_SET[i]) for i in test_idx}

    overlap = train_scaffolds & test_scaffolds
    assert overlap == set(), f"Scaffold leakage between train and test: {overlap}"


def test_scaffold_split_benzene_family_stays_together():
    """Benzene, toluene, and xylene share the same scaffold -- they must
    end up together in the same set (train OR test, never split apart)."""
    train_idx, test_idx = scaffold_split(SMILES_TEST_SET, test_size=0.3, seed=42)

    benzene_family_indices = {0, 1, 2}  # benzene, toluene, xylene in SMILES_TEST_SET
    in_train = benzene_family_indices & set(train_idx.tolist())
    in_test = benzene_family_indices & set(test_idx.tolist())

    # the whole family must be in one set, not split across both
    assert len(in_train) == 0 or len(in_test) == 0


def test_scaffold_split_covers_all_valid_molecules():
    train_idx, test_idx = scaffold_split(SMILES_TEST_SET, test_size=0.3, seed=42)
    all_idx = set(train_idx.tolist()) | set(test_idx.tolist())
    assert all_idx == set(range(len(SMILES_TEST_SET)))


def test_similarity_threshold_split_is_stricter_than_scaffold():
    """The similarity-threshold split should leave AS MANY OR FEWER
    molecules in the test set than a plain scaffold split -- because it
    additionally drops close neighbors."""
    _, scaffold_test = scaffold_split(SMILES_TEST_SET, test_size=0.3, seed=42)
    _, strict_test = similarity_threshold_split(
        SMILES_TEST_SET, test_size=0.3, threshold=0.4, seed=42
    )
    assert len(strict_test) <= len(scaffold_test)


def test_no_duplicate_canonical_smiles_across_split():
    """Extra guarantee: after canonicalization, no molecule (literally the
    same molecule, not just the same scaffold) repeats between train and
    test."""
    train_idx, test_idx = scaffold_split(SMILES_TEST_SET, test_size=0.3, seed=42)

    train_canon = {canonical_smiles(SMILES_TEST_SET[i]) for i in train_idx}
    test_canon = {canonical_smiles(SMILES_TEST_SET[i]) for i in test_idx}

    assert train_canon & test_canon == set()


# Set with a clear hierarchy of scaffold group sizes:
# benzene x5, pyridine x2, and 3 unique (singletons).
SMILES_SIZED_GROUPS = [
    "c1ccccc1",         # 0-4: benzene scaffold (largest group, 5)
    "Cc1ccccc1",
    "CCc1ccccc1",
    "Oc1ccccc1",
    "Nc1ccccc1",
    "c1ccncc1",         # 5-6: pyridine scaffold (group of 2)
    "Cc1ccncc1",
    "c1ccc2ccccc2c1",   # 7: naphthalene (singleton)
    "c1ccc2[nH]ccc2c1", # 8: indole (singleton)
    "c1ccsc1",          # 9: thiophene (singleton)
]


def test_scaffold_split_puts_largest_groups_in_train():
    """The largest scaffold groups must go to TRAIN, and test should get
    the rare scaffolds (as in DeepChem/Chemprop and as scaffold_split's
    docstring states). The reverse ordering makes test dominated by a
    handful of the most common scaffolds while the model trains on rare
    ones -- not the "new compound with a new core" scenario."""
    for seed in (0, 1, 42, 123):
        train_idx, test_idx = scaffold_split(
            SMILES_SIZED_GROUPS, test_size=0.3, seed=seed
        )
        train_set, test_set = set(train_idx.tolist()), set(test_idx.tolist())

        # the whole largest group (benzene, indices 0-4) is in train
        assert {0, 1, 2, 3, 4} <= train_set, f"seed={seed}: benzene not in train"

        # test consists solely of rare scaffolds (singletons)
        test_scaffolds = [get_scaffold(SMILES_SIZED_GROUPS[i]) for i in test_set]
        assert len(test_scaffolds) == len(set(test_scaffolds)), (
            f"seed={seed}: scaffolds repeat in the test set {test_scaffolds}"
        )

        # test size matches test_size
        assert len(test_set) == 3


def test_scaffold_split_acyclic_molecules_stay_together():
    """Acyclic molecules have an empty scaffold "" -- this is one shared
    group, not separate singletons. (Regression test: a falsy-check on ""
    used to treat them as invalid SMILES and split them across train and
    test.)"""
    smiles = ["CCO", "CCN", "CCC", "CCCC", "c1ccccc1", "Cc1ccccc1",
              "c1ccncc1", "c1ccsc1", "c1ccc2ccccc2c1", "c1ccoc1"]
    for seed in (0, 1, 42, 123):
        train_idx, test_idx = scaffold_split(smiles, test_size=0.3, seed=seed)
        acyclic = {0, 1, 2, 3}
        assert acyclic <= set(train_idx.tolist()) or acyclic <= set(test_idx.tolist())
