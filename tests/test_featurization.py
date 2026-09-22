"""Tests for the featurization module."""

import numpy as np
import pytest

from admet_reliability.featurization import (
    DESCRIPTOR_NAMES,
    canonical_smiles,
    featurize_batch,
    molecular_descriptors,
    morgan_fingerprint,
    smiles_to_mol,
)

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
INVALID_SMILES = "i_am_not_a_smiles((("


def test_valid_smiles_parses():
    mol = smiles_to_mol(ASPIRIN)
    assert mol is not None


def test_invalid_smiles_returns_none():
    mol = smiles_to_mol(INVALID_SMILES)
    assert mol is None


def test_empty_smiles_returns_none():
    assert smiles_to_mol("") is None
    assert smiles_to_mol(None) is None


def test_canonical_smiles_is_deterministic():
    # Two different representations of the same molecule (benzene) should
    # give the same canonical SMILES
    variant_a = canonical_smiles("c1ccccc1")
    variant_b = canonical_smiles("C1=CC=CC=C1")
    assert variant_a == variant_b


def test_morgan_fingerprint_has_correct_dimension():
    fp = morgan_fingerprint(ASPIRIN)
    assert fp is not None
    assert fp.shape == (2048,)
    assert fp.dtype == np.int8


def test_morgan_fingerprint_invalid_smiles_returns_none():
    assert morgan_fingerprint(INVALID_SMILES) is None


def test_morgan_fingerprint_has_some_bits_set():
    # Sanity check -- the fingerprint of a non-empty molecule shouldn't be
    # all zeros
    fp = morgan_fingerprint(ASPIRIN)
    assert fp.sum() > 0


def test_descriptors_have_correct_dimension():
    desc = molecular_descriptors(ASPIRIN)
    assert desc is not None
    assert desc.shape == (len(DESCRIPTOR_NAMES),)


def test_descriptors_molwt_is_reasonable():
    # Aspirin has a molecular weight of ~180 g/mol -- sanity check on the
    # value's plausibility
    desc = molecular_descriptors(ASPIRIN)
    molwt_index = DESCRIPTOR_NAMES.index("MolWt")
    assert 175 < desc[molwt_index] < 185


def test_featurize_batch_skips_invalid_smiles():
    smiles_list = [ASPIRIN, INVALID_SMILES, ASPIRIN]
    features, valid_indices = featurize_batch(smiles_list, representation="fingerprint")
    assert features.shape == (2, 2048)
    assert valid_indices == [0, 2]


def test_featurize_batch_descriptors():
    smiles_list = [ASPIRIN, ASPIRIN]
    features, valid_indices = featurize_batch(smiles_list, representation="descriptors")
    assert features.shape == (2, len(DESCRIPTOR_NAMES))
    assert valid_indices == [0, 1]
