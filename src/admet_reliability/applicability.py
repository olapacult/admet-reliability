"""
Applicability domain: when should a prediction NOT be trusted?

Pillar 3. The core idea: a model interpolates well near molecules it has
seen and extrapolates poorly far from them. Distance to the training set
(here, 1 - max Tanimoto similarity to any training molecule) is a cheap,
model-agnostic proxy for "how far outside what the model has seen is
this query". This module tests whether that proxy actually predicts
error, and provides the tools to flag low-confidence predictions.

Builds on splits.max_train_similarity, which computes this per molecule
by re-parsing the training set on every call -- fine for a handful of
one-off queries, too slow for scoring an entire test set. This module
adds a batched version that precomputes training fingerprints once.
"""

from __future__ import annotations

import numpy as np
from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator

from admet_reliability.featurization import smiles_to_mol

# Same config as splits.py / featurization.py (radius=2, fpSize=2048 ==
# "ECFP4") -- must match so similarities here are comparable to the ones
# used for similarity_threshold_split in Pillar 2.
_MORGAN_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def train_fingerprints(train_smiles: list[str]) -> list:
    """Precomputes Morgan fingerprints for a training set, once, so they
    can be reused across many similarity queries (see
    max_train_similarity_batch). Invalid SMILES are silently skipped, same
    as elsewhere in this codebase.
    """
    fps = []
    for smi in train_smiles:
        mol = smiles_to_mol(smi)
        if mol is not None:
            fps.append(_MORGAN_GENERATOR.GetFingerprint(mol))
    return fps


def max_train_similarity_batch(
    test_smiles: list[str], train_fps: list
) -> np.ndarray:
    """Vectorized sibling of splits.max_train_similarity: for each test
    molecule, returns the max Tanimoto similarity to a PRECOMPUTED set of
    training fingerprints (build train_fps once with train_fingerprints()
    and reuse it here for every test molecule).

    Orders of magnitude faster than calling max_train_similarity() in a
    loop, for two reasons: it never re-parses the training SMILES, and it
    uses RDKit's BulkTanimotoSimilarity (C-level) instead of a Python
    double loop.

    A test molecule that fails to parse, or an empty training set, gives
    similarity 0.0 (out of domain by construction).
    """
    out = np.zeros(len(test_smiles), dtype=float)
    if not train_fps:
        return out
    for i, smi in enumerate(test_smiles):
        mol = smiles_to_mol(smi)
        if mol is None:
            continue
        fp = _MORGAN_GENERATOR.GetFingerprint(mol)
        out[i] = max(DataStructs.BulkTanimotoSimilarity(fp, train_fps))
    return out


def flag_out_of_domain(
    similarities: np.ndarray, threshold: float = 0.4
) -> np.ndarray:
    """Boolean mask: True where a prediction should be flagged as
    out-of-domain / untrustworthy, i.e. its max similarity to the training
    set is at or below `threshold`.

    threshold=0.4 matches the Tanimoto threshold used for similarity_split
    in Pillar 2, so "out of domain" here means the same thing as "would be
    dropped from the test set under the strictest split".
    """
    return similarities <= threshold
