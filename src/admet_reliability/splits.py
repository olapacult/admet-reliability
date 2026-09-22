"""
Ways of splitting data into train/test.

This is the heart of Pillar 2 ("split matters"). Three methods, from most
naive to most rigorous:

- random_split: random split -- deceptive for molecules, because close
  structural "relatives" can end up in both train and test (leakage).
- scaffold_split: splits by Bemis-Murcko scaffold -- an entire cluster of
  molecules sharing the same core goes either to train or to test.
  Forces the model to predict for structurally NEW compounds.
- similarity_threshold_split: even stricter -- removes from the test set
  any molecule that has a close "neighbor" (Tanimoto > threshold) in
  train. Addresses the problem described in Koleiev et al.'s preprint
  (2026): even scaffold split sometimes lets close pairs through.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem import rdFingerprintGenerator

from admet_reliability.featurization import smiles_to_mol

_MORGAN_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def random_split(
    n: int, test_size: float = 0.2, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (train_indices, test_indices) from a random split.

    The "naive" variant -- a baseline to compare the rest against.
    """
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n)
    n_test = int(n * test_size)
    return indices[n_test:], indices[:n_test]


def get_scaffold(smiles: str) -> str | None:
    """Returns the Bemis-Murcko scaffold as a canonical SMILES.

    The scaffold is the molecule's "core": rings + linkers between them,
    without substituents. Two molecules with the same scaffold are
    variants of the same structural motif.
    """
    mol = smiles_to_mol(smiles)
    if mol is None:
        return None
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    return Chem.MolToSmiles(scaffold)


def scaffold_split(
    smiles_list: list[str], test_size: float = 0.2, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (train_indices, test_indices) from a scaffold-based split.

    Groups molecules by Bemis-Murcko scaffold, then assigns WHOLE groups
    (not individual molecules) to train/test -- no scaffold appears in
    both sets at once.

    Strategy: groups are sorted by size, descending; the largest go to
    train (so the model has enough to learn from), and test gets the rare
    scaffolds from the "tail" of the distribution. A group goes to train
    if it still fits the train size target, otherwise to test. `seed`
    only randomizes the order among groups of equal size.
    """
    scaffold_to_indices: dict[str, list[int]] = defaultdict(list)
    for i, smi in enumerate(smiles_list):
        scaffold = get_scaffold(smi)
        # molecules without a valid scaffold (invalid SMILES -> None) go
        # into their own, separate "group" keyed by index. NOTE: the empty
        # scaffold "" (acyclic molecules, e.g. ethanol) is a VALID scaffold
        # and forms one shared group -- hence `is not None`, not a
        # falsy-check.
        key = scaffold if scaffold is not None else f"__invalid_{i}"
        scaffold_to_indices[key].append(i)

    groups = list(scaffold_to_indices.values())
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)

    # sort groups by size, descending (sort is stable, so the random
    # order from shuffle breaks ties) -- large groups (common scaffolds)
    # go to train first, so test gets unique, rare scaffolds (closer to
    # the real-world scenario)
    groups.sort(key=len, reverse=True)

    n_total = len(smiles_list)
    n_test_target = int(n_total * test_size)
    n_train_target = n_total - n_test_target

    train_idx: list[int] = []
    test_idx: list[int] = []
    for group in groups:
        # `not train_idx`: if the first group alone exceeds the train
        # target, it still goes to train -- otherwise train would be empty
        if not train_idx or len(train_idx) + len(group) <= n_train_target:
            train_idx.extend(group)
        else:
            test_idx.extend(group)

    return np.array(train_idx), np.array(test_idx)


def similarity_threshold_split(
    smiles_list: list[str],
    test_size: float = 0.2,
    threshold: float = 0.4,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (train_indices, test_indices) -- the strictest split.

    Starts from scaffold_split, then ADDITIONALLY removes from test any
    molecule that has a close neighbor (Tanimoto > threshold) in train.
    Removed molecules are discarded (they don't go anywhere) -- this is
    intentional: it shows how much of the test set "disappears" once you
    require genuine structural novelty.
    """
    train_idx, test_idx = scaffold_split(smiles_list, test_size=test_size, seed=seed)

    train_fps = []
    for i in train_idx:
        mol = smiles_to_mol(smiles_list[i])
        if mol is not None:
            train_fps.append(_MORGAN_GENERATOR.GetFingerprint(mol))

    kept_test_idx = []
    for i in test_idx:
        mol = smiles_to_mol(smiles_list[i])
        if mol is None:
            continue
        fp = _MORGAN_GENERATOR.GetFingerprint(mol)
        max_sim = max(
            (DataStructs.TanimotoSimilarity(fp, tfp) for tfp in train_fps),
            default=0.0,
        )
        if max_sim <= threshold:
            kept_test_idx.append(i)

    return train_idx, np.array(kept_test_idx)


def max_train_similarity(
    query_smiles: str, train_smiles_list: list[str]
) -> float:
    """Maximum Tanimoto similarity of a given molecule to the whole
    training set.

    This is the foundation for Pillar 3 (applicability domain) -- the
    same function will be used in applicability.py to flag out-of-domain
    predictions.
    """
    mol = smiles_to_mol(query_smiles)
    if mol is None:
        return 0.0
    query_fp = _MORGAN_GENERATOR.GetFingerprint(mol)

    max_sim = 0.0
    for train_smi in train_smiles_list:
        train_mol = smiles_to_mol(train_smi)
        if train_mol is None:
            continue
        train_fp = _MORGAN_GENERATOR.GetFingerprint(train_mol)
        sim = DataStructs.TanimotoSimilarity(query_fp, train_fp)
        max_sim = max(max_sim, sim)
    return max_sim
