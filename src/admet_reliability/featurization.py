"""
Molecular featurization: SMILES -> fingerprints / descriptors.

Two parallel representations (per the project plan):
- Morgan fingerprint (ECFP4, radius=2, 2048 bits) -- primary representation for models
- RDKit descriptor set -- a more readable representation, useful later for
  interpretability (Pillar 4: SHAP is much more readable on named features
  than on anonymous fingerprint bits)
"""

from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem import rdFingerprintGenerator

# Key physicochemical descriptors -- readable, interpretable features.
# This is a deliberately small, curated set (not all ~200 RDKit descriptors),
# so that SHAP later gives readable explanations instead of 200 weakly
# relevant features.
DESCRIPTOR_NAMES = [
    "MolWt",            # molecular weight
    "MolLogP",          # lipophilicity (Crippen logP)
    "TPSA",             # topological polar surface area
    "NumHDonors",       # hydrogen bond donors
    "NumHAcceptors",    # hydrogen bond acceptors
    "NumRotatableBonds",# number of rotatable bonds
    "NumAromaticRings", # number of aromatic rings
    "RingCount",        # total ring count
    "FractionCSP3",     # fraction of sp3 carbon atoms ("three-dimensionality" measure)
    "HeavyAtomCount",   # number of heavy atoms
    "NumValenceElectrons",
    "NumSaturatedRings",
    "NumAliphaticRings",
    "LabuteASA",        # approximate solvent-accessible surface area
    "BalabanJ",         # topological index
]

# Morgan fingerprint generator -- radius=2 corresponds to the "ECFP4"
# convention (radius 2 -> name multiplies by 2 = ECFP4). Standard in the
# ADMET literature.
_MORGAN_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=2048
)


def smiles_to_mol(smiles: str) -> Chem.Mol | None:
    """Parses a SMILES string into a Mol object. Returns None for an
    invalid SMILES.

    This is the first validation point in the whole pipeline -- every
    SMILES from TDC should pass, but always check anyway (see
    tests/test_featurization.py).
    """
    if not smiles or not isinstance(smiles, str):
        return None
    mol = Chem.MolFromSmiles(smiles)
    return mol


def canonical_smiles(smiles: str) -> str | None:
    """Returns the canonical SMILES -- a unified string form.

    Important when checking whether a given molecule appears in both
    train and test at once (test_splits.py) -- compare canonical SMILES,
    not raw strings, because the same molecule can have multiple valid
    string representations.
    """
    mol = smiles_to_mol(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def morgan_fingerprint(smiles: str) -> np.ndarray | None:
    """SMILES -> Morgan fingerprint (ECFP4, 2048 bits) as a numpy vector.

    Returns None if the SMILES is invalid -- check this before using it
    in the pipeline (don't assume everything will succeed).
    """
    mol = smiles_to_mol(smiles)
    if mol is None:
        return None
    fp = _MORGAN_GENERATOR.GetFingerprint(mol)
    arr = np.zeros((2048,), dtype=np.int8)
    for bit in fp.GetOnBits():
        arr[bit] = 1
    return arr


def molecular_descriptors(smiles: str) -> np.ndarray | None:
    """SMILES -> vector of key physicochemical descriptors.

    Order matches DESCRIPTOR_NAMES -- use that constant to label the
    columns (e.g. in a DataFrame or later in SHAP).
    """
    mol = smiles_to_mol(smiles)
    if mol is None:
        return None
    values = []
    for name in DESCRIPTOR_NAMES:
        func = getattr(Descriptors, name)
        values.append(func(mol))
    return np.array(values, dtype=float)


def featurize_batch(
    smiles_list: list[str], representation: str = "fingerprint"
) -> tuple[np.ndarray, list[int]]:
    """Featurizes a list of SMILES. Returns (feature matrix, indices of
    valid SMILES).

    Molecules that fail to parse are skipped -- the returned indices tell
    you which original positions survived (useful for filtering the
    corresponding y labels).

    representation: "fingerprint" or "descriptors"
    """
    featurize_fn = (
        morgan_fingerprint if representation == "fingerprint" else molecular_descriptors
    )
    features = []
    valid_indices = []
    for i, smi in enumerate(smiles_list):
        feat = featurize_fn(smi)
        if feat is not None:
            features.append(feat)
            valid_indices.append(i)
    return np.array(features), valid_indices
