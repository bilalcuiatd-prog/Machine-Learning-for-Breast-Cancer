"""Molecular fingerprint generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, MACCSkeys
from sklearn.feature_selection import VarianceThreshold


@dataclass
class FingerprintResult:
    """Container for fingerprint matrices and feature names."""

    X: np.ndarray
    feature_names: List[str]
    ecfp_raw: np.ndarray
    maccs_raw: np.ndarray
    variance_selector: VarianceThreshold
    invalid_indices: List[int]


def ecfp4_bits(smiles: str, n_bits: int = 2048, radius: int = 2) -> Optional[np.ndarray]:
    """Return Morgan/ECFP bit vector for a SMILES string."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    arr = np.zeros((n_bits,), dtype=np.int8)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr.astype(np.uint8)


def maccs_bits(smiles: str) -> Optional[np.ndarray]:
    """Return MACCS key bit vector for a SMILES string."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = MACCSkeys.GenMACCSKeys(mol)
    arr = np.zeros((fp.GetNumBits(),), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr.astype(np.uint8)


def build_fingerprints(
    smiles: np.ndarray,
    n_bits: int = 2048,
    radius: int = 2,
    variance_threshold: float = 0.005,
) -> FingerprintResult:
    """Build ECFP4 + MACCS fingerprints and apply ECFP variance filtering."""
    smiles = np.asarray(smiles).astype(str)
    n = len(smiles)

    X_ecfp = np.zeros((n, n_bits), dtype=np.uint8)
    X_maccs = np.zeros((n, 167), dtype=np.uint8)
    invalid_indices: List[int] = []

    for i, smi in enumerate(smiles):
        try:
            e = ecfp4_bits(smi, n_bits=n_bits, radius=radius)
            m = maccs_bits(smi)
            if e is None or m is None:
                invalid_indices.append(i)
                continue
            X_ecfp[i, :] = e
            X_maccs[i, :] = m
        except Exception:
            invalid_indices.append(i)

    selector = VarianceThreshold(threshold=variance_threshold)
    X_ecfp_filtered = selector.fit_transform(X_ecfp)

    kept_ecfp_indices = selector.get_support(indices=True)
    feature_names = [f"ECFP4_{i}" for i in kept_ecfp_indices]
    feature_names.extend([f"MACCS_{i}" for i in range(X_maccs.shape[1])])

    X = np.hstack([X_ecfp_filtered, X_maccs]).astype(np.uint8)
    return FingerprintResult(
        X=X,
        feature_names=feature_names,
        ecfp_raw=X_ecfp,
        maccs_raw=X_maccs,
        variance_selector=selector,
        invalid_indices=invalid_indices,
    )


def tanimoto_kernel(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Compute Tanimoto similarity kernel for binary fingerprint matrices."""
    A = A.astype(np.uint8)
    B = B.astype(np.uint8)
    inter = A @ B.T
    a = A.sum(axis=1)[:, None]
    b = B.sum(axis=1)[None, :]
    den = a + b - inter
    return np.divide(inter, den, out=np.zeros_like(inter, dtype=float), where=den != 0)
