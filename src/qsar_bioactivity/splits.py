"""Dataset splitting utilities."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import train_test_split


def scaffold_from_smiles(smiles: str) -> str:
    """Return Bemis-Murcko scaffold SMILES for one molecule."""
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return ""
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol)


def scaffold_series(smiles_iter) -> pd.Series:
    """Return scaffold series for a SMILES iterable."""
    return pd.Series([scaffold_from_smiles(s) for s in smiles_iter])


def scaffold_train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    smiles,
    test_fraction: float = 0.20,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.Series]:
    """Split data by Murcko scaffolds.

    If scaffold split accidentally creates a one-class test set, the function falls back
    to a stratified random split. This prevents metric failure on very small datasets.
    """
    scaffolds = scaffold_series(smiles)
    unique_scaffolds = scaffolds.unique()
    rng = np.random.RandomState(random_state)
    rng.shuffle(unique_scaffolds)

    n_test_scaffolds = max(1, int(test_fraction * len(unique_scaffolds)))
    test_scaffolds = set(unique_scaffolds[:n_test_scaffolds])
    is_test = scaffolds.isin(test_scaffolds).to_numpy()

    train_idx = np.where(~is_test)[0]
    test_idx = np.where(is_test)[0]

    if len(train_idx) == 0 or len(test_idx) == 0 or len(np.unique(y[test_idx])) < 2:
        train_idx, test_idx = train_test_split(
            np.arange(len(y)),
            test_size=test_fraction,
            random_state=random_state,
            stratify=y,
        )

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx], train_idx, test_idx, scaffolds
