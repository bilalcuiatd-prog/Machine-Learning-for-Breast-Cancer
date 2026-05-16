"""Data loading and binary target preparation."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {
    "molecule_chembl_id",
    "canonical_smiles",
    "class",
    "MW",
    "LogP",
    "NumHDonors",
    "NumHAcceptors",
    "pIC50",
}


def load_bioactivity_csv(path: str | Path) -> pd.DataFrame:
    """Load and validate a bioactivity CSV file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df.copy()
    df["canonical_smiles"] = df["canonical_smiles"].astype(str).fillna("")
    return df


def _map_two_classes_to_binary(values: Iterable) -> dict:
    """Map two class labels to 0 and 1 deterministically."""
    rem = sorted(pd.unique(values))
    if len(rem) != 2:
        raise ValueError(f"Expected exactly two classes, got {rem}")
    if pd.Series(rem).dtype == object:
        return {rem[0]: 0, rem[1]: 1}
    return {int(rem[0]): 0, int(rem[1]): 1}


def make_binary_target(
    df: pd.DataFrame,
    class_col: str = "class",
    pIC50_col: str = "pIC50",
) -> pd.DataFrame:
    """Convert a bioactivity table into strict binary classification.

    Rules:
    - If already binary, remap to 0/1.
    - If 3 classes, remove the intermediate class.
    - If more than 3 classes, keep the two pIC50-extreme classes only.
    """
    df = df.copy()
    y = df[class_col]
    uniq = pd.unique(y)

    if len(uniq) == 2:
        mapping = _map_two_classes_to_binary(y)
        df[class_col] = df[class_col].map(mapping).astype(int)
        return df

    if len(uniq) == 3:
        if np.issubdtype(y.dtype, np.number) and 1 in set(uniq):
            df2 = df[df[class_col] != 1].copy()
        else:
            drop_label = None
            if y.dtype == object:
                for label in uniq:
                    text = str(label).lower()
                    if "inter" in text or "mid" in text:
                        drop_label = label
                        break
            if drop_label is None:
                med = df.groupby(class_col)[pIC50_col].median().sort_values()
                drop_label = med.index[1]
            df2 = df[df[class_col] != drop_label].copy()

        mapping = _map_two_classes_to_binary(df2[class_col])
        df2[class_col] = df2[class_col].map(mapping).astype(int)
        return df2

    stats = df.groupby(class_col)[pIC50_col].median().sort_values()
    keep = [stats.index[0], stats.index[-1]]
    df2 = df[df[class_col].isin(keep)].copy()
    mapping = _map_two_classes_to_binary(df2[class_col])
    df2[class_col] = df2[class_col].map(mapping).astype(int)
    return df2


def prepare_dataset(path: str | Path) -> pd.DataFrame:
    """Load CSV and return a binary-classification-ready dataframe."""
    df = load_bioactivity_csv(path)
    df = make_binary_target(df)
    n_classes = df["class"].nunique()
    if n_classes != 2:
        raise ValueError(f"Target is still not binary after filtering: {df['class'].value_counts()}")
    return df.reset_index(drop=True)
