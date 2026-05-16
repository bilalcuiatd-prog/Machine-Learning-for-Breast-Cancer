"""General utility functions."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np


def set_global_seed(seed: int) -> None:
    """Set global random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if it does not exist and return it as Path."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj: Dict[str, Any], path: str | Path) -> None:
    """Save dictionary as formatted JSON."""
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def save_joblib(obj: Any, path: str | Path) -> None:
    """Save Python object using joblib."""
    path = Path(path)
    ensure_dir(path.parent)
    joblib.dump(obj, path)
