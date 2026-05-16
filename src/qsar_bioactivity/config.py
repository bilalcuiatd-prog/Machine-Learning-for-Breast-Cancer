"""Configuration objects for QSAR bioactivity experiments."""

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class ExperimentConfig:
    """Main experiment configuration."""

    data_path: Path
    target_name: str = "QSAR_Target"
    output_dir: Path = Path("results")
    figure_dir: Path = Path("figures")
    model_dir: Path = Path("models")
    random_state: int = 42
    test_size_scaffold_fraction: float = 0.20
    ecfp_bits: int = 2048
    ecfp_radius: int = 2
    variance_threshold: float = 0.005
    classification_threshold: float = 0.50
    top_n_features: int = 20
    run_permutation_importance: bool = False
    run_tsne: bool = True
    max_tsne_samples: int = 2000
    svc_c_grid: Sequence[float] = (1.0, 3.0, 10.0, 30.0)
