#!/usr/bin/env python
"""Run binary QSAR bioactivity classification experiment.

Example:
    python scripts/run_experiment.py \
        --data data/raw/Aromatase_04_bioactivity_data_3class_pIC50.csv \
        --target-name Aromatase \
        --output-dir results/aromatase \
        --figure-dir figures/aromatase \
        --model-dir models/aromatase
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

# Allow running the script without installing the package.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from qsar_bioactivity.config import ExperimentConfig
from qsar_bioactivity.data import prepare_dataset
from qsar_bioactivity.features import build_fingerprints
from qsar_bioactivity.metrics import binary_metrics, print_metric_line
from qsar_bioactivity.models import fit_all_models
from qsar_bioactivity.plots import generate_all_plots
from qsar_bioactivity.splits import scaffold_train_test_split
from qsar_bioactivity.utils import ensure_dir, save_joblib, set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Binary QSAR bioactivity classification pipeline")
    parser.add_argument("--data", type=Path, required=True, help="Path to input bioactivity CSV file")
    parser.add_argument("--target-name", type=str, default="QSAR_Target", help="Target/protein name used in plots")
    parser.add_argument("--output-dir", type=Path, default=Path("results"), help="Directory for CSV outputs")
    parser.add_argument("--figure-dir", type=Path, default=Path("figures"), help="Directory for generated figures")
    parser.add_argument("--model-dir", type=Path, default=Path("models"), help="Directory for saved models")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    parser.add_argument("--test-fraction", type=float, default=0.20, help="Fraction of scaffolds assigned to test set")
    parser.add_argument("--ecfp-bits", type=int, default=2048, help="Number of ECFP/Morgan bits")
    parser.add_argument("--ecfp-radius", type=int, default=2, help="ECFP/Morgan radius; radius=2 is ECFP4")
    parser.add_argument("--variance-threshold", type=float, default=0.005, help="ECFP variance threshold")
    parser.add_argument("--threshold", type=float, default=0.50, help="Classification probability threshold")
    parser.add_argument("--no-tsne", action="store_true", help="Disable t-SNE plots")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig(
        data_path=args.data,
        target_name=args.target_name,
        output_dir=args.output_dir,
        figure_dir=args.figure_dir,
        model_dir=args.model_dir,
        random_state=args.random_state,
        test_size_scaffold_fraction=args.test_fraction,
        ecfp_bits=args.ecfp_bits,
        ecfp_radius=args.ecfp_radius,
        variance_threshold=args.variance_threshold,
        classification_threshold=args.threshold,
        run_tsne=not args.no_tsne,
    )

    set_global_seed(cfg.random_state)
    ensure_dir(cfg.output_dir)
    ensure_dir(cfg.figure_dir)
    ensure_dir(cfg.model_dir)

    print(f"\n=== Loading dataset: {cfg.data_path} ===")
    df = prepare_dataset(cfg.data_path)
    print(f"Rows after binary filtering: {len(df)}")
    print("Class distribution:")
    print(df["class"].value_counts().sort_index())

    y = df["class"].astype(int).to_numpy()
    smiles = df["canonical_smiles"].astype(str).to_numpy()

    print("\n=== Generating ECFP4 + MACCS fingerprints ===")
    fp = build_fingerprints(
        smiles,
        n_bits=cfg.ecfp_bits,
        radius=cfg.ecfp_radius,
        variance_threshold=cfg.variance_threshold,
    )
    X = fp.X
    print(f"Feature matrix shape: {X.shape}")
    if fp.invalid_indices:
        print(f"Warning: {len(fp.invalid_indices)} invalid SMILES rows were encoded as zero vectors.")

    print("\n=== Creating scaffold split ===")
    X_train, X_test, y_train, y_test, train_idx, test_idx, scaffolds = scaffold_train_test_split(
        X,
        y,
        smiles,
        test_fraction=cfg.test_size_scaffold_fraction,
        random_state=cfg.random_state,
    )
    print(f"Train shape: {X_train.shape} | Test shape: {X_test.shape}")
    print(f"Train positives: {int(y_train.sum())} | Test positives: {int(y_test.sum())}")

    split_df = df.copy()
    split_df["scaffold"] = scaffolds.values
    split_df["split"] = "train"
    split_df.loc[test_idx, "split"] = "test"
    split_df.to_csv(cfg.output_dir / "dataset_with_splits.csv", index=False)

    print("\n=== Fitting models ===")
    fit_result = fit_all_models(
        X_train,
        X_test,
        y_train,
        y_test,
        c_grid=cfg.svc_c_grid,
        random_state=cfg.random_state,
    )

    print("\n=== Evaluating models ===")
    rows = []
    for model_name, proba in fit_result.probas.items():
        metrics = binary_metrics(y_test, proba, threshold=cfg.classification_threshold)
        print_metric_line(model_name, metrics)
        row = {"model": model_name, **metrics}
        rows.append(row)

        pred = (proba >= cfg.classification_threshold).astype(int)
        cm = confusion_matrix(y_test, pred, labels=[0, 1])
        pd.DataFrame(cm, index=["true_0", "true_1"], columns=["pred_0", "pred_1"]).to_csv(
            cfg.output_dir / f"confusion_matrix_{model_name}.csv"
        )

    summary = pd.DataFrame(rows).set_index("model").sort_values("roc_auc", ascending=False)
    summary.to_csv(cfg.output_dir / "metrics_summary.csv")
    print("\n=== Summary sorted by ROC-AUC ===")
    print(summary.round(4))

    pred_df = pd.DataFrame({
        "row_index": test_idx,
        "molecule_chembl_id": df.loc[test_idx, "molecule_chembl_id"].values,
        "canonical_smiles": df.loc[test_idx, "canonical_smiles"].values,
        "y_true": y_test,
    })
    for model_name, proba in fit_result.probas.items():
        pred_df[f"proba_{model_name}"] = proba
        pred_df[f"pred_{model_name}"] = (proba >= cfg.classification_threshold).astype(int)
    pred_df.to_csv(cfg.output_dir / "test_predictions.csv", index=False)

    print("\n=== Saving models and preprocessors ===")
    for model_name, model in fit_result.models.items():
        save_joblib(model, cfg.model_dir / f"{model_name}.joblib")
    save_joblib(fp.variance_selector, cfg.model_dir / "variance_selector.joblib")
    save_joblib(fp.feature_names, cfg.model_dir / "feature_names.joblib")

    print("\n=== Generating figures ===")
    generate_all_plots(
        y=y,
        y_test=y_test,
        X_test=X_test,
        probas=fit_result.probas,
        summary=summary,
        models_dict=fit_result.models,
        feature_names=fp.feature_names,
        figure_dir=cfg.figure_dir,
        target_name=cfg.target_name,
        threshold=cfg.classification_threshold,
        run_tsne=cfg.run_tsne,
        max_tsne_samples=cfg.max_tsne_samples,
        random_state=cfg.random_state,
        top_n_features=cfg.top_n_features,
    )

    print("\nDone.")
    print(f"Results saved to: {cfg.output_dir}")
    print(f"Figures saved to: {cfg.figure_dir}")
    print(f"Models saved to: {cfg.model_dir}")


if __name__ == "__main__":
    main()
