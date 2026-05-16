# Binary QSAR Bioactivity Classification using ECFP4, MACCS, Scaffold Split, and Ensemble Machine Learning

This repository contains a reproducible machine-learning pipeline for binary QSAR bioactivity classification using molecular fingerprints and scaffold-based evaluation.

The code was refactored from a research notebook into a professional GitHub-ready Python project. It supports:

- Binary conversion from 2-class, 3-class, or multi-class bioactivity labels
- ECFP4/Morgan fingerprints and MACCS keys
- Variance-threshold filtering for sparse ECFP bits
- Murcko scaffold train/test split
- Multiple ML models: Random Forest, Extra Trees, Logistic Regression, MLP, SVC-Tanimoto, KNN-Tanimoto
- Optional LightGBM, XGBoost, and CatBoost if installed
- Average ensemble blending
- ROC-AUC, PR-AUC, accuracy, precision, recall, specificity, sensitivity, F1, balanced accuracy, MCC
- Confusion matrices, ROC curves, PR curves, DET curves, calibration curves, enrichment curves, cumulative gains, t-SNE, and feature-importance plots
- Saved CSV outputs and trained models

## Repository structure

```text
.
├── data/
│   └── raw/                         # Place your CSV files here
├── figures/                         # Generated publication-quality plots
├── models/                          # Saved fitted models and preprocessors
├── results/                         # Metrics, predictions, and summary CSV files
├── scripts/
│   └── run_experiment.py            # Main entry point
├── src/
│   └── qsar_bioactivity/
│       ├── __init__.py
│       ├── config.py
│       ├── data.py
│       ├── features.py
│       ├── metrics.py
│       ├── models.py
│       ├── plots.py
│       ├── splits.py
│       └── utils.py
├── .gitignore
├── environment.yml
├── requirements.txt
└── README.md
```

## Installation

### Option 1: Conda environment, recommended for RDKit

```bash
conda env create -f environment.yml
conda activate qsar-bioactivity
```

### Option 2: pip environment

RDKit installation through pip can vary by system. Conda is recommended.

```bash
pip install -r requirements.txt
```

## Data format

Place your CSV file in `data/raw/`. The expected columns are:

```text
molecule_chembl_id, canonical_smiles, class, MW, LogP, NumHDonors, NumHAcceptors, pIC50
```

The pipeline automatically removes the intermediate class for 3-class datasets and maps the remaining classes to binary labels.

## Run experiment

Example for Matrix Metalloproteinase-2:

```bash
python scripts/run_experiment.py \
  --data data/raw/Matrix_metalloproteinase-2_04_bioactivity_data_3class_pIC50.csv \
  --target-name MMP2 \
  --output-dir results/mmp2 \
  --figure-dir figures/mmp2 \
  --model-dir models/mmp2
```

Example for Aromatase:

```bash
python scripts/run_experiment.py \
  --data data/raw/Aromatase_04_bioactivity_data_3class_pIC50.csv \
  --target-name Aromatase \
  --output-dir results/aromatase \
  --figure-dir figures/aromatase \
  --model-dir models/aromatase
```

## Important methodological notes

1. The test set is created by Murcko scaffold split rather than random split. This is more realistic for ligand-based QSAR because it evaluates generalization to unseen chemical scaffolds.
2. The intermediate bioactivity class is removed to create a strict binary active/inactive classification problem.
3. ECFP4 bits are variance-filtered using training-compatible preprocessing logic, and MACCS keys are retained.
4. Optional libraries are skipped gracefully if not installed.
5. Feature importance names correctly match the post-filtered ECFP4 feature matrix.

## Outputs

Each run saves:

- `metrics_summary.csv`
- `test_predictions.csv`
- `confusion_matrix_<model>.csv`
- publication-ready figures in PNG format
- fitted model objects and preprocessing objects as `.joblib`

## Citation note

If this repository supports a conference or journal paper, cite the dataset source, ChEMBL version, RDKit, scikit-learn, and any optional ML libraries used in the final manuscript.
