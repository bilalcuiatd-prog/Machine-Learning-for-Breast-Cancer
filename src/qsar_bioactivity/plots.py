"""Publication-quality plotting utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.manifold import TSNE
from sklearn.metrics import (
    DetCurveDisplay,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

try:
    import seaborn as sns
    HAS_SEABORN = True
except Exception:
    HAS_SEABORN = False

from .utils import ensure_dir


def _set_style() -> None:
    if HAS_SEABORN:
        sns.set_context("talk")
        sns.set_style("whitegrid")


def _savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def top_models(summary: pd.DataFrame, probas: Dict[str, np.ndarray], n: int = 5) -> List[str]:
    """Return top models by ROC-AUC that also have probability predictions."""
    common = [m for m in summary.index if m in probas]
    return common[: min(n, len(common))]


def plot_class_distribution(y: np.ndarray, figure_dir: Path, target_name: str) -> None:
    """Plot binary class distribution."""
    _set_style()
    counts = pd.Series(y).value_counts().sort_index()
    plt.figure(figsize=(6, 4))
    if HAS_SEABORN:
        ax = sns.barplot(x=counts.index.astype(str), y=counts.values)
    else:
        ax = plt.gca()
        ax.bar(counts.index.astype(str), counts.values)
    for i, v in enumerate(counts.values):
        ax.text(i, v + max(counts.values) * 0.01, str(v), ha="center", fontweight="bold")
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.title(f"Class Distribution — {target_name}")
    _savefig(Path(figure_dir) / "class_distribution.png")


def plot_metric_bars(summary: pd.DataFrame, figure_dir: Path) -> None:
    """Plot grouped bar chart of major metrics."""
    _set_style()
    metric_cols = [c for c in ["roc_auc", "pr_auc", "accuracy", "f1", "sensitivity", "specificity"] if c in summary.columns]
    df = summary[metric_cols].reset_index().rename(columns={"index": "model"})
    long_df = df.melt(id_vars="model", var_name="metric", value_name="score")
    plt.figure(figsize=(12, 6))
    if HAS_SEABORN:
        sns.barplot(data=long_df, x="model", y="score", hue="metric")
    else:
        for metric in metric_cols:
            plt.plot(df["model"], df[metric], marker="o", label=metric)
    plt.ylim(0, 1.02)
    plt.xlabel("Model")
    plt.ylabel("Score")
    plt.title("Model Performance on Test Set")
    plt.xticks(rotation=35, ha="right")
    plt.legend(title="Metric", bbox_to_anchor=(1.02, 1), loc="upper left")
    _savefig(Path(figure_dir) / "model_performance_bar.png")


def plot_roc_curves(y_test: np.ndarray, probas: Dict[str, np.ndarray], models: List[str], figure_dir: Path) -> None:
    """Plot ROC curves."""
    _set_style()
    plt.figure(figsize=(7, 6))
    for name in models:
        p = probas[name]
        fpr, tpr, _ = roc_curve(y_test, p)
        auc_val = roc_auc_score(y_test, p)
        plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc_val:.3f})")
    plt.plot([0, 1], [0, 1], "--", lw=1, label="Chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves — Test Set")
    plt.legend(loc="lower right", fontsize=9)
    _savefig(Path(figure_dir) / "roc_curves.png")


def plot_pr_curves(y_test: np.ndarray, probas: Dict[str, np.ndarray], models: List[str], figure_dir: Path) -> None:
    """Plot precision-recall curves."""
    _set_style()
    pos_rate = float((y_test == 1).mean())
    plt.figure(figsize=(7, 6))
    for name in models:
        p = probas[name]
        precision, recall, _ = precision_recall_curve(y_test, p)
        ap_val = average_precision_score(y_test, p)
        plt.plot(recall, precision, lw=2, label=f"{name} (AP={ap_val:.3f})")
    plt.hlines(pos_rate, 0, 1, linestyles="--", label=f"Baseline={pos_rate:.2f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision–Recall Curves — Test Set")
    plt.legend(loc="lower left", fontsize=9)
    _savefig(Path(figure_dir) / "pr_curves.png")


def plot_det_curves(y_test: np.ndarray, probas: Dict[str, np.ndarray], models: List[str], figure_dir: Path) -> None:
    """Plot DET curves."""
    _set_style()
    fig, ax = plt.subplots(figsize=(7, 6))
    for name in models:
        DetCurveDisplay.from_predictions(y_test, probas[name], name=name, ax=ax)
    plt.title("DET Curves — Test Set")
    _savefig(Path(figure_dir) / "det_curves.png")


def plot_calibration(y_test: np.ndarray, probas: Dict[str, np.ndarray], models: List[str], figure_dir: Path) -> None:
    """Plot calibration curves for top models."""
    _set_style()
    plt.figure(figsize=(7, 6))
    for name in models[:3]:
        p = probas[name]
        prob_true, prob_pred = calibration_curve(y_test, p, n_bins=10, strategy="quantile")
        brier = brier_score_loss(y_test, p)
        plt.plot(prob_pred, prob_true, marker="o", lw=2, label=f"{name} (Brier={brier:.3f})")
    plt.plot([0, 1], [0, 1], "--", lw=1)
    plt.xlabel("Predicted probability")
    plt.ylabel("Observed frequency")
    plt.title("Calibration Plot")
    plt.legend(loc="upper left", fontsize=9)
    _savefig(Path(figure_dir) / "calibration.png")


def plot_confusion_matrices(
    y_test: np.ndarray,
    probas: Dict[str, np.ndarray],
    models: List[str],
    figure_dir: Path,
    threshold: float = 0.5,
) -> None:
    """Plot normalized confusion matrices for top models."""
    _set_style()
    selected = models[:3]
    n = len(selected)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5))
    axes = np.array(axes).reshape(-1)
    for ax, name in zip(axes, selected):
        pred = (probas[name] >= threshold).astype(int)
        cm = confusion_matrix(y_test, pred, labels=[0, 1], normalize="true")
        im = ax.imshow(cm, vmin=0, vmax=1)
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", color="black")
    _savefig(Path(figure_dir) / "confusion_matrices.png")


def plot_score_distribution(y_test: np.ndarray, probas: Dict[str, np.ndarray], best_model: str, figure_dir: Path) -> None:
    """Plot predicted score distribution by class for best model."""
    _set_style()
    p = probas[best_model]
    plt.figure(figsize=(7, 5))
    if HAS_SEABORN:
        df = pd.DataFrame({"score": p, "class": y_test})
        sns.violinplot(x="class", y="score", data=df, inner="box", cut=0)
    else:
        plt.hist(p[y_test == 0], bins=20, alpha=0.6, label="Class 0")
        plt.hist(p[y_test == 1], bins=20, alpha=0.6, label="Class 1")
        plt.legend()
    plt.xlabel("Class")
    plt.ylabel("Predicted probability")
    plt.title(f"Score Distribution — {best_model}")
    _savefig(Path(figure_dir) / "score_distribution_best.png")


def plot_enrichment_curves(y_test: np.ndarray, probas: Dict[str, np.ndarray], models: List[str], figure_dir: Path) -> None:
    """Plot enrichment curves."""
    _set_style()
    plt.figure(figsize=(7, 6))
    total_pos = max(int(y_test.sum()), 1)
    for name in models:
        idx = np.argsort(-probas[name])
        y_sorted = y_test[idx]
        cum_pos = np.cumsum(y_sorted)
        frac_screened = np.arange(1, len(y_test) + 1) / len(y_test)
        frac_found = cum_pos / total_pos
        plt.plot(frac_screened, frac_found, lw=2, label=name)
    plt.plot([0, 1], [0, 1], "--", lw=1)
    plt.xlabel("Fraction screened")
    plt.ylabel("Fraction of actives found")
    plt.title("Enrichment Curves")
    plt.legend(loc="lower right", fontsize=9)
    _savefig(Path(figure_dir) / "enrichment_curves.png")


def plot_cumulative_gains(y_test: np.ndarray, probas: Dict[str, np.ndarray], best_model: str, figure_dir: Path) -> None:
    """Plot cumulative gains curve for best model."""
    _set_style()
    df = pd.DataFrame({"y": y_test, "p": probas[best_model]}).sort_values("p", ascending=False).reset_index(drop=True)
    total_pos = max(float(df["y"].sum()), 1.0)
    df["cum_pos"] = df["y"].cumsum()
    df["perc_samples"] = (np.arange(len(df)) + 1) * 100.0 / len(df)
    df["perc_pos_found"] = 100.0 * df["cum_pos"] / total_pos
    plt.figure(figsize=(7, 6))
    plt.plot(df["perc_samples"], df["perc_pos_found"], lw=2, label=best_model)
    plt.plot([0, 100], [0, 100], "--", lw=1)
    plt.xlabel("% of samples screened")
    plt.ylabel("% of actives found")
    plt.title("Cumulative Gains — Best Model")
    plt.legend()
    _savefig(Path(figure_dir) / "cumulative_gains_best.png")


def plot_tsne(
    X_test: np.ndarray,
    y_test: np.ndarray,
    probas: Dict[str, np.ndarray],
    best_model: str,
    figure_dir: Path,
    max_samples: int = 2000,
    random_state: int = 42,
) -> None:
    """Plot t-SNE by class and predicted probability."""
    _set_style()
    if len(X_test) < 5:
        return
    rng = np.random.RandomState(random_state)
    idx = np.arange(len(X_test))
    if len(idx) > max_samples:
        idx = rng.choice(idx, size=max_samples, replace=False)

    perplexity = min(30, max(2, len(idx) // 5))
    tsne = TSNE(n_components=2, perplexity=perplexity, learning_rate="auto", init="pca", random_state=random_state)
    Z = tsne.fit_transform(X_test[idx])

    plt.figure(figsize=(7, 6))
    plt.scatter(Z[:, 0], Z[:, 1], c=y_test[idx], s=12, alpha=0.9)
    plt.title("t-SNE of Test Fingerprints — Class")
    plt.xticks([])
    plt.yticks([])
    _savefig(Path(figure_dir) / "tsne_by_class.png")

    plt.figure(figsize=(7, 6))
    sc = plt.scatter(Z[:, 0], Z[:, 1], c=probas[best_model][idx], s=12, alpha=0.9)
    cbar = plt.colorbar(sc)
    cbar.set_label("Predicted probability")
    plt.title(f"t-SNE of Test Fingerprints — {best_model}")
    plt.xticks([])
    plt.yticks([])
    _savefig(Path(figure_dir) / "tsne_by_score.png")


def plot_feature_importance(
    model,
    feature_names: List[str],
    model_name: str,
    figure_dir: Path,
    top_n: int = 20,
) -> None:
    """Plot feature importances or absolute coefficients when available."""
    _set_style()
    importances = None
    label = "Importance"

    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_)
    elif hasattr(model, "coef_"):
        importances = np.abs(np.asarray(model.coef_).ravel())
        label = "|Coefficient|"

    if importances is None or len(importances) != len(feature_names):
        return

    idx = np.argsort(importances)[::-1][:top_n]
    names = np.asarray(feature_names)[idx]
    vals = importances[idx]

    plt.figure(figsize=(8, 6))
    if HAS_SEABORN:
        sns.barplot(x=vals, y=names)
    else:
        plt.barh(range(len(vals)), vals)
        plt.yticks(range(len(vals)), names)
    plt.xlabel(label)
    plt.ylabel("Feature")
    plt.title(f"Top {top_n} Features — {model_name}")
    _savefig(Path(figure_dir) / f"feature_importance_{model_name}.png")


def generate_all_plots(
    y: np.ndarray,
    y_test: np.ndarray,
    X_test: np.ndarray,
    probas: Dict[str, np.ndarray],
    summary: pd.DataFrame,
    models_dict: Dict[str, object],
    feature_names: List[str],
    figure_dir: Path,
    target_name: str,
    threshold: float = 0.5,
    run_tsne: bool = True,
    max_tsne_samples: int = 2000,
    random_state: int = 42,
    top_n_features: int = 20,
) -> None:
    """Generate all available plots."""
    figure_dir = ensure_dir(figure_dir)
    selected_models = top_models(summary, probas, n=5)
    if not selected_models:
        return

    best_model = selected_models[0]
    plot_class_distribution(y, figure_dir, target_name)
    plot_metric_bars(summary, figure_dir)
    plot_roc_curves(y_test, probas, selected_models, figure_dir)
    plot_pr_curves(y_test, probas, selected_models, figure_dir)
    plot_det_curves(y_test, probas, selected_models, figure_dir)
    plot_calibration(y_test, probas, selected_models, figure_dir)
    plot_confusion_matrices(y_test, probas, selected_models, figure_dir, threshold=threshold)
    plot_score_distribution(y_test, probas, best_model, figure_dir)
    plot_enrichment_curves(y_test, probas, selected_models, figure_dir)
    plot_cumulative_gains(y_test, probas, best_model, figure_dir)

    if run_tsne:
        try:
            plot_tsne(X_test, y_test, probas, best_model, figure_dir, max_samples=max_tsne_samples, random_state=random_state)
        except Exception as exc:
            print(f"t-SNE skipped: {exc}")

    for name, model in models_dict.items():
        try:
            plot_feature_importance(model, feature_names, name, figure_dir, top_n=top_n_features)
        except Exception as exc:
            print(f"Feature importance skipped for {name}: {exc}")
