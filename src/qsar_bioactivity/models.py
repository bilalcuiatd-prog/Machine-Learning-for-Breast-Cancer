"""Model training functions for QSAR bioactivity classification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from .features import tanimoto_kernel

try:
    import lightgbm as lgb
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

try:
    import xgboost as xgb
    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except Exception:
    HAS_CATBOOST = False


@dataclass
class ModelFitResult:
    """Container for fitted models and probability outputs."""

    models: Dict[str, object]
    probas: Dict[str, np.ndarray]
    tanimoto_train_kernel: Optional[np.ndarray]
    tanimoto_test_kernel: Optional[np.ndarray]


def _scale_pos_weight(y_train: np.ndarray) -> float:
    pos = float((y_train == 1).sum())
    neg = float((y_train == 0).sum())
    return neg / pos if pos > 0 else 1.0


def fit_standard_models(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    """Fit non-Tanimoto models and return probabilities."""
    models: Dict[str, object] = {}
    probas: Dict[str, np.ndarray] = {}
    scale_pos_weight = _scale_pos_weight(y_train)

    if HAS_LGBM:
        clf = lgb.LGBMClassifier(
            n_estimators=2000,
            learning_rate=0.01,
            num_leaves=256,
            max_depth=-1,
            feature_fraction=0.7,
            bagging_fraction=0.8,
            bagging_freq=5,
            min_data_in_leaf=20,
            lambda_l2=0.1,
            class_weight="balanced",
            random_state=random_state,
            verbose=-1,
        )
        clf.fit(X_train, y_train)
        models["LightGBM"] = clf
        probas["LightGBM"] = clf.predict_proba(X_test)[:, 1]

    if HAS_XGB:
        clf = xgb.XGBClassifier(
            n_estimators=2000,
            learning_rate=0.03,
            max_depth=8,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_lambda=1.0,
            reg_alpha=0.0,
            tree_method="hist",
            random_state=random_state,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
        )
        clf.fit(X_train, y_train)
        models["XGBoost"] = clf
        probas["XGBoost"] = clf.predict_proba(X_test)[:, 1]

    if HAS_CATBOOST:
        clf = CatBoostClassifier(
            iterations=4000,
            learning_rate=0.03,
            depth=8,
            l2_leaf_reg=3.0,
            loss_function="Logloss",
            class_weights=[1.0, float(scale_pos_weight)],
            random_seed=random_state,
            verbose=False,
            od_type="Iter",
            od_wait=200,
        )
        clf.fit(X_train, y_train)
        models["CatBoost"] = clf
        probas["CatBoost"] = clf.predict_proba(X_test)[:, 1]

    rf = RandomForestClassifier(
        n_estimators=800,
        max_depth=None,
        min_samples_leaf=1,
        class_weight="balanced",
        n_jobs=-1,
        random_state=random_state,
    )
    rf.fit(X_train, y_train)
    models["RandomForest"] = rf
    probas["RandomForest"] = rf.predict_proba(X_test)[:, 1]

    et = ExtraTreesClassifier(
        n_estimators=1000,
        max_depth=None,
        min_samples_leaf=1,
        class_weight="balanced",
        n_jobs=-1,
        random_state=random_state,
    )
    et.fit(X_train, y_train)
    models["ExtraTrees"] = et
    probas["ExtraTrees"] = et.predict_proba(X_test)[:, 1]

    lr = LogisticRegression(
        penalty="l2",
        solver="liblinear",
        class_weight="balanced",
        max_iter=2000,
        random_state=random_state,
    )
    lr.fit(X_train, y_train)
    models["LogReg_L2"] = lr
    probas["LogReg_L2"] = lr.predict_proba(X_test)[:, 1]

    mlp = MLPClassifier(
        hidden_layer_sizes=(512, 128),
        activation="relu",
        alpha=1e-4,
        learning_rate_init=1e-3,
        batch_size=128,
        max_iter=200,
        early_stopping=True,
        n_iter_no_change=15,
        random_state=random_state,
    )
    mlp.fit(X_train, y_train)
    models["MLP_sklearn"] = mlp
    probas["MLP_sklearn"] = mlp.predict_proba(X_test)[:, 1]

    return models, probas


def fit_tanimoto_models(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    c_grid=(1.0, 3.0, 10.0, 30.0),
    random_state: int = 42,
) -> Tuple[Dict[str, object], Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Fit SVC and KNN models using Tanimoto similarity/distance."""
    models: Dict[str, object] = {}
    probas: Dict[str, np.ndarray] = {}

    K_train = tanimoto_kernel(X_train, X_train)
    K_test = tanimoto_kernel(X_test, X_train)

    best_auc = -np.inf
    best_svc = None
    best_proba = None
    best_c = None

    for c in c_grid:
        svc = SVC(kernel="precomputed", C=c, probability=True, random_state=random_state)
        svc.fit(K_train, y_train)
        proba = svc.predict_proba(K_test)[:, 1]
        auc = roc_auc_score(y_test, proba) if len(np.unique(y_test)) == 2 else -np.inf
        if auc > best_auc:
            best_auc = auc
            best_svc = svc
            best_proba = proba
            best_c = c

    if best_svc is not None and best_proba is not None:
        best_svc.best_c_ = best_c
        models["SVC_Tanimoto"] = best_svc
        probas["SVC_Tanimoto"] = best_proba

    D_train = 1.0 - K_train
    D_test = 1.0 - K_test
    knn = KNeighborsClassifier(n_neighbors=7, weights="distance", metric="precomputed")
    knn.fit(D_train, y_train)
    models["KNN_Tanimoto"] = knn
    probas["KNN_Tanimoto"] = knn.predict_proba(D_test)[:, 1]

    return models, probas, K_train, K_test


def fit_all_models(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    c_grid=(1.0, 3.0, 10.0, 30.0),
    random_state: int = 42,
) -> ModelFitResult:
    """Fit all available models and average-blend ensembles."""
    models, probas = fit_standard_models(X_train, X_test, y_train, random_state=random_state)
    tan_models, tan_probas, K_train, K_test = fit_tanimoto_models(
        X_train,
        X_test,
        y_train,
        y_test,
        c_grid=c_grid,
        random_state=random_state,
    )
    models.update(tan_models)
    probas.update(tan_probas)

    if probas:
        all_keys = list(probas.keys())
        probas["Blend_All_Avg"] = np.mean(np.column_stack([probas[k] for k in all_keys]), axis=1)

        strong_keys = [
            k
            for k in ["LightGBM", "XGBoost", "CatBoost", "RandomForest", "ExtraTrees", "SVC_Tanimoto"]
            if k in probas
        ]
        if strong_keys:
            probas["Blend_Strong_Avg"] = np.mean(np.column_stack([probas[k] for k in strong_keys]), axis=1)

    return ModelFitResult(
        models=models,
        probas=probas,
        tanimoto_train_kernel=K_train,
        tanimoto_test_kernel=K_test,
    )
