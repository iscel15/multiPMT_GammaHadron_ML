
# ============================================================
# model_LightGBM_TT.py
#
# LightGBM utilities for TT tabular muon-tagging models.
#
# This module does not define a neural-network architecture.
# It standardizes:
#   - feature selection
#   - class imbalance handling
#   - Optuna parameter space
#   - metrics
#   - metadata construction
#
# The goal is to keep LightGBM comparable with the existing
# XGBoost TT baselines.
# ============================================================

import json
import numpy as np
import pandas as pd

from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, roc_auc_score


# ============================================================
# Feature selection
# ============================================================

def select_tt_tabular_features(df, label_col="IsThereMuon"):
    """
    Select safe numeric tabular features for TT models.

    Excludes:
      - label column
      - raw trace-like columns beginning with 'ch_'
      - non-numeric columns

    Parameters
    ----------
    df : pandas.DataFrame
        Input feature dataframe.

    label_col : str
        Name of the target column.

    Returns
    -------
    feature_cols : list[str]
        Selected tabular feature names.

    excluded_cols : dict
        Dictionary with excluded columns.
    """

    if label_col not in df.columns:
        raise ValueError(f"Missing label column: {label_col}")

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    trace_cols = [
        c for c in df.columns
        if c.startswith("ch_")
    ]

    feature_cols = [
        c for c in numeric_cols
        if c != label_col
        and c not in trace_cols
    ]

    excluded_cols = {
        "label_col": label_col,
        "trace_cols": trace_cols,
        "non_numeric_cols": [
            c for c in df.columns
            if c not in numeric_cols
        ],
    }

    return feature_cols, excluded_cols


def build_xy_from_dataframe(df, feature_cols, label_col="IsThereMuon"):
    """
    Build X, y arrays from a dataframe and a fixed feature list.
    """

    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns in dataframe: {missing[:20]}")

    if label_col not in df.columns:
        raise ValueError(f"Missing label column: {label_col}")

    X = df[feature_cols].values.astype(np.float32)
    y = df[label_col].values.astype(int)

    return X, y


# ============================================================
# Metrics
# ============================================================

def icdf_at_threshold(y_true, y_score, threshold=0.8, label=1):
    """
    Fraction of events of a given label with score >= threshold.
    """

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    mask = (y_true == label)

    if mask.sum() == 0:
        return np.nan

    return float(np.mean(y_score[mask] >= threshold))


def compute_station_metrics(y_true, y_score, threshold=0.8):
    """
    Compute PR-AUC, ROC-AUC and ICDF diagnostics.
    """

    metrics = {
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "baseline": float(np.mean(y_true)),
        "icdf_mu_at_0p8": icdf_at_threshold(
            y_true, y_score, threshold=threshold, label=1
        ),
        "icdf_nonmu_at_0p8": icdf_at_threshold(
            y_true, y_score, threshold=threshold, label=0
        ),
    }

    return metrics


# ============================================================
# Class imbalance
# ============================================================

def compute_scale_pos_weight(y, factor=1.0):
    """
    Compute scale_pos_weight = factor * N_negative / N_positive.
    """

    y = np.asarray(y)

    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))

    if n_pos == 0:
        raise ValueError("Cannot compute scale_pos_weight: no positive labels.")

    raw = n_neg / n_pos

    return {
        "n_pos": n_pos,
        "n_neg": n_neg,
        "raw_scale_pos_weight": float(raw),
        "scale_pos_weight_factor": float(factor),
        "scale_pos_weight": float(raw * factor),
    }


# ============================================================
# LightGBM parameter construction
# ============================================================

def make_lgbm_model(params, random_state=42, n_jobs=-1):
    """
    Build an LGBMClassifier with standardized defaults.
    """

    final_params = dict(params)

    final_params.setdefault("objective", "binary")
    final_params.setdefault("random_state", random_state)
    final_params.setdefault("n_jobs", n_jobs)
    final_params.setdefault("verbosity", -1)

    return LGBMClassifier(**final_params)


def suggest_lgbm_params(trial, raw_scale_pos_weight):
    """
    Optuna search space for LightGBM TT tabular models.

    The search space is intentionally similar in spirit to the
    XGBoost Optuna setup:
      - controlled tree depth/complexity
      - subsampling
      - column sampling
      - L1/L2 regularization
      - tunable positive-class weight
    """

    scale_pos_weight_factor = trial.suggest_float(
        "scale_pos_weight_factor",
        0.5,
        1.5
    )

    scale_pos_weight = raw_scale_pos_weight * scale_pos_weight_factor

    params = {
        "n_estimators": trial.suggest_int("n_estimators", 250, 1200),
        "learning_rate": trial.suggest_float(
            "learning_rate", 0.005, 0.08, log=True
        ),
        "num_leaves": trial.suggest_int("num_leaves", 16, 128),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 120),
        "subsample": trial.suggest_float("subsample", 0.60, 1.00),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.45, 1.00),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
        "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 5.0),
        "scale_pos_weight": scale_pos_weight,
    }

    return params


# ============================================================
# Metadata
# ============================================================

def make_feature_info(
    model_name,
    adc_mhz,
    feature_cols,
    excluded_cols,
    label_col="IsThereMuon",
    optuna_optimized=True,
):
    """
    Build feature metadata dictionary.
    """

    return {
        "model_name": model_name,
        "adc_mhz": int(adc_mhz),
        "feature_type": "tabular",
        "n_features": int(len(feature_cols)),
        "feature_cols": list(feature_cols),
        "excluded_cols": excluded_cols,
        "label_col": label_col,
        "optuna_optimized": bool(optuna_optimized),
    }


def make_training_metadata(
    model_name,
    adc_mhz,
    y,
    feature_cols,
    scale_info,
    best_trial,
    n_trials,
    final_params,
):
    """
    Build one-row metadata dictionary for the trained LightGBM model.
    """

    y = np.asarray(y)

    metadata = {
        "model_name": model_name,
        "adc_mhz": int(adc_mhz),
        "n_train": int(len(y)),
        "n_positive_train": int(np.sum(y == 1)),
        "n_negative_train": int(np.sum(y == 0)),
        "n_features": int(len(feature_cols)),
        "raw_scale_pos_weight_full": float(scale_info["raw_scale_pos_weight"]),
        "scale_pos_weight_factor": float(scale_info["scale_pos_weight_factor"]),
        "scale_pos_weight_full": float(scale_info["scale_pos_weight"]),
        "best_trial": int(best_trial.number),
        "best_val_pr_auc": float(best_trial.user_attrs["val_pr_auc"]),
        "best_val_roc_auc": float(best_trial.user_attrs["val_roc_auc"]),
        "best_val_icdf_mu_08": float(best_trial.user_attrs["val_icdf_mu_08"]),
        "best_val_icdf_nonmu_08": float(best_trial.user_attrs["val_icdf_nonmu_08"]),
        "best_iteration": int(best_trial.user_attrs["best_iteration"]),
        "n_trials": int(n_trials),
        "lgbm_params": json.dumps(final_params),
    }

    return metadata
