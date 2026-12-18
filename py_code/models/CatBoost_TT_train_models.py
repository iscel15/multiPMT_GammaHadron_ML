"""CatBoost training utilities for multiPMT muon tagging (4FF).

IC, TT1000, TT250 and TT125 use representation-specific preprocessing,
5 x 5 nested stratified CV and trapezoidal PR-AUC objective as the
current XGBoost and LightGBM benchmarks. No independent test data
are used. The station-level split is not shower-disjoint.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.metrics import auc, precision_recall_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from .XGBoost_TT_train_models import (
    get_dataset_path as _tt_dataset_path,
    preprocess as _tt_preprocess,
)

SUPPORTED_ADC = (None, 1000, 250, 125)
DEFAULT_PRODUCTION = "100160TeV_025deg_4FF_180R175h_Black"
DEFAULT_SELECTION = "13petrain_13petest_500ns"
EXPECTED_FEATURES = 93
EXPECTED_IC_FEATURES = 38
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 5
N_OPTUNA_TRIALS = 15


# ============================================================
# METRIC AND MODEL PIPELINE
# ============================================================

def representation(adc_mhz):
    return "IC" if adc_mhz is None else f"TT{adc_mhz}"


def compute_pr_auc(y_true, probabilities):
    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    return float(auc(recall, precision))


def get_dataset_path(adc_mhz=None, repo_root=None, production=DEFAULT_PRODUCTION,
                     selection=DEFAULT_SELECTION):
    """Resolve the existing combined IC or TT training Parquet."""
    if adc_mhz is not None:
        return _tt_dataset_path(adc_mhz, repo_root=repo_root,
                                production=production, selection=selection)
    root = Path(repo_root or Path.cwd()).resolve()
    root = next((p for p in (root, *root.parents) if (p / "dfs_feats").is_dir()), None)
    if root is None:
        raise FileNotFoundError("Repository root not found.")
    path = (root / "dfs_feats" / "HAWCSim_array" / "train" / "sm_bkg"
            / production / selection / "df_mPMT_NOADC_13bkg13smu_pe.parquet")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def preprocess(path, adc_mhz=None, min_st_dist=0, max_st_dist=700, pe_min=13):
    if adc_mhz is not None:
        return _tt_preprocess(path, min_st_dist=min_st_dist,
                              max_st_dist=max_st_dist, pe_min=pe_min)
    # Match the historical XGBoost IC preprocessing and preserve its feature order.
    df = pd.read_parquet(path) if not isinstance(path, pd.DataFrame) else path.copy()
    df = df.loc[df["T_C"].between(min_st_dist, max_st_dist)
                & (df["total_pe"] >= pe_min)].copy()
    y = df["IsThereMuon"]
    if df.empty or not y.isin([0, 1]).all() or y.nunique() != 2:
        raise ValueError("Expected both binary classes after IC station selection.")
    X = df.drop(columns=["IsThereMuon", "ch_0", "ch_ref", "ch_60", "ch_120",
                         "ch_180", "ch_240", "ch_300"], errors="ignore")
    forbidden = {"source_file", "station_index", "frac_mu", "Nom_En", "Nom_Th",
                 "Nom_X_C", "Nom_Y_C", "R_T", "X_T", "Y_T", "ch0",
                 "Reco_Energy", "Reco_XCore", "Reco_YCore", "Reco_Theta", "Reco_Phi"}
    if set(X.columns) & forbidden:
        raise ValueError(f"Unexpected auxiliary IC inputs: {sorted(set(X.columns) & forbidden)}")
    if not X.columns.is_unique or not all(pd.api.types.is_numeric_dtype(d) for d in X.dtypes):
        raise ValueError("IC model inputs must be unique numerical features.")
    if np.isinf(X.to_numpy(dtype=float)).any():
        raise ValueError("Infinite IC feature values.")
    return X, y.astype(int)


class CatBoostPipelineClassifier(CatBoostClassifier, ClassifierMixin, BaseEstimator):
    """Expose sklearn estimator tags and fitted-state checks to Pipeline."""

    def __sklearn_is_fitted__(self):
              return self.is_fitted()


def build_pipeline(params):
    imputer = SimpleImputer(strategy="most_frequent").set_output(
        transform="pandas"
    )
    return Pipeline([
        ("imputer", imputer),
        ("model", CatBoostPipelineClassifier(**params)),
    ])


# ============================================================
# OPTUNA OBJECTIVE
# ============================================================

def catboost(trial, X, y, seed, n_jobs=-1):
    # Use the outer-training class ratio for every inner fit.
    # Keep this ratio fixed in the selected final configuration.
    scale_pos_weight = float(np.sum(y == 0) / np.sum(y == 1))

    params = {
        "iterations": trial.suggest_int("iterations", 100, 1000),
        "depth": trial.suggest_int("depth", 3, 6),
        "learning_rate": trial.suggest_float(
            "learning_rate", 1e-4, 1e-1, log=True
        ),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "rsm": trial.suggest_float("rsm", 0.6, 1.0),
        "l2_leaf_reg": trial.suggest_float(
            "l2_leaf_reg", 1.0, 10.0, log=True
        ),
        "scale_pos_weight": scale_pos_weight,
        "bootstrap_type": "Bernoulli",
        "sampling_frequency": "PerTree",
        "grow_policy": "SymmetricTree",
        "loss_function": "Logloss",
        "eval_metric": "Logloss",
        "use_best_model": False,
        "random_seed": int(seed),
        "thread_count": int(n_jobs),
        "task_type": "CPU",
        "nan_mode": "Min",
        "allow_writing_files": False,
        "verbose": False,
    }

    cv = StratifiedKFold(
        n_splits=N_INNER_FOLDS, shuffle=True, random_state=seed
    )
    pr_aucs = []
    for tr, va in cv.split(X, y):
        pipe = build_pipeline(params)
        pipe.fit(X.iloc[tr], y.iloc[tr])
        probabilities = pipe.predict_proba(X.iloc[va])[:, 1]
        pr_aucs.append(compute_pr_auc(y.iloc[va], probabilities))

    trial.set_user_attr("model_params", params)
    return float(np.mean(pr_aucs))


def optuna_catboost(X, y, seed, n_trials=N_OPTUNA_TRIALS,
                    optuna_seed=None, n_jobs=-1):
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    kwargs = {"direction": "maximize"}
    if optuna_seed is not None:
        kwargs["sampler"] = optuna.samplers.TPESampler(seed=int(optuna_seed))
    study = optuna.create_study(**kwargs)
    study.optimize(
        lambda trial: catboost(trial, X, y, seed, n_jobs),
        n_trials=n_trials,
        n_jobs=1,
        show_progress_bar=True,
    )
    return dict(study.best_trial.user_attrs["model_params"])


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

def get_feature_importance(model, feature_names):
    estimator = model.named_steps["model"]
    if list(estimator.feature_names_) != list(feature_names):
        raise ValueError("Trained feature names differ from expected inputs.")
    values = np.asarray(
        estimator.get_feature_importance(type="PredictionValuesChange"),
        dtype=float,
    )
    if values.shape != (len(feature_names),) or not np.isfinite(values).all():
        raise ValueError("Invalid feature importance.")
    return pd.Series(values, index=feature_names,
                     name="PredictionValuesChange").sort_values(
                         ascending=False, kind="stable"
                     )


def plot_feature_importance(importance, figure_path, adc_mhz,
                            detector_configuration="4FF", top_n=20):
    import matplotlib
    import matplotlib.pyplot as plt

    if importance.sum() <= 0:
        raise ValueError("Total feature importance is zero.")
    selected = (importance / importance.sum())
    selected = selected[selected > 0].head(top_n)
    with matplotlib.rc_context({
        "text.usetex": False,
        "font.family": "DejaVu Serif",
        "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
    }):
        fig, ax = plt.subplots(figsize=(16, 9))
        ax.bar(selected.index, selected.values, color="black", alpha=0.10)
        ax.bar(selected.index, selected.values, facecolor="none",
               edgecolor="black", linewidth=1.5)
        ax.set_title(f"CatBoost {representation(adc_mhz)} | {detector_configuration}", fontsize=20)
        ax.set_ylabel("Normalized PredictionValuesChange", fontsize=24)
        ax.set_yscale("log")
        ax.tick_params(axis="x", labelrotation=90, labelsize=17)
        ax.tick_params(axis="y", labelsize=20)
        ax.grid(True, axis="y", alpha=0.2)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(Path(figure_path).with_suffix(f".{ext}"),
                        dpi=300, bbox_inches="tight")
        plt.show()
        plt.close(fig)


# ============================================================
# NESTED CROSS-VALIDATION AND FINAL TRAINING
# ============================================================

def train(
    path,
    model_save_path,
    feat_imp_save_path,
    adc_mhz=None,
    seed=15,
    plot_imp=False,
    min_st_dist=0,
    max_st_dist=700,
    pe_min=13,
    n_trials=N_OPTUNA_TRIALS,
    production=DEFAULT_PRODUCTION,
    selection=DEFAULT_SELECTION,
    detector_configuration="4FF",
    overwrite=False,
    optuna_seed=None,
    n_jobs=-1,
    expected_counts=None,
):
    adc_mhz = None if adc_mhz is None else int(adc_mhz)
    if adc_mhz not in SUPPORTED_ADC:
        raise ValueError(f"Unsupported ADC frequency: {adc_mhz}")
    if n_trials < 1:
        raise ValueError("n_trials must be positive.")
    if n_jobs != -1 and n_jobs < 1:
        raise ValueError("n_jobs must be -1 or a positive integer.")
    if min_st_dist > max_st_dist or pe_min < 0:
        raise ValueError("Invalid physical station cuts.")

    model_path = Path(model_save_path)
    importance_path = Path(feat_imp_save_path)
    metadata_path = model_path.with_name(f"{model_path.stem}_metadata.json")
    if model_path.suffix != ".joblib" or importance_path.suffix != ".txt":
        raise ValueError("Expected .joblib model and .txt importance paths.")
    output_paths = [model_path, metadata_path, importance_path]
    if plot_imp:
        output_paths.extend(importance_path.with_suffix(f".{ext}")
                            for ext in ("png", "pdf"))
    if len({p.resolve() for p in output_paths}) != len(output_paths):
        raise ValueError("Output paths must be distinct.")
    if not overwrite:
        existing = [str(p) for p in output_paths if p.exists()]
        if existing:
            raise FileExistsError("Output files already exist:\n" + "\n".join(existing))

    X, y = preprocess(path, adc_mhz=adc_mhz, min_st_dist=min_st_dist,
                      max_st_dist=max_st_dist, pe_min=pe_min)
    expected_features = EXPECTED_IC_FEATURES if adc_mhz is None else EXPECTED_FEATURES
    if X.shape[1] != expected_features:
        raise ValueError(f"Expected {expected_features} features, got {X.shape[1]}.")
    if X.isna().all(axis=0).any():
        raise ValueError("At least one feature is entirely missing.")

    counts = (len(X), int((y == 1).sum()), int((y == 0).sum()))
    if expected_counts is not None and counts != tuple(expected_counts):
        raise ValueError(f"Training population mismatch: {counts} != {expected_counts}")

    print("=" * 65)
    print(f"CATBOOST {representation(adc_mhz)} | TRAINING")
    print("=" * 65)
    print("Stations:", len(X))
    print("Features:", X.shape[1])
    print("Muon-positive:", int((y == 1).sum()))
    print("Muon-negative:", int((y == 0).sum()))
    print("Baseline PR-AUC:", f"{y.mean():.6f}")

    outer_cv = StratifiedKFold(
        n_splits=N_OUTER_FOLDS, shuffle=True, random_state=seed
    )
    fold_scores, fold_params = [], []
    for fold, (tr, va) in enumerate(outer_cv.split(X, y), start=1):
        print("\n" + "=" * 65)
        print(f"OUTER FOLD {fold}/{N_OUTER_FOLDS}")
        print("=" * 65)
        X_tr, y_tr = X.iloc[tr], y.iloc[tr]
        X_va, y_va = X.iloc[va], y.iloc[va]
        best_params = optuna_catboost(
            X_tr, y_tr, seed=seed, n_trials=n_trials,
            optuna_seed=optuna_seed, n_jobs=n_jobs,
        )
        pipe = build_pipeline(best_params)
        pipe.fit(X_tr, y_tr)
        score = compute_pr_auc(y_va, pipe.predict_proba(X_va)[:, 1])
        fold_scores.append(score)
        fold_params.append(best_params)
        print(f"Fold {fold} PR-AUC: {score:.6f}")

    best_idx = int(np.argmax(fold_scores))
    final_params = dict(fold_params[best_idx])
    print("\n" + "=" * 65)
    print("SELECTED CONFIGURATION")
    print("=" * 65)
    print("Best outer fold:", best_idx + 1)
    print("Validation PR-AUC:", f"{fold_scores[best_idx]:.6f}")
    print("Parameters:", final_params)

    final_pipe = build_pipeline(final_params)
    final_pipe.fit(X, y)
    estimator = final_pipe.named_steps["model"]
    actual_trees = int(estimator.tree_count_)
    importance = get_feature_importance(final_pipe, list(X.columns))
    metadata = {
        "model_type": "CatBoost IC tabular muon tagging" if adc_mhz is None else "CatBoost TT tabular muon tagging",
        "adc_mhz": adc_mhz,
        "detector_configuration": detector_configuration,
        "production": production,
        "selection": selection,
        "seed": int(seed),
        "optuna_seed": None if optuna_seed is None else int(optuna_seed),
        "train_stations": int(len(X)),
        "train_muon_stations": int((y == 1).sum()),
        "train_nonmuon_stations": int((y == 0).sum()),
        "n_features": int(X.shape[1]),
        "feature_names": list(X.columns),
        "include_TC": bool("T_C" in X.columns),
        "n_estimators": actual_trees,
        "best_params": final_params,
        "best_outer_fold": best_idx + 1,
        "outer_fold_pr_auc": fold_scores,
        "mean_outer_pr_auc": float(np.mean(fold_scores)),
        "std_outer_pr_auc": float(np.std(fold_scores, ddof=1)),
        "validation_pr_auc": float(fold_scores[best_idx]),
        "validation_baseline": float(y.mean()),
        "validation_metric": "trapezoidal PR-AUC",
        "validation_method": "StratifiedKFold",
        "selection_method": "best_outer_fold_pr_auc",
        "n_outer_folds": N_OUTER_FOLDS,
        "n_inner_folds": N_INNER_FOLDS,
        "n_optuna_trials_per_fold": int(n_trials),
        "n_optuna_trials_total": int(N_OUTER_FOLDS * n_trials),
        "min_st_dist": float(min_st_dist),
        "max_st_dist": float(max_st_dist),
        "pe_min": float(pe_min),
        "imputation": "most_frequent",
        "feature_importance": "PredictionValuesChange",
        "split_by_shower": False,
    }
    metadata_json = json.dumps(metadata, indent=4)

    # Write only after training and schema checks have succeeded.
    model_path.parent.mkdir(parents=True, exist_ok=True)
    importance_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipe, model_path)
    metadata_path.write_text(metadata_json + "\n", encoding="utf-8")
    with importance_path.open("w", encoding="utf-8") as file:
        for feature, value in importance.items():
            file.write(f"{feature} {value}\n")
    if plot_imp:
        plot_feature_importance(importance, importance_path, adc_mhz,
                                detector_configuration)

    print("\n" + "=" * 65)
    print(f"CATBOOST {representation(adc_mhz)} | TRAINING COMPLETED")
    print("=" * 65)
    for fold, score in enumerate(fold_scores, start=1):
        print(f"Fold {fold}: {score:.6f}")
    print("Selected fold:", best_idx + 1)
    print("Selected validation PR-AUC:", f"{fold_scores[best_idx]:.6f}")
    print("Mean PR-AUC:", f"{np.mean(fold_scores):.6f}")
    print("Standard deviation:", f"{np.std(fold_scores, ddof=1):.6f}")
    print("Final estimators:", actual_trees)
    print("Features:", X.shape[1])
    print("\nSaved model:", model_path)
    print("Saved metadata:", metadata_path)
    print("Saved importance:", importance_path)
    return {
        "model": final_pipe,
        "metadata": metadata,
        "fold_scores": fold_scores,
        "best_params": final_params,
        "importance": importance,
        "model_path": model_path,
        "metadata_path": metadata_path,
        "importance_path": importance_path,
    }
