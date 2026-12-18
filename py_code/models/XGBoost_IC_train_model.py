
# ============================================================
# XGBoost_IC_train_model.py
#
# XGBoost IC / NOADC baseline

#
# Preserved:
#   - Station distance and PE cuts
#   - StratifiedKFold (5 outer / 5 inner folds)
#   - Original XGBoost hyperparameter space
#   - Most-frequent imputation
#   - Trapezoidal PR-AUC objective
#   - Final fit on all selected training stations
#
# Added:
#   - Configurable Optuna trials
#   - Optional deterministic Optuna sampler
#   - Consistent model/figure naming
#   - Feature importance PNG and TXT
#   - Training metadata JSON
# ============================================================

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import optuna

from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import precision_recall_curve, auc
from xgboost import XGBClassifier


# ============================================================
# 1. Data preprocessing
# ============================================================

def preprocess(
    path: str,
    traces=False,
    min_st_dist: float = 0,
    max_st_dist: float = 600,
    pe_min: float = 1
):

    df = pd.read_parquet(path)

    df = df[
        (df["T_C"] >= min_st_dist)
        & (df["T_C"] <= max_st_dist)
        & (df["total_pe"] >= pe_min)
    ].copy()

    if df.empty:
        raise ValueError("No stations remain after selection.")

    if not traces:

        X = df.drop(
            columns=[
                "IsThereMuon",
                "ch_0", "ch_ref", "ch_60",
                "ch_120", "ch_180",
                "ch_240", "ch_300"
            ],
            errors="ignore"
        )

    else:
        X = df.drop(columns=["IsThereMuon"])

    y = df["IsThereMuon"].astype(int)

    if y.nunique() != 2:
        raise ValueError(
            "Both SM and BKG populations are required."
        )

    return X, y


# ============================================================
# 2. PR-AUC baseline
# ============================================================

def get_prauc_baseline(
    path: str,
    min_st_dist=None,
    max_st_dist=None,
    pe_min=None
):

    df = pd.read_parquet(
        path,
        columns=["IsThereMuon", "T_C", "total_pe"]
    )

    if min_st_dist is not None:
        df = df[df["T_C"] >= min_st_dist]

    if max_st_dist is not None:
        df = df[df["T_C"] <= max_st_dist]

    if pe_min is not None:
        df = df[df["total_pe"] >= pe_min]

    if df.empty:
        raise ValueError("Empty dataset after selection.")

    n_mu = int((df["IsThereMuon"] == 1).sum())
    n_bkg = int((df["IsThereMuon"] == 0).sum())

    print("Number of muon events =", n_mu)
    print("Number of non-muon events =", n_bkg)

    return float(df["IsThereMuon"].mean())


# ============================================================
# 3. XGBoost Optuna objective
# ============================================================

def xgb(trial, X, y, seed):

    scale_pos_weight = (
        np.sum(y == 0) / np.sum(y == 1)
    )

    params = {
        "n_estimators": trial.suggest_int(
            "n_estimators", 100, 1000
        ),
        "max_depth": trial.suggest_int(
            "max_depth", 3, 6
        ),
        "learning_rate": trial.suggest_float(
            "learning_rate", 1e-4, 1e-1, log=True
        ),
        "subsample": trial.suggest_float(
            "subsample", 0.6, 1.0
        ),
        "colsample_bytree": trial.suggest_float(
            "colsample_bytree", 0.6, 1.0
        ),
        "min_child_weight": trial.suggest_int(
            "min_child_weight", 2, 3
        ),
        "scale_pos_weight": scale_pos_weight,
        "eval_metric": "aucpr",
        "random_state": seed
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=seed
    )

    pr_aucs = []

    for tr, va in cv.split(X, y):

        pipe = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "model",
                XGBClassifier(**params)
            )
        ])

        pipe.fit(
            X.iloc[tr],
            y.iloc[tr]
        )

        probabilities = pipe.predict_proba(
            X.iloc[va]
        )[:, 1]

        precision, recall, _ = precision_recall_curve(
            y.iloc[va],
            probabilities
        )

        pr_aucs.append(
            auc(recall, precision)
        )

    return float(np.mean(pr_aucs))


# ============================================================
# 4. Optuna optimization
# ============================================================

def optuna_xgb(
    X,
    y,
    seed,
    n_trials=15,
    optuna_seed=None
):

    optuna.logging.set_verbosity(
        optuna.logging.ERROR
    )

    if n_trials < 1:
        raise ValueError("n_trials must be >= 1.")

    # None reproduces the original unseeded Optuna behavior.
    # An integer enables deterministic parameter sampling.
    if optuna_seed is None:

        study = optuna.create_study(
            direction="maximize"
        )

    else:

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(
                seed=optuna_seed
            )
        )

    study.optimize(
        lambda trial: xgb(
            trial, X, y, seed
        ),
        n_trials=n_trials,
        show_progress_bar=True
    )

    best_params = study.best_params.copy()

    best_params.update({
        "scale_pos_weight": float(
            np.sum(y == 0) / np.sum(y == 1)
        ),
        "eval_metric": "aucpr",
        "random_state": seed
    })

    return best_params


# ============================================================
# 5. Feature importance
# ============================================================

def get_feature_importance(pipe, original_columns):

    booster = pipe.named_steps["model"].get_booster()

    importance = booster.get_score(
        importance_type="gain"
    )

    # Feature names after the original imputer.
    imputed_columns = list(
        pipe.named_steps["imputer"].get_feature_names_out(
            original_columns
        )
    )

    mapped_importance = {}

    for key, value in importance.items():

        if key in imputed_columns:
            feature_name = key

        elif key.startswith("f") and key[1:].isdigit():

            index = int(key[1:])

            if index >= len(imputed_columns):
                raise ValueError(
                    f"Invalid XGBoost feature index: {key}"
                )

            feature_name = imputed_columns[index]

        else:
            raise ValueError(
                f"Unknown XGBoost feature name: {key}"
            )

        mapped_importance[feature_name] = float(value)

    return pd.Series(
        mapped_importance,
        dtype=float
    ).sort_values(ascending=False)


# ============================================================
# 6. Feature importance plot
# ============================================================

def plot_feature_importance(
    importance,
    figure_path,
    model_label,
    min_st_dist,
    max_st_dist,
    pe_min,
    top_n=20,
    show=True
):

    top = importance.head(top_n)

    # Project-level Matplotlib style.
    style_path = (
        Path(__file__).resolve().parents[2]
        / "plots.mplstyle"
    )

    style = (
        str(style_path)
        if style_path.is_file()
        else "default"
    )

    with plt.style.context(style):

        with plt.rc_context({"text.usetex": False}):

            fig, ax = plt.subplots(
                figsize=(10, 7)
            )

            ax.barh(
                top.index,
                top.values,
                color="lightgray",
                edgecolor="black",
                linewidth=0.8
            )

            ax.invert_yaxis()

            ax.set_title(
                model_label,
                fontsize=18
            )

            ax.set_xlabel(
                "XGBoost Gain",
                fontsize=15
            )

            ax.set_ylabel("")

            ax.text(
                0.98, 0.02,
                (
                    f"PE >= {pe_min:g} | "
                    f"{min_st_dist:g} <= T_C <= "
                    f"{max_st_dist:g} m"
                ),
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=10
            )

            ax.grid(
                axis="x",
                alpha=0.18
            )

            fig.tight_layout()

            figure_path = Path(figure_path)

            figure_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            fig.savefig(
                figure_path,
                dpi=300,
                bbox_inches="tight"
            )

            if show:
                plt.show()

            plt.close(fig)

    print("Feature importance figure:", figure_path)


# ============================================================
# 7. Model training
# ============================================================

def train(
    path: str,
    model_save_path: str,
    feat_imp_save_path: str,
    seed: int = 15,
    plot_imp=True,
    min_st_dist: float = 0,
    pe_min: float = 1,
    max_st_dist: float = 600,
    n_trials: int = 15,
    optuna_seed=None,
    top_n_features: int = 20
):

    # --------------------------------------------------------
    # Paths
    # --------------------------------------------------------

    model_save_path = Path(model_save_path)
    feat_imp_save_path = Path(feat_imp_save_path)

    model_save_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    feat_imp_save_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Keep filename convention.
    figure_save_path = feat_imp_save_path.with_suffix(
        ".png"
    )

    metadata_save_path = model_save_path.with_name(
        model_save_path.stem + "_metadata.json"
    )

    dataset_label = model_save_path.stem.removeprefix(
        "model_"
    )

    detector = (
        "4FF"
        if "4FF" in dataset_label
        else "unspecified"
    )

    model_label = (
        "XGBoost IC | NOADC | "
        + detector
    )

    # --------------------------------------------------------
    # Data
    # --------------------------------------------------------

    X, y = preprocess(
        path,
        min_st_dist=min_st_dist,
        max_st_dist=max_st_dist,
        pe_min=pe_min
    )

    n_positive = int((y == 1).sum())
    n_negative = int((y == 0).sum())

    print("\n" + "=" * 70)
    print(model_label)
    print("=" * 70)

    print("Stations:", len(y))
    print("SM:", n_positive)
    print("BKG:", n_negative)
    print("Features:", X.shape[1])
    print("Distance:", min_st_dist, "-", max_st_dist, "m")
    print("PE threshold:", pe_min)
    print("Optuna trials per outer fold:", n_trials)

    # --------------------------------------------------------
    # Outer cross-validation
    # --------------------------------------------------------

    outer_cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=seed
    )

    fold_scores = []
    fold_params = []

    for fold, (tr, va) in enumerate(
        outer_cv.split(X, y),
        start=1
    ):

        X_tr = X.iloc[tr]
        X_va = X.iloc[va]

        y_tr = y.iloc[tr]
        y_va = y.iloc[va]

        print(
            f"\nOuter fold {fold}/5"
        )

        # Preserve original optimization structure.
        best_params = optuna_xgb(
            X_tr,
            y_tr,
            seed=seed,
            n_trials=n_trials,
            optuna_seed=(
                None
                if optuna_seed is None
                else optuna_seed + fold - 1
            )
        )

        pipe = Pipeline([
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "model",
                XGBClassifier(**best_params)
            )
        ])

        pipe.fit(X_tr, y_tr)

        probabilities = pipe.predict_proba(
            X_va
        )[:, 1]

        precision, recall, _ = precision_recall_curve(
            y_va,
            probabilities
        )

        score = float(
            auc(recall, precision)
        )

        fold_scores.append(score)
        fold_params.append(best_params)

        print(
            f"Outer-fold PR-AUC: {score:.6f}"
        )

    # --------------------------------------------------------
    # Original Vince model-selection rule
    # --------------------------------------------------------

    best_idx = int(
        np.argmax(fold_scores)
    )

    final_params = fold_params[best_idx]

    print("\n" + "=" * 70)
    print("CROSS-VALIDATION RESULTS")
    print("=" * 70)

    for i, score in enumerate(
        fold_scores,
        start=1
    ):
        print(
            f"Fold {i}: {score:.6f}"
        )

    print("Selected fold:", best_idx + 1)
    print(
        "Mean outer PR-AUC:",
        f"{np.mean(fold_scores):.6f}"
    )

    # --------------------------------------------------------
    # Final model: all selected training stations
    # --------------------------------------------------------

    final_pipe = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),
        (
            "model",
            XGBClassifier(**final_params)
        )
    ])

    final_pipe.fit(X, y)

    joblib.dump(
        final_pipe,
        model_save_path
    )

    # --------------------------------------------------------
    # Feature importance (gain)
    # --------------------------------------------------------

    importance = get_feature_importance(
        final_pipe,
        X.columns
    )

    with open(
        feat_imp_save_path,
        "w",
        encoding="utf-8"
    ) as file:

        for feature, value in importance.items():

            file.write(
                f"{feature} {value}\n"
            )

    # Save the figure even if plot_imp=False.
    plot_feature_importance(
        importance=importance,
        figure_path=figure_save_path,
        model_label=model_label,
        min_st_dist=min_st_dist,
        max_st_dist=max_st_dist,
        pe_min=pe_min,
        top_n=top_n_features,
        show=plot_imp
    )

    # --------------------------------------------------------
    # Training metadata
    # --------------------------------------------------------

    metadata = {
        "model_type": "XGBoost IC NOADC",
        "dataset_label": dataset_label,
        "training_file": str(Path(path).resolve()),
        "seed": seed,
        "optuna_seed": optuna_seed,
        "n_optuna_trials_per_outer_fold": n_trials,
        "n_outer_folds": 5,
        "n_inner_folds": 5,
        "selection_method": "best_outer_fold_pr_auc",
        "validation_metric": "trapezoidal_pr_auc",
        "min_st_dist": min_st_dist,
        "max_st_dist": max_st_dist,
        "pe_min": pe_min,
        "n_stations": len(y),
        "n_positive": n_positive,
        "n_negative": n_negative,
        "n_features": len(X.columns),
        "feature_names": X.columns.tolist(),
        "outer_fold_scores": fold_scores,
        "mean_outer_pr_auc": float(
            np.mean(fold_scores)
        ),
        "selected_fold": best_idx + 1,
        "final_params": final_params,
        "model_file": model_save_path.name,
        "importance_file": feat_imp_save_path.name,
        "figure_file": figure_save_path.name
    }

    with open(
        metadata_save_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=2
        )

    print("\n" + "=" * 70)
    print("TRAINING COMPLETED")
    print("=" * 70)

    print("Model:", model_save_path)
    print("Importance TXT:", feat_imp_save_path)
    print("Importance PNG:", figure_save_path)
    print("Metadata:", metadata_save_path)

    return final_pipe
