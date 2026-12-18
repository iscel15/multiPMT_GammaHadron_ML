
"""
XGBoost training utilities for multiPMT muon tagging.

Supported ADC configurations:
    TT1000, TT250, TT125

Training methodology:
    - StratifiedKFold (5 outer folds).
    - Optuna optimization (15 trials per outer fold).
    - StratifiedKFold (5 inner folds).
    - SimpleImputer(strategy="most_frequent").
    - XGBoostClassifier.
    - Final fit on the complete filtered training dataset.

Features: 93 


"""

import json
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import precision_recall_curve, auc

from xgboost import XGBClassifier


# ============================================================
# CONFIGURATION
# ============================================================

SUPPORTED_ADC = (1000, 250, 125)

DEFAULT_PRODUCTION = "100160TeV_025deg_4FF_180R175h_Black"
DEFAULT_SELECTION = "13petrain_13petest_500ns"

EXPECTED_TABULAR_FEATURES = 92
EXPECTED_FEATURES = 93

N_OUTER_FOLDS = 5
N_INNER_FOLDS = 5
N_OPTUNA_TRIALS = 15

TRACE_COLUMNS = [
    "ch_0",
    "ch_ref",
    "ch_60",
    "ch_120",
    "ch_180",
    "ch_240",
    "ch_300",
]

AUXILIARY_COLUMNS = set(
    TRACE_COLUMNS
    + [
        "IsThereMuon",
        "X_T",
        "Y_T",
        "R_T",
        "Nom_En",
        "Nom_Th",
        "Nom_X_C",
        "Nom_Y_C",
        "T_C",
        "frac_mu",
        "source_file",
        "station_index",
        "Reco_Energy",
        "Reco_XCore",
        "Reco_YCore",
        "Reco_Theta",
        "Reco_Phi",
    ]
)


# ============================================================
# DATASET PATHS
# ============================================================

def _resolve_repo_root(repo_root=None):

    if repo_root is not None:
        root = Path(repo_root).expanduser().resolve()

        if not root.is_dir():
            raise FileNotFoundError(root)

        return root

    current = Path.cwd().resolve()

    for candidate in (current, *current.parents):

        if (candidate / "dfs_feats").is_dir():
            return candidate

    raise FileNotFoundError(
        "Could not locate repository containing dfs_feats."
    )


def get_dataset_path(
    adc_mhz,
    repo_root=None,
    production=DEFAULT_PRODUCTION,
    selection=DEFAULT_SELECTION,
    filename=None,
):
    """
    Return the combined training Parquet for the selected ADC.
    """

    adc_mhz = int(adc_mhz)

    if adc_mhz not in SUPPORTED_ADC:
        raise ValueError(
            f"Unsupported ADC frequency: {adc_mhz}. "
            f"Choose from {SUPPORTED_ADC}."
        )

    root = _resolve_repo_root(repo_root)

    if filename is None:
        filename = (
            f"df_mPMT_TT{adc_mhz}_13bkg13smu_pe.parquet"
        )

    path = (
        root
        / "dfs_feats"
        / f"HAWCSim_array_TT{adc_mhz}"
        / "train"
        / "sm_bkg"
        / production
        / selection
        / filename
    )

    if not path.is_file():
        raise FileNotFoundError(
            f"Training dataset not found:\n{path}\n"
            "Check that Notebook 2 has generated the combined Parquet."
        )

    return path


def load_data(
    adc_mhz,
    repo_root=None,
    production=DEFAULT_PRODUCTION,
    selection=DEFAULT_SELECTION,
):
    """
    Load the combined SM + BKG training dataset.
    """

    path = get_dataset_path(
        adc_mhz=adc_mhz,
        repo_root=repo_root,
        production=production,
        selection=selection,
    )

    return pd.read_parquet(path)


# ============================================================
# INPUT VALIDATION AND FEATURE SELECTION
# ============================================================

def _read_dataframe(data):

    if isinstance(data, pd.DataFrame):
        return data.copy()

    return pd.read_parquet(data)


def get_feature_names(data):
    """
    Return the 92 tabular features followed by T_C.
    """

    df = _read_dataframe(data)

    required = {
        "IsThereMuon",
        "total_pe",
        "T_C",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    tabular_features = [
        column
        for column in df.columns
        if column not in AUXILIARY_COLUMNS
    ]

    if len(tabular_features) != EXPECTED_TABULAR_FEATURES:
        raise ValueError(
            f"Expected {EXPECTED_TABULAR_FEATURES} tabular features, "
            f"found {len(tabular_features)}."
        )

    features = tabular_features + ["T_C"]

    if len(features) != EXPECTED_FEATURES:
        raise ValueError("Unexpected feature count.")

    if len(set(features)) != len(features):
        raise ValueError("Duplicate feature names.")

    non_numeric = [
        column
        for column in features
        if not pd.api.types.is_numeric_dtype(df[column])
    ]

    if non_numeric:
        raise TypeError(
            f"Non-numeric model features: {non_numeric}"
        )

    return features


# ============================================================
# PREPROCESSING
# ============================================================

def preprocess(
    path,
    min_st_dist=0,
    max_st_dist=700,
    pe_min=13,
):
    """
    Apply Vince's station cuts and select model features.

    T_C is used both for the distance selection and as
    the 93rd model feature.
    """

    df = _read_dataframe(path)

    features = get_feature_names(df)

    df = df[
        (df["T_C"] >= min_st_dist)
        & (df["T_C"] <= max_st_dist)
        & (df["total_pe"] >= pe_min)
    ].copy()

    if df.empty:
        raise ValueError(
            "No stations remain after preprocessing."
        )

    X = df.loc[:, features].copy()

    y = df["IsThereMuon"].astype(int)

    if set(y.unique()) != {0, 1}:
        raise ValueError(
            "Both muon-positive and muon-negative stations "
            "must be present after filtering."
        )

    if np.isinf(X.to_numpy(dtype=np.float64)).any():
        raise ValueError(
            "Infinite values found in model features."
        )

    return X, y


# ============================================================
# BASELINE PR-AUC
# ============================================================

def get_prauc_baseline(path):
    """
    Calculate the original unfiltered class-fraction baseline.
    """

    df = _read_dataframe(path)

    y = df["IsThereMuon"]

    n_muon = int((y == 1).sum())
    n_nonmuon = int((y == 0).sum())

    print("Number of muon stations     =", n_muon)
    print("Number of non-muon stations =", n_nonmuon)

    return float(y.mean())


# ============================================================
# XGBOOST OBJECTIVE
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
            "learning_rate",
            1e-4,
            1e-1,
            log=True,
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

        "random_state": seed,
    }

    cv = StratifiedKFold(
        n_splits=N_INNER_FOLDS,
        shuffle=True,
        random_state=seed,
    )

    pr_aucs = []

    for tr, va in cv.split(X, y):

        pipe = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "model",
                XGBClassifier(**params),
            ),
        ])

        pipe.fit(
            X.iloc[tr],
            y.iloc[tr],
        )

        probabilities = pipe.predict_proba(
            X.iloc[va]
        )[:, 1]

        precision, recall, _ = precision_recall_curve(
            y.iloc[va],
            probabilities,
        )

        pr_aucs.append(
            auc(recall, precision)
        )

    return float(np.mean(pr_aucs))


# ============================================================
# OPTUNA OPTIMIZATION
# ============================================================

def optuna_xgb(
    X,
    y,
    seed,
    n_trials=N_OPTUNA_TRIALS,
):
    """
    Optimize XGBoost using the original nested-CV procedure.
    """

    optuna.logging.set_verbosity(
        optuna.logging.ERROR
    )

    study = optuna.create_study(
        direction="maximize"
    )

    study.optimize(
        lambda trial: xgb(trial, X, y, seed),
        n_trials=n_trials,
        show_progress_bar=True,
    )

    best = dict(study.best_params)

    best.update({
        "scale_pos_weight": (
            np.sum(y == 0) / np.sum(y == 1)
        ),
        "eval_metric": "aucpr",
        "random_state": seed,
    })

    return best


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

def _get_feature_importance(model, feature_names):

    booster = model.named_steps["model"].get_booster()

    importance = booster.get_score(
        importance_type="gain"
    )

    mapped = {}

    for key, value in importance.items():

        if key in feature_names:
            feature = key

        elif key.startswith("f") and key[1:].isdigit():

            index = int(key[1:])

            if index >= len(feature_names):
                raise ValueError(
                    f"Unknown XGBoost feature index: {key}"
                )

            feature = feature_names[index]

        else:
            raise ValueError(
                f"Unexpected XGBoost feature identifier: {key}"
            )

        mapped[feature] = float(value)

    if not mapped:
        raise ValueError(
            "XGBoost returned an empty feature-importance dictionary."
        )

    return pd.Series(
        mapped,
        name="gain",
        dtype=float,
    ).sort_values(ascending=False)


# ============================================================
# FINAL TRAINING
# ============================================================

def train(
    path,
    model_save_path,
    feat_imp_save_path,
    adc_mhz,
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
):
    """
    Train the final XGBoost model.

    Methodology follows the original Vincenzo implementation:
        5 outer StratifiedKFold splits.
        15 Optuna trials per outer fold.
        5 inner StratifiedKFold splits per trial.
        Final fit using all filtered training stations.
    """

    adc_mhz = int(adc_mhz)

    if adc_mhz not in SUPPORTED_ADC:
        raise ValueError(
            f"Unsupported ADC frequency: {adc_mhz}"
        )

    # --------------------------------------------------------
    # Output paths
    # --------------------------------------------------------

    model_path = Path(model_save_path)
    importance_path = Path(feat_imp_save_path)

    metadata_path = model_path.with_name(
        f"{model_path.stem}_metadata.json"
    )

    figure_base = importance_path.with_suffix("")

    output_paths = [
        model_path,
        metadata_path,
        importance_path,
    ]

    if plot_imp:
        output_paths.extend([
            figure_base.with_suffix(".png"),
            figure_base.with_suffix(".pdf"),
        ])

    if not overwrite:

        existing = [
            str(p)
            for p in output_paths
            if p.exists()
        ]

        if existing:
            raise FileExistsError(
                "Output files already exist:\n"
                + "\n".join(existing)
            )

    model_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    importance_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Preprocessing
    # --------------------------------------------------------

    X, y = preprocess(
        path,
        min_st_dist=min_st_dist,
        max_st_dist=max_st_dist,
        pe_min=pe_min,
    )

    print("=" * 65)
    print(f"XGBOOST TT{adc_mhz} | TRAINING")
    print("=" * 65)

    print("Stations:", len(X))
    print("Features:", X.shape[1])
    print("Muon-positive:", int((y == 1).sum()))
    print("Muon-negative:", int((y == 0).sum()))
    print("Baseline PR-AUC:", f"{y.mean():.6f}")

    # --------------------------------------------------------
    # Outer cross-validation
    # --------------------------------------------------------

    outer_cv = StratifiedKFold(
        n_splits=N_OUTER_FOLDS,
        shuffle=True,
        random_state=seed,
    )

    fold_scores = []
    fold_params = []

    for fold, (tr, va) in enumerate(
        outer_cv.split(X, y),
        start=1,
    ):

        print("\n" + "=" * 65)
        print(f"OUTER FOLD {fold}/{N_OUTER_FOLDS}")
        print("=" * 65)

        X_tr = X.iloc[tr]
        X_va = X.iloc[va]

        y_tr = y.iloc[tr]
        y_va = y.iloc[va]

        best_params = optuna_xgb(
            X_tr,
            y_tr,
            seed,
            n_trials=n_trials,
        )

        pipe = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "model",
                XGBClassifier(**best_params),
            ),
        ])

        pipe.fit(X_tr, y_tr)

        probabilities = pipe.predict_proba(
            X_va
        )[:, 1]

        precision, recall, _ = precision_recall_curve(
            y_va,
            probabilities,
        )

        score = float(
            auc(recall, precision)
        )

        fold_scores.append(score)
        fold_params.append(best_params)

        print(f"Fold {fold} PR-AUC: {score:.6f}")

    # --------------------------------------------------------
    # Select best outer fold
    # --------------------------------------------------------

    best_idx = int(
        np.argmax(fold_scores)
    )

    final_params = fold_params[best_idx]

    print("\n" + "=" * 65)
    print("SELECTED CONFIGURATION")
    print("=" * 65)

    print("Best outer fold:", best_idx + 1)
    print("Validation PR-AUC:", f"{fold_scores[best_idx]:.6f}")
    print("Parameters:", final_params)

    # --------------------------------------------------------
    # Final fit on complete training dataset
    # --------------------------------------------------------

    final_pipe = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent"),
        ),
        (
            "model",
            XGBClassifier(**final_params),
        ),
    ])

    final_pipe.fit(X, y)

    # --------------------------------------------------------
    # Feature importance
    # --------------------------------------------------------

    importance = _get_feature_importance(
        final_pipe,
        list(X.columns),
    )

    with importance_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        for feature, value in importance.items():
            file.write(f"{feature} {value}\n")

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    metadata = {
        "model_type": "XGBoost muon tagging",

        "adc_mhz": adc_mhz,

        "detector_configuration": detector_configuration,

        "production": production,

        "selection": selection,

        "seed": int(seed),

        "train_stations": int(len(X)),

        "train_muon_stations": int((y == 1).sum()),

        "train_nonmuon_stations": int((y == 0).sum()),

        "n_features": int(X.shape[1]),

        "feature_names": list(X.columns),

        "include_TC": True,

        "n_estimators": int(
            final_pipe.named_steps["model"].n_estimators
        ),

        "best_params": final_params,

        "best_outer_fold": best_idx + 1,

        "outer_fold_pr_auc": fold_scores,

        "validation_ap": float(fold_scores[best_idx]),

        "validation_baseline": float(y.mean()),

        "validation_metric": "trapezoidal PR-AUC",

        "validation_method": "StratifiedKFold",

        "n_outer_folds": N_OUTER_FOLDS,

        "n_inner_folds": N_INNER_FOLDS,

        "n_optuna_trials_per_fold": int(n_trials),

        "n_optuna_trials_total": int(
            N_OUTER_FOLDS * n_trials
        ),

        "min_st_dist": float(min_st_dist),

        "max_st_dist": float(max_st_dist),

        "pe_min": float(pe_min),

        "feature_importance": "gain",
    }

    # --------------------------------------------------------
    # Save model and metadata
    # --------------------------------------------------------

    joblib.dump(
        final_pipe,
        model_path,
    )

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=4,
            default=lambda value: (
                value.item()
                if isinstance(value, np.generic)
                else str(value)
            ),
        ),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Optional feature-importance figure
    # --------------------------------------------------------

    if plot_imp:

        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(
            figsize=(16, 9)
        )

        ax.barh(
            importance.index,
            importance.values,
            color="black",
        )

        ax.invert_yaxis()

        ax.set_xlabel("Gain")

        ax.set_title(
            f"XGBoost TT{adc_mhz} {detector_configuration} "
            "| Feature Importance"
        )

        fig.tight_layout()

        fig.savefig(
            figure_base.with_suffix(".png"),
            dpi=300,
            bbox_inches="tight",
        )

        fig.savefig(
            figure_base.with_suffix(".pdf"),
            bbox_inches="tight",
        )

        plt.show()
        plt.close(fig)

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print(f"XGBOOST TT{adc_mhz} | TRAINING COMPLETED")
    print("=" * 65)

    print("Selected fold:", best_idx + 1)
    print("Selected validation PR-AUC:", f"{fold_scores[best_idx]:.6f}")
    print("Final estimators:", metadata["n_estimators"])
    print("Features:", metadata["n_features"])

    print("\nSaved model:", model_path)
    print("Saved metadata:", metadata_path)
    print("Saved importance:", importance_path)

    return {
        "model": final_pipe,
        "metadata": metadata,
        "importance": importance,
        "fold_scores": fold_scores,
        "model_path": model_path,
        "metadata_path": metadata_path,
        "importance_path": importance_path,
    }
