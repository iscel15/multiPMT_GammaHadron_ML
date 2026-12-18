"""
Inference and evaluation utilities for CatBoost multiPMT muon-tagging models.

Supported sampling frequencies:
    TT1000, TT250, TT125

The module provides:
    - Model and metadata validation for the 93-feature training Pipeline.
    - Station-level inference from DataFrames or Parquet directories.
    - Preservation of shower identifiers and simulation metadata.
    - Station selection using distance-to-core and PE cuts.
    - Precision-recall evaluation.
    - Probability-distribution, ICDF, and feature-importance plots.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import precision_recall_curve, auc


# ============================================================
# Configuration
# ============================================================

SUPPORTED_ADC = (None, 1000, 250, 125)

EXPECTED_FEATURE_COUNTS = (38, 93)

SCORE_COLUMN = "Pmu_catboost"
MODEL_TYPE = "CatBoost TT tabular muon tagging"

MC_COLUMNS = (
    "Nom_En",
    "Nom_Th",
    "Nom_X_C",
    "Nom_Y_C",
    "T_C",
    "R_T",
    "X_T",
    "Y_T",
    "total_pe",
    "frac_mu",
)

REQUIRED_COLUMNS = (
    "IsThereMuon",
    "Nom_En",
    "Nom_Th",
    "T_C",
    "total_pe",
)

FORBIDDEN_FEATURES = frozenset((
    "IsThereMuon",
    "source_file",
    "station_index",
    "frac_mu",
    "Nom_En",
    "Nom_Th",
    "Nom_X_C",
    "Nom_Y_C",
    "R_T",
    "X_T",
    "Y_T",
    "ch_0",
    "ch_ref",
    "ch_60",
    "ch_120",
    "ch_180",
    "ch_240",
    "ch_300",
    "ch0",
))


# ============================================================
# Model loading and validation
# ============================================================

def load_model(model_path, *, expected_adc_mhz=None):
    """
    Load a fitted estimator and validate its metadata and feature schema.
    """

    model_path = Path(model_path)

    metadata_path = model_path.with_name(
        f"{model_path.stem}_metadata.json"
    )

    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata not found: {metadata_path}")

    model = joblib.load(model_path)

    with metadata_path.open(encoding="utf-8") as handle:
        metadata = json.load(handle)

    features = metadata.get("feature_names")

    if (
        not isinstance(features, list)
        or not all(isinstance(name, str) for name in features)
    ):
        raise ValueError("Metadata must contain a list of feature names.")

    if len(set(features)) != len(features):
        raise ValueError("Feature names are not unique.")

    if len(features) not in EXPECTED_FEATURE_COUNTS:
        raise ValueError(
            f"Unexpected number of model features: {len(features)}."
        )

    if "adc_mhz" not in metadata:
        raise ValueError("Missing adc_mhz in model metadata.")

    reported_adc = metadata["adc_mhz"]

    if reported_adc not in SUPPORTED_ADC:
        raise ValueError(f"Unsupported ADC frequency: {reported_adc!r}.")

    include_TC = "T_C" in features

    expected_count = 38 if reported_adc is None else 93

    if len(features) != expected_count or not include_TC:
        raise ValueError(
            "The feature count is inconsistent with the feature list."
        )

    model_type = metadata.get("model_type")

    expected_type = (
        "CatBoost IC tabular muon tagging"
        if reported_adc is None
        else MODEL_TYPE
    )

    if model_type != expected_type:
        raise ValueError(f"Unexpected model_type: {model_type!r}.")

    if expected_adc_mhz is not None and reported_adc != int(expected_adc_mhz):
        raise ValueError(
            f"ADC mismatch: model={reported_adc}, expected={expected_adc_mhz}."
        )
    forbidden = set(features) & FORBIDDEN_FEATURES

    if forbidden:
        raise ValueError(
            f"Forbidden columns found among model features: {sorted(forbidden)}"
        )

    if "include_TC" in metadata:
        if bool(metadata["include_TC"]) != include_TC:
            raise ValueError(
                "Metadata include_TC disagrees with the feature list."
            )

    if "n_features" in metadata:
        if int(metadata["n_features"]) != len(features):
            raise ValueError(
                "Metadata n_features disagrees with the feature list."
            )

    trained_features = getattr(model, "feature_names_in_", None)

    if trained_features is not None:
        if list(trained_features) != features:
            raise ValueError(
                "Saved model and metadata feature orders differ."
            )

    model_n_features = getattr(model, "n_features_in_", None)

    if model_n_features is not None:
        if int(model_n_features) != len(features):
            raise ValueError(
                "Saved model has an unexpected feature count."
            )

    if not hasattr(model, "predict_proba"):
        raise TypeError("The saved estimator has no predict_proba method.")

    estimator = get_catboost_estimator(model)

    if list(estimator.feature_names_) != features:
        raise ValueError("Trained feature names/order disagree with metadata.")

    if int(estimator.tree_count_) != metadata.get("n_estimators"):
        raise ValueError("Trained tree count disagrees with metadata.")

    if list(model.named_steps["imputer"].get_feature_names_out()) != features:
        raise ValueError("Imputed feature order disagrees with metadata.")

    if not np.array_equal(model.classes_, [0, 1]):
        raise ValueError("Expected classifier classes [0, 1].")

    return model, metadata


def get_catboost_estimator(model):
    """Return the fitted CatBoost component for model inspection only."""
    if not isinstance(model, Pipeline) or "imputer" not in model.named_steps:
        raise TypeError("Expected the fitted training Pipeline with imputer.")
    estimator = model.named_steps.get("model")
    if not isinstance(estimator, CatBoostClassifier) or not estimator.is_fitted():
        raise TypeError("Expected a fitted CatBoost classifier in the Pipeline.")
    return estimator


# ============================================================
# Station-level inference
# ============================================================

def predict_dataframe(df, model, metadata):
    """
    Predict station-level muon probabilities.

    The input station order is preserved. Shower identifiers and available
    simulation metadata are included in the returned DataFrame.
    """

    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Expected a nonempty station DataFrame.")

    if not df.columns.is_unique:
        raise ValueError("DataFrame has duplicate column names.")

    if "source_file" not in df.columns:
        raise ValueError("source_file is required to identify each shower.")

    if df["source_file"].isna().any():
        raise ValueError("source_file contains missing shower identifiers.")

    features = metadata.get("feature_names")

    if not isinstance(features, list):
        raise ValueError("Model metadata has no valid feature_names list.")

    missing_features = [
        name for name in features
        if name not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    required_columns = (
        ("IsThereMuon", "T_C", "total_pe")
        if metadata["adc_mhz"] is None
        else REQUIRED_COLUMNS
    )

    missing_metadata = [
        name for name in required_columns
        if name not in df.columns
    ]

    if missing_metadata:
        raise ValueError(
            f"Missing required columns: {missing_metadata}"
        )

    labels = df["IsThereMuon"]

    if not labels.isin((0, 1)).all():
        raise ValueError("IsThereMuon must contain only 0 and 1.")

    # Keep exactly the feature order recorded during training.
    X = df.loc[:, features].astype(np.float32)

    if np.isinf(X.to_numpy(dtype=np.float64)).any():
        raise ValueError("Input features contain infinite values.")

    # Missing values are handled by the imputer stored in the Pipeline.
    probabilities = np.asarray(
        model.predict_proba(X)[:, 1],
        dtype=np.float64,
    )

    if (
        len(probabilities) != len(df)
        or not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise ValueError("Predicted probabilities are invalid.")

    kept_columns = ["source_file", "IsThereMuon"] + [
        name for name in MC_COLUMNS
        if name in df.columns
    ]

    scores = df.loc[:, kept_columns].reset_index(drop=True).copy()

    # Station position within each shower.
    station_index = (
        df.groupby("source_file", sort=False)
        .cumcount()
        .to_numpy(dtype=np.int32)
    )

    scores.insert(1, "station_index", station_index)
    scores[SCORE_COLUMN] = probabilities.astype(np.float32)

    return scores


def predict_directory(
    input_dir,
    model,
    metadata,
    *,
    progress_every=100,
):
    """
    Predict all Parquet shower files in a directory.

    Files are processed in sorted order. The source filename and station
    order within each shower are preserved.
    """

    import pyarrow.parquet as pq

    input_dir = Path(input_dir)

    files = sorted(input_dir.glob("*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"No Parquet shower files found in {input_dir}"
        )

    if len({file.stem for file in files}) != len(files):
        raise ValueError("Duplicate shower identifiers in input directory.")

    required_columns = (
        ("IsThereMuon", "T_C", "total_pe")
        if metadata["adc_mhz"] is None
        else REQUIRED_COLUMNS
    )

    batches = []

    for index, file in enumerate(files, start=1):

        available_columns = set(pq.read_schema(file).names)

        requested_columns = (
            list(metadata["feature_names"])
            + list(required_columns)
            + list(MC_COLUMNS)
        )

        missing = set(metadata["feature_names"] + list(required_columns)) - available_columns

        if missing:
            raise ValueError(f"{file}: missing required columns: {sorted(missing)}")

        columns = list(dict.fromkeys(
            name for name in requested_columns
            if name in available_columns
        ))

        df = pd.read_parquet(file, columns=columns)
        df["source_file"] = file.stem

        batches.append(
            predict_dataframe(df, model, metadata)
        )

        if progress_every and (
            index % progress_every == 0 or index == len(files)
        ):
            print(f"Predicted {index}/{len(files)} showers")

    scores = pd.concat(batches, ignore_index=True)

    if scores.empty:
        raise RuntimeError("No station predictions were generated.")

    if scores["source_file"].nunique() != len(files):
        raise RuntimeError(
            "The number of identified showers changed during prediction."
        )

    return scores


def save_predictions(scores, output_path, *, overwrite=False):
    """
    Save station-level predictions as a Parquet file.
    """

    output_path = Path(output_path)

    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}"
        )

    if not isinstance(scores, pd.DataFrame):
        raise TypeError("scores must be a pandas DataFrame.")

    if SCORE_COLUMN not in scores.columns:
        raise ValueError(
            f"Missing expected score column: {SCORE_COLUMN}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    scores.to_parquet(output_path, index=False)

    print(f"Predictions saved: {output_path}")

    return output_path


# ============================================================
# Station selection and PR evaluation
# ============================================================

def filter_predictions(
    scores,
    *,
    min_st_dist=0,
    max_st_dist=700,
    pe_min=13,
):
    """
    Apply distance-to-core and total-PE cuts to station predictions.
    """

    if not isinstance(scores, pd.DataFrame):
        raise TypeError("scores must be a pandas DataFrame.")

    required = {
        "IsThereMuon",
        SCORE_COLUMN,
        "T_C",
        "total_pe",
    }

    missing = required - set(scores.columns)

    if missing:
        raise ValueError(
            f"Missing columns required for evaluation: {sorted(missing)}"
        )

    if min_st_dist > max_st_dist:
        raise ValueError(
            "min_st_dist cannot be greater than max_st_dist."
        )

    selected = scores.loc[
        (scores["T_C"] >= min_st_dist)
        & (scores["T_C"] <= max_st_dist)
        & (scores["total_pe"] >= pe_min)
    ].copy()

    if selected.empty:
        raise ValueError("No stations remain after applying the cuts.")

    return selected


def get_prauc_baseline(scores):
    """
    Calculate the positive-class fraction in the supplied evaluation sample.
    """

    if "IsThereMuon" not in scores.columns:
        raise ValueError("Missing IsThereMuon column.")

    if scores.empty:
        raise ValueError("Cannot calculate the reference fraction on empty data.")

    labels = scores["IsThereMuon"]

    if not labels.isin((0, 1)).all():
        raise ValueError("IsThereMuon must contain only 0 and 1.")

    return float(labels.mean())


def pad(array, length):
    """Pad a one-dimensional array with NaN values."""

    array = np.asarray(array)

    output = np.full(length, np.nan, dtype=float)
    output[:len(array)] = array

    return output


def evaluate_predictions(
    scores,
    *,
    results_path=None,
    min_st_dist=0,
    max_st_dist=700,
    pe_min=13,
    plot_pr=True,
    overwrite=False,
):
    """
    Evaluate station-level predictions using PR-AUC.

    The reference class fraction is calculated after applying the same
    station cuts used to construct the precision-recall curve.

    If results_path is supplied, save the curve and station-level values
    in a text file.
    """

    selected = filter_predictions(
        scores,
        min_st_dist=min_st_dist,
        max_st_dist=max_st_dist,
        pe_min=pe_min,
    )

    if not selected["IsThereMuon"].isin((0, 1)).all():
        raise ValueError("Labels must contain only 0 and 1.")

    y_true = selected["IsThereMuon"].to_numpy(dtype=int)
    y_score = selected[SCORE_COLUMN].to_numpy(dtype=float)

    if not np.isin(y_true, (0, 1)).all():
        raise ValueError("Labels must contain only 0 and 1.")

    if np.unique(y_true).size != 2:
        raise ValueError(
            "Both muon-positive and muon-negative stations are required."
        )

    if (
        not np.isfinite(y_score).all()
        or (y_score < 0).any()
        or (y_score > 1).any()
    ):
        raise ValueError("Predicted probabilities must be finite and in [0, 1].")

    precision, recall, _ = precision_recall_curve(
        y_true,
        y_score,
    )

    pr_auc = float(auc(recall, precision))
    baseline = get_prauc_baseline(selected)

    n_muon = int((y_true == 1).sum())
    n_nonmuon = int((y_true == 0).sum())

    print("=" * 65)
    print("CatBoost | PRECISION-RECALL EVALUATION")
    print("=" * 65)
    print("Selected stations:", len(selected))
    print("Muon-positive stations:", n_muon)
    print("Muon-negative stations:", n_nonmuon)
    print(f"Distance interval: {min_st_dist:g}–{max_st_dist:g} m")
    print(f"Minimum total PE: {pe_min:g}")
    print(f"PR-AUC: {pr_auc:.6f}")
    print(f"Reference class fraction: {baseline:.6f}")

    if results_path is not None:

        results_path = Path(results_path)

        if results_path.exists() and not overwrite:
            raise FileExistsError(
                f"Results file already exists: {results_path}"
            )

        results_path.parent.mkdir(parents=True, exist_ok=True)

        length = max(
            len(recall),
            len(precision),
            len(y_true),
            len(y_score),
        )

        data = np.column_stack((
            pad(recall, length),
            pad(precision, length),
            pad(y_true, length),
            pad(y_score, length),
        ))

        header = (
            f"PR_AUC={pr_auc:.6f}  "
            f"Baseline={baseline:.6f}\n"
            "Recall Precision TrueLabel PredictedProbability"
        )

        np.savetxt(
            results_path,
            data,
            header=header,
            fmt="%.6f",
        )

        print(f"PR results saved: {results_path}")

    if plot_pr:

        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 6))

        ax.plot(
            recall,
            precision,
            linewidth=2,
            label=f"PR AUC = {pr_auc:.3f}",
        )

        ax.hlines(
            baseline,
            0,
            1,
            linestyles="dashed",
            label="Baseline",
        )

        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.legend()
        ax.grid(True)
        fig.tight_layout()

        plt.show()
        plt.close(fig)

    return {
        "recall": recall,
        "precision": precision,
        "pr_auc": pr_auc,
        "baseline": baseline,
        "y_true": y_true,
        "y_score": y_score,
        "n_stations": int(len(selected)),
        "n_muon": n_muon,
        "n_nonmuon": n_nonmuon,
        "filtered_predictions": selected,
    }


# ============================================================
# Inverse cumulative distribution
# ============================================================

def binned_inv_cdf(data, bins):
    """
    Calculate the binned survival distribution of probabilities.
    """

    data = np.asarray(data, dtype=float)

    if data.ndim != 1 or len(data) == 0:
        raise ValueError("data must be a nonempty one-dimensional array.")

    if not np.isfinite(data).all():
        raise ValueError("data contains non-finite values.")

    if ((data < 0) | (data > 1)).any():
        raise ValueError("Probability values must lie in [0, 1].")

    if not isinstance(bins, int) or bins < 1:
        raise ValueError("bins must be a positive integer.")

    counts, bin_edges = np.histogram(
        data,
        bins=bins,
        range=(0, 1),
    )

    survival = (
        np.cumsum(counts[::-1])[::-1] / len(data)
    )

    x = bin_edges[:-1]
    survival = np.r_[survival, 0.0]
    x = np.r_[x, bin_edges[-1]]

    return x, survival


# ============================================================
# Single-station performance plots
# ============================================================

def _validate_score_population(frame, label):
    """Validate the columns and probabilities of a station population."""

    required = {"IsThereMuon", SCORE_COLUMN}

    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{label} must be a pandas DataFrame.")

    missing = required - set(frame.columns)

    if missing:
        raise ValueError(
            f"{label}: missing columns {sorted(missing)}"
        )

    if frame.empty:
        raise ValueError(f"{label}: empty station population.")

    if not frame["IsThereMuon"].isin((0, 1)).all():
        raise ValueError(f"{label}: invalid station labels.")

    probabilities = frame[SCORE_COLUMN].to_numpy(dtype=float)

    if (
        not np.isfinite(probabilities).all()
        or ((probabilities < 0) | (probabilities > 1)).any()
    ):
        raise ValueError(
            f"{label}: probabilities must be finite and in [0, 1]."
        )


def _get_importance_values(model, features):
    """Return PredictionValuesChange in the saved feature order."""
    estimator = get_catboost_estimator(model)
    if list(estimator.feature_names_) != list(features):
        raise ValueError("Estimator and metadata feature orders differ.")
    values = np.asarray(
        estimator.get_feature_importance(type="PredictionValuesChange"),
        dtype=float,
    )
    if (values.shape != (len(features),) or not np.isfinite(values).all()
            or (values < 0).any() or values.sum() <= 0):
        raise ValueError("Invalid CatBoost feature importance values.")
    return values


def plot_single_station_performance(
    proton_scores,
    smonly_scores,
    model,
    metadata,
    save_dir,
    *,
    min_st_dist=0,
    max_st_dist=700,
    pe_min=13,
    bins=30,
    threshold=0.8,
    top_n=20,
    style_path="plots.mplstyle",
    overwrite=False,
):
    """
    Generate probability, ICDF, and feature-importance plots.

    The same distance-to-core and total-PE cuts are applied to both
    station populations before plotting.
    """

    import matplotlib
    import matplotlib.pyplot as plt

    if not isinstance(bins, int) or bins < 2:
        raise ValueError("bins must be an integer >= 2.")

    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")

    if not isinstance(top_n, int) or top_n < 1:
        raise ValueError("top_n must be a positive integer.")

    proton_selected = filter_predictions(
        proton_scores,
        min_st_dist=min_st_dist,
        max_st_dist=max_st_dist,
        pe_min=pe_min,
    )

    smonly_selected = filter_predictions(
        smonly_scores,
        min_st_dist=min_st_dist,
        max_st_dist=max_st_dist,
        pe_min=pe_min,
    )

    _validate_score_population(proton_selected, "PROTON")
    _validate_score_population(smonly_selected, "PROTON-SMONLY")

    groups = (
        (
            "mu",
            "red",
            r"Stations with $\mu^{\pm}$",
            proton_selected.loc[
                proton_selected["IsThereMuon"] == 1,
                SCORE_COLUMN,
            ].to_numpy(dtype=float),
        ),
        (
            "nonmu",
            "black",
            r"Stations without $\mu^{\pm}$",
            proton_selected.loc[
                proton_selected["IsThereMuon"] == 0,
                SCORE_COLUMN,
            ].to_numpy(dtype=float),
        ),
        (
            "SMONLY",
            "blue",
            r"Stations with single $\mu^{\pm}$",
            smonly_selected.loc[
                smonly_selected["IsThereMuon"] == 1,
                SCORE_COLUMN,
            ].to_numpy(dtype=float),
        ),
    )

    if any(len(values) == 0 for _, _, _, values in groups):
        raise ValueError(
            "At least one plotted station population is empty."
        )

    features = list(metadata.get("feature_names", []))

    if len(features) not in EXPECTED_FEATURE_COUNTS:
        raise ValueError("Unexpected feature count in model metadata.")

    if len(set(features)) != len(features):
        raise ValueError("Duplicate feature names in model metadata.")

    include_TC = "T_C" in features

    if metadata.get("include_TC", include_TC) != include_TC:
        raise ValueError(
            "Metadata and model features disagree about T_C."
        )

    adc_mhz = metadata["adc_mhz"]

    if adc_mhz not in SUPPORTED_ADC:
        raise ValueError(f"Unsupported ADC frequency: {adc_mhz!r}.")

    representation = "IC" if adc_mhz is None else f"TT{adc_mhz}"
    detector_configuration = str(
        metadata.get("detector_configuration", "4FF")
    )

    if (
        not detector_configuration
        or any(char in detector_configuration for char in "/\\")
    ):
        raise ValueError("Invalid detector_configuration in metadata.")

    importances = _get_importance_values(model, features)
    normalized_importance = importances / importances.sum()
    ranking = np.argsort(-normalized_importance, kind="stable")

    prefix = f"CatBoost_{representation}_{detector_configuration}"

    title = f"CatBoost {representation} | {detector_configuration}"
    threshold_label = f"{threshold:g}".replace(".", "p")

    stems = (
        f"{prefix}_single_station_probability_distribution",
        f"{prefix}_single_station_ICDF_threshold_Pmu_{threshold_label}",
        f"{prefix}_feature_importance_top{top_n}_prediction_values_change",
    )

    save_dir = Path(save_dir)

    output_paths = [
        save_dir / f"{stem}.{extension}"
        for stem in stems
        for extension in ("png", "pdf")
    ]

    if not overwrite:

        existing = [
            path for path in output_paths
            if path.exists()
        ]

        if existing:
            raise FileExistsError(
                f"Existing figure will not be overwritten: {existing[0]}"
            )

    style_path = Path(style_path)

    if not style_path.is_file():
        raise FileNotFoundError(
            f"Matplotlib style file not found: {style_path}"
        )

    save_dir.mkdir(parents=True, exist_ok=True)

    def finish_figure(fig, stem):

        fig.tight_layout()

        for extension in ("png", "pdf"):
            fig.savefig(
                save_dir / f"{stem}.{extension}",
                dpi=300,
                bbox_inches="tight",
            )

        plt.show()
        plt.close(fig)

    at_cut = {}

    with plt.style.context(str(style_path)):

        with matplotlib.rc_context({
            "text.usetex": False,
            "font.family": "DejaVu Serif",
            "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "dejavuserif",
        }):

            # ----------------------------------------------------
            # 1. Normalized probability distributions
            # ----------------------------------------------------

            fig, ax = plt.subplots(figsize=(7, 6))

            edges = np.linspace(0, 1, bins + 1)

            for _, color, label, values in groups:

                ax.hist(
                    values,
                    bins=edges,
                    density=True,
                    histtype="stepfilled",
                    color=color,
                    alpha=0.10,
                )

                ax.hist(
                    values,
                    bins=edges,
                    density=True,
                    histtype="step",
                    color=color,
                    linewidth=1.5,
                    label=label,
                )

            ax.set_title(title, fontsize=20)
            ax.set_xlabel(r"$P_{\mu}^{i}$", fontsize=20)
            ax.set_ylabel("Normalized Counts [A.U.]", fontsize=20)
            ax.set_xlim(0, 1)
            ax.set_xticks(np.linspace(0, 1, 6))
            ax.tick_params(labelsize=16)

            ax.legend(
                frameon=True,
                facecolor="white",
                edgecolor="black",
                fontsize=12,
            )

            ax.grid(True, alpha=0.2)

            finish_figure(
                fig,
                stems[0],
            )

            # ----------------------------------------------------
            # 2. Inverse cumulative distributions
            # ----------------------------------------------------

            fig, ax = plt.subplots(figsize=(7, 6))

            offsets = {
                "mu": (8, 6),
                "nonmu": (8, -12),
                "SMONLY": (8, 10),
            }

            for name, color, label, values in groups:

                x, survival = binned_inv_cdf(
                    values,
                    bins=bins,
                )

                ax.step(
                    x,
                    survival,
                    where="post",
                    color=color,
                    linewidth=1.5,
                    label=label,
                )

                fraction = float(
                    np.mean(values >= threshold)
                )

                at_cut[name] = fraction

                ax.scatter(
                    threshold,
                    fraction,
                    color=color,
                    s=25,
                    zorder=5,
                )

                ax.annotate(
                    f"{fraction:.3f}",
                    xy=(threshold, fraction),
                    xytext=offsets[name],
                    textcoords="offset points",
                    color=color,
                    fontsize=12,
                    bbox=dict(
                        boxstyle="round,pad=0.15",
                        facecolor="white",
                        edgecolor=color,
                    ),
                )

            ax.axvline(
                threshold,
                color="gray",
                linestyle="--",
                linewidth=1,
            )

            ax.set_title(title, fontsize=20)
            ax.set_xlabel(r"$P_{\mu}^{i}$", fontsize=24)
            ax.set_ylabel("Inverse CDF", fontsize=24)
            ax.set_xlim(-0.05, 1.05)
            ax.set_ylim(0, 1.05)
            ax.set_xticks(np.linspace(0, 1, 6))
            ax.set_yticks(np.linspace(0, 1, 6))
            ax.tick_params(labelsize=18)

            ax.legend(
                frameon=True,
                facecolor="white",
                edgecolor="black",
                fontsize=12,
            )

            ax.grid(True, alpha=0.2)

            finish_figure(
                fig,
                stems[1],
            )

            # ----------------------------------------------------
            # 3. Normalized feature importance
            # ----------------------------------------------------

            chosen = [
                index
                for index in ranking
                if importances[index] > 0
            ][:top_n]

            tc_index = None

            if include_TC:

                tc_index = features.index("T_C")

                if (
                    tc_index not in chosen
                    and importances[tc_index] > 0
                ):
                    chosen.append(tc_index)

            if not chosen:
                raise ValueError("No nonzero feature importances are available.")

            chosen_names = [
                features[index]
                for index in chosen
            ]

            chosen_importances = normalized_importance[chosen]
            locations = np.arange(len(chosen))

            fig, ax = plt.subplots(figsize=(16, 9))

            ax.bar(
                locations,
                chosen_importances,
                color="black",
                alpha=0.10,
            )

            ax.bar(
                locations,
                chosen_importances,
                facecolor="none",
                edgecolor="black",
                linewidth=1.5,
            )

            ax.set_xticks(
                locations,
                chosen_names,
                rotation=90,
            )

            ax.tick_params(axis="x", labelsize=17)
            ax.tick_params(axis="y", labelsize=20)
            ax.set_ylabel("Normalized PredictionValuesChange", fontsize=26)
            ax.set_yscale("log")
            ax.set_title(
                title + (f" | Top {top_n} + additional feature" if len(chosen) > top_n else ""),
                fontsize=20,
            )
            ax.grid(True, axis="y", alpha=0.2)

            if tc_index is not None and tc_index in chosen:
                ax.get_xticklabels()[
                    chosen.index(tc_index)
                ].set_color("blue")

            finish_figure(
                fig,
                stems[2],
            )

    result = {
        "IC80_mu": at_cut["mu"],
        "IC80_nonmu": at_cut["nonmu"],
        "IC80_SMONLY": at_cut["SMONLY"],
        "plots": [str(path) for path in output_paths],
    }

    if include_TC:

        tc_rank = int(
            np.flatnonzero(ranking == tc_index)[0] + 1
        )

        result["T_C_rank"] = tc_rank
        result["T_C_normalized_importance"] = float(
            normalized_importance[tc_index]
        )

    print(f"ICDF muons at P_mu={threshold:g}:     {result['IC80_mu']:.6f}")
    print(f"ICDF non-muons at P_mu={threshold:g}: {result['IC80_nonmu']:.6f}")
    print(f"ICDF SMONLY at P_mu={threshold:g}:   {result['IC80_SMONLY']:.6f}")

    if include_TC:
        print(
            f"T_C importance rank: {result['T_C_rank']}/{len(features)}"
        )
        print(
            "T_C normalized importance: "
            f"{result['T_C_normalized_importance']:.6f}"
        )

    print(f"Figures saved in: {save_dir}")

    return result


# ============================================================
# Event-level figures (precomputed event scores)
# ============================================================

def plot_event_performance(
    gamma_dmu,
    proton_dmu,
    *,
    model_name,
    title,
    d_cut,
    save_dir,
    style_path="plots.mplstyle",
    overwrite=False,
    show=True,
):
    # Use a validation-selected cut and evaluate independent test events.
    # The supplied operating cut is fixed; test threshold scans are descriptive.
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.legend_handler import HandlerLine2D
    import matplotlib.transforms as mtransforms

    gamma = np.asarray(gamma_dmu, dtype=float).ravel()
    proton = np.asarray(proton_dmu, dtype=float).ravel()
    if gamma.size == 0 or proton.size == 0:
        raise ValueError("Gamma and proton samples must be nonempty.")
    if not (np.isfinite(gamma).all() and np.isfinite(proton).all()):
        raise ValueError("Non-finite event scores.")
    if np.any(gamma < 0) or np.any(proton < 0):
        raise ValueError("D_mu cannot be negative.")
    d_cut = float(d_cut)
    if not np.isfinite(d_cut) or d_cut < 0:
        raise ValueError("Invalid validation-selected D_mu cut.")

    style_path = Path(style_path)
    if not style_path.is_file():
        raise FileNotFoundError(f"Missing project style: {style_path}")

    plt.style.use(str(style_path))
    matplotlib.rcParams["text.usetex"] = False
    matplotlib.rcParams["font.family"] = "DejaVu Serif"
    matplotlib.rcParams["font.serif"] = ["DejaVu Serif"]
    matplotlib.rcParams["mathtext.fontset"] = "dejavuserif"

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    def save_figure(fig, suffix):
        fig.tight_layout()
        paths = []
        for ext in ("png", "pdf"):
            target = save_dir / f"{model_name}_{suffix}.{ext}"
            if target.exists() and not overwrite:
                # Never silently claim to have updated preexisting figures.
                raise FileExistsError(
                    f"Old figure exists: {target}. "
                    "Pass overwrite=True to replace figures ONLY."
                )
            fig.savefig(target, dpi=300 if ext == "png" else None,
                        bbox_inches="tight")
            paths.append(target)
        results[suffix] = paths
        if show:
            plt.show()
        plt.close(fig)

    # Offset legend line for the project plotting layout.
    class OffsetLineHandlerCatBoost(HandlerLine2D):
        def create_artists(self, legend, orig_handle, xdescent, ydescent,
                           width, height, fontsize, trans):
            line = super().create_artists(
                legend, orig_handle, xdescent, ydescent,
                width, height, fontsize, trans
            )[0]
            line.set_transform(
                line.get_transform() +
                mtransforms.Affine2D().translate(0, 13)
            )
            return [line]

    bins = np.linspace(0, max(100.0, float(gamma.max()), float(proton.max())), 90)
    gamma_hist, edges = np.histogram(gamma, bins=bins, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    mask = edges[:-1] < d_cut
    hist_handles = [
        Line2D([0], [0], color="red", linewidth=1),
        Line2D([0], [0], color="black", linewidth=1),
    ]
    hist_labels = [
        f"p\nmean = {np.mean(proton):.2f}\nentries {len(proton)}",
        f"$\\gamma$\nmean = {np.mean(gamma):.2f}\nentries {len(gamma)}",
    ]

    # Linear and logarithmic discriminant histograms.
    for is_log in (False, True):
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.hist(proton, color="red", histtype="step", density=True,
                bins=bins, linewidth=1)
        ax.hist(gamma, color="black", histtype="step", density=True,
                bins=bins, linewidth=1)
        ax.bar(centers[mask], gamma_hist[mask],
               width=np.diff(edges)[mask], align="center", alpha=0.1,
               color="black", edgecolor="none")
        for spine in ax.spines.values():
            spine.set_linewidth(2)
        ax.set_xticks([0, 10, 20, 30, 40])
        if not is_log:
            ax.set_yticks([0, 0.1, 0.2, 0.3])
        ax.tick_params(axis="both", which="major", labelsize=24, length=6)
        ax.minorticks_off()
        ax.set_title(title, fontsize=20)
        ax.set_xlabel(r"$D_\mu$", fontsize=24)
        ax.set_ylabel("Normalized Counts [a.u.]", fontsize=26)
        ax.grid(True, alpha=0.2)
        if is_log:
            ax.set_yscale("log")
            ax.set_xlim(-1, 65)
            ax.set_ylim(5e-5, 3.9e-1)
        else:
            ax.set_xlim(-1, 60)
            ax.set_ylim(1e-4, 1.5e-1)
        ax.legend(handles=hist_handles, labels=hist_labels,
                  handler_map={Line2D: OffsetLineHandlerCatBoost()},
                  edgecolor="black", facecolor="white", framealpha=1.0,
                  fontsize=14)
        suffix = ("event_discriminant_gamma_proton_log"
                  if is_log else "event_discriminant_gamma_proton_linear")
        save_figure(fig, suffix)

    # Exact empirical event CDF and validation-cut shading.
    n_p = int(np.count_nonzero(proton <= d_cut))
    f_p = n_p / len(proton)
    fig, ax = plt.subplots(figsize=(7, 6))
    def empirical_cdf(values):
        x, counts = np.unique(values, return_counts=True)
        return x, np.cumsum(counts) / len(values)

    gx, gy = empirical_cdf(gamma)
    px, py = empirical_cdf(proton)
    ax.step(gx, gy, where="post", color="black", linewidth=1.5)
    ax.step(px, py, where="post", color="red", linewidth=1.5)
    shade_x = np.unique(np.r_[0.0, gx[gx <= d_cut], d_cut])
    shade_y = np.searchsorted(np.sort(gamma), shade_x, side="right") / len(gamma)
    ax.fill_between(shade_x, shade_y, step="post", color="black", alpha=0.15)
    ax.axvline(d_cut, color="gray", linestyle="--", linewidth=1)
    for spine in ax.spines.values():
        spine.set_linewidth(2)
    ax.tick_params(axis="both", which="major", labelsize=22, length=6)
    ax.minorticks_off()
    ax.set_xlabel(r"$D_\mu$", fontsize=24)
    ax.set_ylabel("cdf", fontsize=24)
    ax.set_title(title, fontsize=20, pad=10)
    ax.set_yscale("log")
    ax.set_ylim(0.5e-4, 1.5)
    ax.set_xlim(-2, 31)
    ax.grid(True, alpha=0.2)
    main_handles = [
        Line2D([0], [0], color="red", linewidth=1.5),
        Line2D([0], [0], color="black", linewidth=1.5),
        plt.Rectangle((0, 0), 1, 1, color="black", alpha=0.15),
    ]
    main_labels = [
        f"p\nentries = {len(proton)}",
        f"$\\gamma$\nentries = {len(gamma)}",
        r"$\epsilon^{\gamma}_{\mathrm{val}\approx80\%}$",
    ]
    if f_p > 0:
        mantissa, exponent = f"{f_p:.2e}".split("e")
        fraction_label = (
            rf"$f^p_{{\epsilon^{{\gamma}}_{{\mathrm{{val}}}}}}"
            rf" = {float(mantissa):.2f}\cdot 10^{{{int(exponent)}}}$"
        )
    else:
        fraction_label = r"$f^p_{\epsilon^{\gamma}_{\mathrm{val}}} = 0$"
    legend_fp = ax.legend(
        [Line2D([], [], linestyle="none")], [fraction_label],
        fontsize=14, edgecolor="black", facecolor="white", framealpha=1.0,
        loc="lower right", bbox_to_anchor=(0.96, 0.34),
        handlelength=0, handletextpad=0,
    )
    ax.legend(main_handles, main_labels, fontsize=14, edgecolor="black",
              facecolor="white", framealpha=1.0, loc="lower right")
    ax.add_artist(legend_fp)
    save_figure(fig, "event_cdf")

    # Scan all distinct event scores.
    thresholds = np.unique(np.r_[gamma, proton])
    eps_g = np.searchsorted(np.sort(gamma), thresholds, side="right") / len(gamma)
    eps_p = np.searchsorted(np.sort(proton), thresholds, side="right") / len(proton)
    valid = eps_p > 0
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(eps_g[valid], eps_p[valid], color="black", linewidth=1.8,
            label=(f"p\nentries = {len(proton)} \n"
                   f"$\\gamma$\nentries = {len(gamma)}"))
    for spine in ax.spines.values():
        spine.set_linewidth(2)
    ax.tick_params(axis="both", which="major", labelsize=24, length=6)
    ax.minorticks_off()
    ax.set_title(title, fontsize=20, pad=10)
    ax.set_xlabel(r"Efficiency, $\epsilon_{\gamma}$", fontsize=24)
    ax.set_ylabel("FPR", fontsize=24)
    ax.set_yscale("log")
    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(0.5e-3, 1.6)
    ax.grid(True, alpha=0.2)
    ax.set_xticks([0.0, 0.20, 0.40, 0.60, 0.80, 1.0])
    ax.legend(fontsize=18, edgecolor="black", facecolor="white",
              framealpha=1.0, loc="upper left")
    save_figure(fig, "fpr_vs_effgamma")

    # Same 20 gamma percentiles; Q is undefined for zero observed background.
    signal = []
    q_scan = []
    for percentile in np.linspace(0, 1, 20):
        threshold = np.percentile(gamma, percentile * 100)
        S = float(np.mean(gamma <= threshold))
        B = float(np.mean(proton <= threshold))
        signal.append(S)
        q_scan.append(S / np.sqrt(B) if B > 0 else np.nan)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(signal, q_scan, color="black", linewidth=1.8)
    for spine in ax.spines.values():
        spine.set_linewidth(2)
    ax.tick_params(axis="both", which="major", labelsize=24, length=4)
    ax.minorticks_off()
    ax.set_title(title + r" — $S/\sqrt{B}$", fontsize=20, pad=10)
    ax.set_xlabel(r"$S$", fontsize=24)
    ax.set_ylabel(r"$S/\sqrt{B}$", fontsize=24)
    ax.set_xlim(0, 1.1)
    ax.set_xticks([0.0, 0.20, 0.40, 0.60, 0.80, 1.0])
    ax.grid(True, alpha=0.2)
    save_figure(fig, "signal_to_sqrt_background")

    eps_gamma = float(np.mean(gamma <= d_cut))
    eps_proton = float(np.mean(proton <= d_cut))
    q_operating = (eps_gamma / np.sqrt(eps_proton)
                   if eps_proton > 0 else np.nan)
    return {
        "gamma_accepted": int(np.count_nonzero(gamma <= d_cut)),
        "proton_accepted": n_p,
        "epsilon_gamma": eps_gamma,
        "epsilon_proton": eps_proton,
        "Q": float(q_operating),
        "files": results,
    }
