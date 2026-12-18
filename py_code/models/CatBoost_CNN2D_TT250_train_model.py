"""CatBoost + CNN2D-B hybrid training utilities for SWGO TT250 (4FF).

Use the frozen Optuna candidate hyperparameters from the grouped 104/26
training/validation development split. A separate CNN2D-B checkpoint,
trained on all 130 training showers, is used for the final hybrid model.
The independent test sample must NEVER be used for model fitting or tuning.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier


EMBEDDING_DIM = 128
EMBEDDING_COLUMNS = [f"z_cnn2d_{i:03d}" for i in range(EMBEDDING_DIM)]


def build_hybrid_matrix(
    df: pd.DataFrame,
    tabular_columns: list[str],
    cnn_checkpoint: str | Path,
    cnn_module: Any,
    *,
    feature_columns: list[str] | None = None,
    batch_size: int = 256,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Build 92 tabular + 128 CNN embedding features in the correct order.

    The caller must preserve its dataframe's row order and ``source_file``.
    ``cnn_module`` is the pre-existing ``py_code.model_2D_CNN_TT`` module.
    """
    missing = [c for c in [*tabular_columns, "IsThereMuon"] if c not in df]
    if missing:
        raise ValueError(f"Missing required dataframe columns: {missing}")
    if len(tabular_columns) != 92:
        raise ValueError(f"Expected 92 tabular features; received {len(tabular_columns)}")

    y = df["IsThereMuon"].to_numpy(dtype=np.int64)
    cnn_labels, embeddings = cnn_module.extract_embeddings_from_dataframe(
        df=df,
        model_save_path=Path(cnn_checkpoint),
        batch_size=batch_size,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if embeddings.shape != (len(df), EMBEDDING_DIM):
        raise ValueError(f"Unexpected CNN embedding shape: {embeddings.shape}")
    if not np.array_equal(np.asarray(cnn_labels).astype(np.int64), y):
        raise ValueError("CNN output labels are not aligned with dataframe rows")
    if not np.isfinite(embeddings).all():
        raise ValueError("CNN embeddings contain NaN or infinite values")

    tabular = df.loc[:, tabular_columns].astype(np.float32).reset_index(drop=True)
    if np.isinf(tabular.to_numpy()).any():
        raise ValueError("Tabular variables contain infinite values")
    # CatBoost supports NaN in numeric features; retain those values.
    latent = pd.DataFrame(embeddings, columns=EMBEDDING_COLUMNS)
    X = pd.concat([tabular, latent], axis=1)
    if X.shape != (len(df), 220):
        raise AssertionError(f"Unexpected hybrid feature shape: {X.shape}")

    expected = list(tabular_columns) + EMBEDDING_COLUMNS
    if feature_columns is not None and list(feature_columns) != expected:
        raise ValueError("Stored feature order differs from the hybrid feature order")
    return X, y



def optimize_hybrid(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    *,
    train_groups: np.ndarray | None = None,
    val_groups: np.ndarray | None = None,
    n_trials: int = 60,
    random_state: int = 42,
):
    """Reproduce the 60-trial Optuna development study if ever required.

    No CNN is trained in this function: its embeddings must come from the
    development CNN, not the final full-training CNN. This is intentionally
    separate from ``train_final_hybrid`` to prevent validation leakage.
    """
    import optuna
    from sklearn.metrics import average_precision_score, roc_auc_score

    if train_groups is not None and val_groups is not None:
        if not set(train_groups).isdisjoint(set(val_groups)):
            raise ValueError("Training and validation showers overlap")


# ============================================================
# CatBoost + CNN2D-B | TT250 | 4FF
# Final hybrid training on all 130 training showers
# ============================================================

def train_final_hybrid(
    df_train,
    tabular_columns,
    cnn_checkpoint,
    optuna_best_params,
    best_iterations,
    model_path,
    metadata_path,
    cnn_module,
    expected_feature_columns=None,
    optuna_trial_number=None,
    batch_size=256,
    random_state=42
):

    from pathlib import Path
    import json
    import numpy as np
    from catboost import CatBoostClassifier

    # --------------------------------------------------------
    # Verify training sample
    # --------------------------------------------------------

    n_showers = df_train["source_file"].nunique()

    assert n_showers == 130
    assert len(df_train) == 32816
    assert int(best_iterations) > 0

    cnn_checkpoint = Path(cnn_checkpoint)

    assert cnn_checkpoint.is_file(), (
        f"CNN checkpoint not found: {cnn_checkpoint}"
    )

    # --------------------------------------------------------
    # Build final hybrid features
    # --------------------------------------------------------

    X_hybrid, y = build_hybrid_matrix(
        df=df_train,
        tabular_columns=tabular_columns,
        cnn_checkpoint=cnn_checkpoint,
        cnn_module=cnn_module,
        feature_columns=expected_feature_columns,
        batch_size=batch_size
    )

    assert X_hybrid.shape == (32816, 220)

    # --------------------------------------------------------
    # Frozen Optuna parameters
    # --------------------------------------------------------

    params = dict(optuna_best_params)

    weight_factor = params.pop(
        "scale_pos_weight_factor"
    )

    n_positive = int(np.sum(y == 1))
    n_negative = int(np.sum(y == 0))

    raw_class_weight = (
        n_negative / n_positive
    )

    final_class_weight = (
        raw_class_weight * weight_factor
    )

    params.update({
        "iterations": int(best_iterations),
        "scale_pos_weight": final_class_weight,
        "bootstrap_type": "Bayesian",
        "loss_function": "Logloss",
        "eval_metric": "Logloss",
        "random_seed": random_state,
        "thread_count": -1,
        "verbose": False,
        "allow_writing_files": False
    })

    # --------------------------------------------------------
    # Final CatBoost training
    # --------------------------------------------------------

    print("=" * 70)
    print("FINAL CATBOOST + CNN2D-B TRAINING")
    print("=" * 70)

    print("\nTraining stations :", len(y))
    print("Training showers  :", n_showers)
    print("Hybrid features   :", X_hybrid.shape[1])
    print("Final trees       :", best_iterations)
    print("Class weight      :", final_class_weight)

    model = CatBoostClassifier(**params)

    model.fit(
        X_hybrid,
        y,
        verbose=False
    )

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    model_path = Path(model_path)
    metadata_path = Path(metadata_path)

    model_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    metadata_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    model.save_model(str(model_path))

    # --------------------------------------------------------
    # Save metadata
    # --------------------------------------------------------

    metadata = {
        "model": "CatBoost + CNN2D-B TT250",
        "production": "4FF",
        "n_train_stations": int(len(y)),
        "n_train_showers": int(n_showers),
        "n_positive": n_positive,
        "n_negative": n_negative,
        "n_tabular_features": 92,
        "n_cnn_embeddings": 128,
        "n_total_features": 220,
        "tabular_columns": list(tabular_columns),
        "feature_columns": list(X_hybrid.columns),
        "cnn_checkpoint": str(
            cnn_checkpoint.resolve()
        ),
        "optuna_best_trial": optuna_trial_number,
        "frozen_iterations": int(best_iterations),
        "frozen_scale_pos_weight_factor": float(
            weight_factor
        ),
        "final_scale_pos_weight": float(
            final_class_weight
        ),
        "catboost_parameters": params,
        "training_source_files": sorted(
            df_train["source_file"]
            .astype(str)
            .unique()
            .tolist()
        ),
        "split_by_shower": True,
        "independent_test_used_for_training": False
    }

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(metadata, f, indent=2)

    print("\nFinal model saved:")
    print(model_path)

    print("\nMetadata saved:")
    print(metadata_path)

    print("\nFINAL HYBRID TRAINING: OK")

    return model, metadata
