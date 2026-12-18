
# ============================================================
# Generic 2D CNN model for TT_ADC multiPMT geometry maps
#
# Representation:
#   event -> tensor with shape (C, 4, 4)
#
# Supported feature sets:
#
#   basic:
#       0: total_pe
#       1: first_time_bin
#       2: mean_time_bin
#       3: rms_time_bin
#
#   enriched:
#       0: total_pe
#       1: pe_fraction
#       2: first_time_bin
#       3: mean_time_bin
#       4: rms_time_bin
#       5: last_time_bin
#       6: max_trace
#       7: time_of_max
#
# This model tests whether explicit multiPMT geometry improves muon
# tagging relative to a purely temporal 1D CNN.
# ============================================================

import ast
import copy
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, roc_auc_score

from py_code import initialize_df


TRACE_COLS = [
    "ch_0",
    "ch_60",
    "ch_120",
    "ch_180",
    "ch_240",
    "ch_300",
    "ch_ref",
]


FEATURE_SETS = {
    "basic": [
        "total_pe",
        "first_time_bin",
        "mean_time_bin",
        "rms_time_bin",
    ],
    "enriched": [
        "total_pe",
        "pe_fraction",
        "first_time_bin",
        "mean_time_bin",
        "rms_time_bin",
        "last_time_bin",
        "max_trace",
        "time_of_max",
    ],
}


# ============================================================
# Model
# ============================================================

class Conv2DNoBN(nn.Module):
    """
    Conv2D -> GELU block without BatchNorm.

    BatchNorm is intentionally avoided because train/test samples may
    come from different simulation configurations.
    """

    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, dropout2d=0.0):
        super().__init__()

        layers = [
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                padding=padding
            ),
            nn.GELU()
        ]

        if dropout2d > 0:
            layers.append(nn.Dropout2d(dropout2d))

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class MultiPMTCNN2D(nn.Module):
    """
    Small CNN for 4x4 multiPMT maps.

    Input:
        x.shape = (batch_size, C, 4, 4)

    C depends on feature_set:
        basic    -> C = 4
        enriched -> C = 8
    """

    def __init__(self, in_channels=4, base_filters=32, dropout=0.3, dropout2d=0.05):
        super().__init__()

        self.features = nn.Sequential(
            Conv2DNoBN(
                in_channels=in_channels,
                out_channels=base_filters,
                kernel_size=3,
                padding=1,
                dropout2d=dropout2d
            ),
            Conv2DNoBN(
                in_channels=base_filters,
                out_channels=2 * base_filters,
                kernel_size=3,
                padding=1,
                dropout2d=dropout2d
            ),
            Conv2DNoBN(
                in_channels=2 * base_filters,
                out_channels=2 * base_filters,
                kernel_size=3,
                padding=1,
                dropout2d=0.0
            )
        )

        self.global_avg = nn.AdaptiveAvgPool2d((1, 1))
        self.global_max = nn.AdaptiveMaxPool2d((1, 1))

        embedding_dim = 4 * base_filters

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(embedding_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def forward_features(self, x):
        x = self.features(x)

        x_avg = self.global_avg(x)
        x_max = self.global_max(x)

        z = torch.cat([x_avg, x_max], dim=1)
        z = torch.flatten(z, start_dim=1)

        return z

    def forward(self, x):
        z = self.forward_features(x)
        logits = self.classifier(z)
        return logits.squeeze(1)


# ============================================================
# Data construction
# ============================================================

def build_tt_dataframe(trace_path, adc_mhz, pe_threshold, pe_lim=np.inf, base="pe"):
    return initialize_df.get_df(
        path=trace_path,
        base=base,
        ADC_MHz=adc_mhz,
        pe_threshold=pe_threshold,
        pe_lim=pe_lim
    )


def parse_trace(x):
    if isinstance(x, str):
        x = ast.literal_eval(x)

    if isinstance(x, (bytes, bytearray)):
        x = ast.literal_eval(x.decode())

    return np.asarray(x, dtype=np.float32)


def channel_features(trace):
    """
    Extract compact temporal features from one PMT trace.

    Returns a dictionary with:
        total_pe
        first_time_bin
        mean_time_bin
        rms_time_bin
        last_time_bin
        max_trace
        time_of_max
    """

    trace = np.asarray(trace, dtype=np.float32)
    n = len(trace)
    bins = np.arange(n, dtype=np.float32)

    total = float(np.sum(trace))

    if total <= 0:
        return {
            "total_pe": 0.0,
            "first_time_bin": float(n),
            "mean_time_bin": float(n),
            "rms_time_bin": 0.0,
            "last_time_bin": 0.0,
            "max_trace": 0.0,
            "time_of_max": float(n),
        }

    nz = np.nonzero(trace > 0)[0]

    first = float(nz[0]) if len(nz) > 0 else float(n)
    last = float(nz[-1]) if len(nz) > 0 else 0.0

    mean = float(np.sum(bins * trace) / total)
    rms = float(np.sqrt(np.sum(((bins - mean) ** 2) * trace) / total))

    max_val = float(np.max(trace))
    tmax = float(np.argmax(trace))

    return {
        "total_pe": total,
        "first_time_bin": first,
        "mean_time_bin": mean,
        "rms_time_bin": rms,
        "last_time_bin": last,
        "max_trace": max_val,
        "time_of_max": tmax,
    }


def mean_vals(vals):
    vals = [v for v in vals if v is not None]

    if len(vals) == 0:
        return 0.0

    return float(np.mean(vals))


def make_4x4_map(feature_dict):
    """
    Build one 4x4 map from scalar values assigned to the seven PMTs.

    Keys:
        ch_0, ch_60, ch_120, ch_180, ch_240, ch_300, ch_ref
    """

    c0   = feature_dict["ch_0"]
    c60  = feature_dict["ch_60"]
    c120 = feature_dict["ch_120"]
    c180 = feature_dict["ch_180"]
    c240 = feature_dict["ch_240"]
    c300 = feature_dict["ch_300"]
    cref = feature_dict["ch_ref"]

    M = np.zeros((4, 4), dtype=np.float32)

    # Fixed 4x4 rasterization of the multiPMT geometry.
    M[0, 1] = c120
    M[0, 2] = c60

    M[1, 0] = c180
    M[1, 1] = mean_vals([c120, c180, cref])
    M[1, 2] = cref
    M[1, 3] = c0

    M[2, 0] = c240
    M[2, 1] = mean_vals([c240, c300, cref])
    M[2, 2] = mean_vals([c300, c0, cref])
    M[2, 3] = mean_vals([c0, c300])

    M[3, 1] = c240
    M[3, 2] = c300

    # Corners as local averages to avoid artificial hard zeros.
    M[0, 0] = mean_vals([c120, c180])
    M[0, 3] = mean_vals([c60, c0])
    M[3, 0] = mean_vals([c240, c180])
    M[3, 3] = mean_vals([c300, c0])

    return M


def event_to_tensor_4x4(row, feature_set="basic"):
    """
    Convert one dataframe row into tensor shape (C, 4, 4).

    feature_set:
        basic    -> C = 4
        enriched -> C = 8
    """

    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature_set={feature_set}. Available: {list(FEATURE_SETS)}")

    selected_features = FEATURE_SETS[feature_set]

    per_channel = {}
    total_charge_event = 0.0

    for col in TRACE_COLS:
        trace = parse_trace(row[col])
        feats = channel_features(trace)
        per_channel[col] = feats
        total_charge_event += feats["total_pe"]

    if total_charge_event <= 0:
        total_charge_event = 1.0

    per_feature = {name: {} for name in selected_features}

    for col in TRACE_COLS:
        feats = per_channel[col]

        for name in selected_features:
            if name == "pe_fraction":
                per_feature[name][col] = feats["total_pe"] / total_charge_event
            else:
                per_feature[name][col] = feats[name]

    maps = [
        make_4x4_map(per_feature[name])
        for name in selected_features
    ]

    return np.stack(maps, axis=0).astype(np.float32)


def dataframe_to_2d_arrays(df, feature_set="basic"):
    """
    Convert dataframe into arrays.

    Returns:
        X shape = (N_events, C, 4, 4)
        y shape = (N_events,)
    """

    X = np.stack(
        [event_to_tensor_4x4(row, feature_set=feature_set) for _, row in df.iterrows()],
        axis=0
    )

    y = df["IsThereMuon"].to_numpy(dtype=np.float32)

    return X, y


# ============================================================
# Normalization
# ============================================================

def normalize_2d_arrays_train_eval(X_train, X_eval, feature_names):
    """
    Normalize 2D tensors using only train-set information.

    Rules:
        total_pe     -> log1p / train scale
        max_trace    -> log1p / train scale
        pe_fraction  -> already dimensionless, keep as is
        time maps    -> divide by n_bins
    """

    X_train_n = X_train.astype(np.float32).copy()
    X_eval_n = X_eval.astype(np.float32).copy()

    norm_info = {
        "feature_names": list(feature_names),
        "normalization": {},
    }

    # infer n_bins from time-like variables if present
    time_like = ["first_time_bin", "mean_time_bin", "rms_time_bin", "last_time_bin", "time_of_max"]
    time_indices = [i for i, name in enumerate(feature_names) if name in time_like]

    if len(time_indices) > 0:
        # first_time encodes empty traces as n_bins, typically 100
        candidates = []
        for i in time_indices:
            candidates.append(float(np.max(X_train[:, i, :, :])))
        n_bins = max(candidates)
        if n_bins <= 0:
            n_bins = 1.0
    else:
        n_bins = 1.0

    norm_info["n_bins"] = float(n_bins)

    for i, name in enumerate(feature_names):
        if name in ["total_pe", "max_trace"]:
            X_train_log = np.log1p(X_train_n[:, i, :, :])
            X_eval_log = np.log1p(X_eval_n[:, i, :, :])

            scale = float(np.max(X_train_log))
            if scale <= 0:
                scale = 1.0

            X_train_n[:, i, :, :] = X_train_log / scale
            X_eval_n[:, i, :, :] = X_eval_log / scale

            norm_info["normalization"][name] = {
                "type": "log1p_global_train_scale",
                "scale": scale,
            }

        elif name == "pe_fraction":
            # Already dimensionless.
            X_train_n[:, i, :, :] = X_train_n[:, i, :, :]
            X_eval_n[:, i, :, :] = X_eval_n[:, i, :, :]

            norm_info["normalization"][name] = {
                "type": "identity",
            }

        elif name in time_like:
            X_train_n[:, i, :, :] = X_train_n[:, i, :, :] / n_bins
            X_eval_n[:, i, :, :] = X_eval_n[:, i, :, :] / n_bins

            norm_info["normalization"][name] = {
                "type": "divide_by_n_bins",
                "n_bins": float(n_bins),
            }

        else:
            # Fallback: standardize by max absolute train value.
            scale = float(np.max(np.abs(X_train_n[:, i, :, :])))
            if scale <= 0:
                scale = 1.0

            X_train_n[:, i, :, :] = X_train_n[:, i, :, :] / scale
            X_eval_n[:, i, :, :] = X_eval_n[:, i, :, :] / scale

            norm_info["normalization"][name] = {
                "type": "divide_by_max_abs",
                "scale": scale,
            }

    return X_train_n, X_eval_n, norm_info


def normalize_2d_arrays_eval(X, norm_info):
    """
    Normalize an evaluation tensor using stored train normalization.
    """

    X_n = X.astype(np.float32).copy()

    feature_names = norm_info["feature_names"]
    normalization = norm_info["normalization"]

    for i, name in enumerate(feature_names):
        rule = normalization[name]
        rule_type = rule["type"]

        if rule_type == "log1p_global_train_scale":
            scale = float(rule["scale"])
            if scale <= 0:
                scale = 1.0
            X_n[:, i, :, :] = np.log1p(X_n[:, i, :, :]) / scale

        elif rule_type == "identity":
            X_n[:, i, :, :] = X_n[:, i, :, :]

        elif rule_type == "divide_by_n_bins":
            n_bins = float(rule["n_bins"])
            if n_bins <= 0:
                n_bins = 1.0
            X_n[:, i, :, :] = X_n[:, i, :, :] / n_bins

        elif rule_type == "divide_by_max_abs":
            scale = float(rule["scale"])
            if scale <= 0:
                scale = 1.0
            X_n[:, i, :, :] = X_n[:, i, :, :] / scale

        else:
            raise ValueError(f"Unknown normalization rule: {rule_type}")

    return X_n


# ============================================================
# Training helpers
# ============================================================

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()

    total_loss = 0.0

    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)

        optimizer.zero_grad()

        logits = model(xb)
        loss = criterion(logits, yb)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * xb.size(0)

    return total_loss / len(loader.dataset)


def evaluate_loss(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            logits = model(xb)
            loss = criterion(logits, yb)

            total_loss += loss.item() * xb.size(0)

    return total_loss / len(loader.dataset)


def predict_probabilities(model, loader, device):
    model.eval()

    probs_all = []
    y_all = []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)

            logits = model(xb)
            probs = torch.sigmoid(logits)

            probs_all.append(probs.cpu().numpy())
            y_all.append(yb.numpy())

    y_all = np.concatenate(y_all)
    probs_all = np.concatenate(probs_all)

    return y_all, probs_all


def evaluate_metrics(model, loader, criterion, device):
    loss = evaluate_loss(model, loader, criterion, device)
    y_true, y_prob = predict_probabilities(model, loader, device)

    pr_auc = average_precision_score(y_true, y_prob)

    if len(np.unique(y_true)) > 1:
        roc_auc = roc_auc_score(y_true, y_prob)
    else:
        roc_auc = np.nan

    return loss, pr_auc, roc_auc, y_true, y_prob


# ============================================================
# Public train/test API
# ============================================================

def train(
    trace_sm_path,
    trace_bkg_path,
    model_save_path,
    adc_mhz=1000,
    base="pe",
    feature_set="basic",
    max_rows_sm=None,
    max_rows_bkg=None,
    random_state=42,
    test_size=0.2,
    batch_size=128,
    n_epochs=50,
    lr=1e-4,
    weight_decay=1e-4,
    base_filters=32,
    dropout=0.3,
    dropout2d=0.05,
    patience=8,
    use_pos_weight=True,
    pos_weight_factor=1.0
):
    """
    Train CNN2D TT model.

    Signal protocol:
        SM  : pe_threshold = 13
        BKG : pe_threshold = 1

    Best checkpoint is selected by validation PR-AUC.
    """

    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature_set={feature_set}. Available: {list(FEATURE_SETS)}")

    feature_names = FEATURE_SETS[feature_set]
    in_channels = len(feature_names)

    df_sm = build_tt_dataframe(
        trace_path=trace_sm_path,
        adc_mhz=adc_mhz,
        pe_threshold=13,
        pe_lim=np.inf,
        base=base
    )

    df_bkg = build_tt_dataframe(
        trace_path=trace_bkg_path,
        adc_mhz=adc_mhz,
        pe_threshold=1,
        pe_lim=np.inf,
        base=base
    )

    if max_rows_sm is not None:
        df_sm = df_sm.iloc[:max_rows_sm].copy()

    if max_rows_bkg is not None:
        df_bkg = df_bkg.iloc[:max_rows_bkg].copy()

    X_sm, y_sm = dataframe_to_2d_arrays(df_sm, feature_set=feature_set)
    X_bkg, y_bkg = dataframe_to_2d_arrays(df_bkg, feature_set=feature_set)

    X = np.concatenate([X_sm, X_bkg], axis=0)
    y = np.concatenate([y_sm, y_bkg], axis=0)

    print("=" * 90)
    print(f"Training CNN2D TT | ADC = {adc_mhz} MHz | feature_set = {feature_set}")
    print("=" * 90)
    print("df_sm :", df_sm.shape)
    print("df_bkg:", df_bkg.shape)
    print("X     :", X.shape)
    print("y     :", y.shape)
    print("Feature names:", feature_names)
    print("Class counts:")
    unique, counts = np.unique(y.astype(int), return_counts=True)
    for u, c in zip(unique, counts):
        print(f"  {u}: {c}")

    print("\nRaw tensor checks:")
    print("X min :", np.nanmin(X))
    print("X max :", np.nanmax(X))
    print("X mean:", np.nanmean(X))
    print("Any NaN:", np.isnan(X).any())
    print("Any inf:", np.isinf(X).any())

    if np.isnan(X).any():
        raise ValueError("NaN found in X.")

    if np.isinf(X).any():
        raise ValueError("Inf found in X.")

    X_tr, X_val, y_tr, y_val = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    X_tr_n, X_val_n, norm_info = normalize_2d_arrays_train_eval(
        X_train=X_tr,
        X_eval=X_val,
        feature_names=feature_names
    )

    train_ds = TensorDataset(
        torch.tensor(X_tr_n, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.float32)
    )

    val_ds = TensorDataset(
        torch.tensor(X_val_n, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.float32)
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=256,
        shuffle=False,
        drop_last=False
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MultiPMTCNN2D(
        in_channels=in_channels,
        base_filters=base_filters,
        dropout=dropout,
        dropout2d=dropout2d
    ).to(device)

    raw_pos_weight_value = float((y_tr == 0).sum() / (y_tr == 1).sum())
    pos_weight_value = float(pos_weight_factor * raw_pos_weight_value)

    if use_pos_weight:
        pos_weight = torch.tensor(pos_weight_value, dtype=torch.float32).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_pr_auc": [],
        "val_roc_auc": []
    }

    best_val_pr_auc = -np.inf
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(n_epochs):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device
        )

        val_loss, val_pr_auc, val_roc_auc, _, _ = evaluate_metrics(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device
        )

        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        history["val_pr_auc"].append(float(val_pr_auc))
        history["val_roc_auc"].append(float(val_roc_auc))

        print(
            f"ADC {adc_mhz} MHz | "
            f"Epoch {epoch+1:03d}/{n_epochs} | "
            f"train_loss={train_loss:.6f} | "
            f"val_loss={val_loss:.6f} | "
            f"val_PR_AUC={val_pr_auc:.6f} | "
            f"val_ROC_AUC={val_roc_auc:.6f}"
        )

        if val_pr_auc > best_val_pr_auc:
            best_val_pr_auc = val_pr_auc
            epochs_without_improvement = 0

            best_state = {
                "model_state_dict": copy.deepcopy(model.state_dict()),
                "norm_info": copy.deepcopy(norm_info),
                "history": copy.deepcopy(history),
                "best_val_pr_auc": float(best_val_pr_auc),
                "best_val_loss": float(val_loss),
                "best_val_roc_auc": float(val_roc_auc),
                "adc_mhz": adc_mhz,
                "base": base,
                "feature_set": feature_set,
                "feature_names": list(feature_names),
                "in_channels": in_channels,
                "base_filters": base_filters,
                "dropout": dropout,
                "dropout2d": dropout2d,
                "lr": lr,
                "weight_decay": weight_decay,
                "batch_size": batch_size,
                "n_epochs_requested": n_epochs,
                "patience": patience,
                "random_state": random_state,
                "test_size": test_size,
                "raw_pos_weight_value": raw_pos_weight_value,
                "pos_weight_factor": pos_weight_factor,
                "pos_weight_value": pos_weight_value,
                "use_pos_weight": use_pos_weight,
                "TRACE_COLS": TRACE_COLS,
                "FEATURE_SETS": FEATURE_SETS,
                "architecture": "MultiPMTCNN2D_4x4_multichannel_noBatchNorm",
                "input_shape": f"({in_channels}, 4, 4)",
                "train_counts": {
                    "n_sm": int((y == 1).sum()),
                    "n_bkg": int((y == 0).sum()),
                    "n_total": int(len(y))
                }
            }

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    torch.save(best_state, model_save_path)

    print("\nSaved best model to:")
    print(model_save_path)
    print(f"Best validation PR-AUC: {best_state['best_val_pr_auc']:.6f}")
    print(f"Best validation ROC-AUC: {best_state['best_val_roc_auc']:.6f}")
    print(f"Best validation loss: {best_state['best_val_loss']:.6f}")
    print(f"Architecture: {best_state['architecture']}")
    print(f"feature_set: {best_state['feature_set']}")
    print(f"use_pos_weight: {best_state['use_pos_weight']}")
    print(f"pos_weight_factor: {best_state.get('pos_weight_factor', 1.0)}")
    print(f"pos_weight_value: {best_state.get('pos_weight_value')}")


def _load_model_from_checkpoint(checkpoint, device):
    model = MultiPMTCNN2D(
        in_channels=checkpoint.get("in_channels", len(checkpoint.get("feature_names", []))),
        base_filters=checkpoint.get("base_filters", 32),
        dropout=checkpoint.get("dropout", 0.3),
        dropout2d=checkpoint.get("dropout2d", 0.05)
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])

    return model


def test(trace_test_path, model_save_path, batch_size=256):
    """
    Test trained CNN2D model on formal TT traces.

    Returns:
        y_true, y_prob, df_test
    """

    checkpoint = torch.load(
        model_save_path,
        map_location="cpu",
        weights_only=False
    )

    adc_mhz = checkpoint["adc_mhz"]
    base = checkpoint.get("base", "pe")
    feature_set = checkpoint.get("feature_set", "basic")
    norm_info = checkpoint["norm_info"]

    df_test = build_tt_dataframe(
        trace_path=trace_test_path,
        adc_mhz=adc_mhz,
        pe_threshold=1,
        pe_lim=np.inf,
        base=base
    )

    X_test, y_test = dataframe_to_2d_arrays(df_test, feature_set=feature_set)
    X_test_n = normalize_2d_arrays_eval(X_test, norm_info)

    test_ds = TensorDataset(
        torch.tensor(X_test_n, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.float32)
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = _load_model_from_checkpoint(
        checkpoint=checkpoint,
        device=device
    )

    y_true, y_prob = predict_probabilities(
        model=model,
        loader=test_loader,
        device=device
    )

    return y_true, y_prob, df_test


def predict_from_dataframe(df, model_save_path, batch_size=256):
    """
    Predict probabilities for an already built TT dataframe.
    """

    checkpoint = torch.load(
        model_save_path,
        map_location="cpu",
        weights_only=False
    )

    feature_set = checkpoint.get("feature_set", "basic")
    norm_info = checkpoint["norm_info"]

    X, y = dataframe_to_2d_arrays(df, feature_set=feature_set)
    X_n = normalize_2d_arrays_eval(X, norm_info)

    ds = TensorDataset(
        torch.tensor(X_n, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32)
    )

    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = _load_model_from_checkpoint(
        checkpoint=checkpoint,
        device=device
    )

    y_true, y_prob = predict_probabilities(
        model=model,
        loader=loader,
        device=device
    )

    return y_true, y_prob


def extract_embeddings_from_dataframe(df, model_save_path, batch_size=256):
    """
    Extract CNN2D embeddings for hybrid models.

    Returns:
        y_true, embeddings
    """

    checkpoint = torch.load(
        model_save_path,
        map_location="cpu",
        weights_only=False
    )

    feature_set = checkpoint.get("feature_set", "basic")
    norm_info = checkpoint["norm_info"]

    X, y = dataframe_to_2d_arrays(df, feature_set=feature_set)
    X_n = normalize_2d_arrays_eval(X, norm_info)

    ds = TensorDataset(
        torch.tensor(X_n, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32)
    )

    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = _load_model_from_checkpoint(
        checkpoint=checkpoint,
        device=device
    )

    model.eval()

    z_all = []
    y_all = []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            z = model.forward_features(xb)

            z_all.append(z.cpu().numpy())
            y_all.append(yb.numpy())

    z_all = np.concatenate(z_all, axis=0)
    y_all = np.concatenate(y_all, axis=0)

    return y_all, z_all
