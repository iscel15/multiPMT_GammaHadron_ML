"""Training utilities for reference-aware RingCNN-ST-B (4FF).

The architecture and trace representation are imported from RingCNN_ST.
The Notebook 8 SM/BKG provenance audit and nominal shower group split are
preserved. No independent test data are used. Checkpoints are written at
completed epoch boundaries. Use a distinct run_id for each experiment.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import random
import re
import time
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from . import RingCNN_ST as rst

DEFAULT_PRODUCTION = "100160TeV_025deg_4FF_180R175h_Black"
DEFAULT_SELECTION = "13petrain_13petest_500ns"
SUPPORTED_ADC = rst.SUPPORTED_ADC
SHOWER_COLUMNS = ["Nom_En", "Nom_Th", "Nom_X_C", "Nom_Y_C"]
METADATA_COLUMNS = ["IsThereMuon", "total_pe", "T_C", "X_T", "Y_T", *SHOWER_COLUMNS]
EXPECTED_TT250_COUNTS = (32699, 4709, 27990)
CHECKPOINT_VERSION = 1


def find_root(repo_root=None):
    root = Path(repo_root or Path.cwd()).expanduser().resolve()
    for p in (root, *root.parents):
        if (p / "dfs_feats").is_dir() and (p / "py_code" / "models").is_dir():
            return p
    raise FileNotFoundError("Repository root not found.")


def _adc(adc_mhz):
    if adc_mhz not in SUPPORTED_ADC:
        raise ValueError(f"ADC must be one of {SUPPORTED_ADC}.")
    return int(adc_mhz)


def _component(value, name):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError(f"Invalid {name}: {value!r}")
    return value


def get_dataset_path(adc_mhz, repo_root=None, production=DEFAULT_PRODUCTION,
                     selection=DEFAULT_SELECTION):
    adc = _adc(adc_mhz)
    root = find_root(repo_root)
    path = (root / "dfs_feats" / f"HAWCSim_array_TT{adc}" / "train" / "sm_bkg"
            / _component(production, "production") / _component(selection, "selection")
            / f"df_mPMT_TT{adc}_13bkg13smu_pe.parquet")
    if not path.is_file():
        raise FileNotFoundError(f"Combined training Parquet not found: {path}")
    return path


def get_model_directory(adc_mhz, repo_root=None, production=DEFAULT_PRODUCTION,
                        selection=DEFAULT_SELECTION, run_id="extended_v1"):
    """Return a versioned directory; never use the original 50-epoch folder."""
    adc = _adc(adc_mhz)
    return (find_root(repo_root) / "models_ML" / f"RingCNN_ST_B_TT{adc}_4FF"
            / _component(production, "production") / _component(selection, "selection")
            / "runs" / _component(run_id, "run_id"))


def _read_frame(path):
    return pd.read_parquet(path, columns=[*rst.PMT_COLUMNS, *METADATA_COLUMNS])


def recover_provenance(q_all, metadata, train_directory, *, adc_mhz, window_ns,
                       production, selection):
    """Verify exact concatenation order: sorted SM files, then sorted BKG files."""
    files = []
    for population, subdir in (("SM", "sm"), ("BKG", "bkg")):
        folder = train_directory / subdir / production / selection
        paths = sorted(folder.glob("*.parquet"))
        if not paths:
            raise FileNotFoundError(f"No source files: {folder}")
        files.extend((population, p) for p in paths)
    records, offset = [], 0
    for i, (population, path) in enumerate(files, 1):
        frame = _read_frame(path)
        if not frame.empty:
            stop = offset + len(frame)
            if stop > len(metadata):
                raise ValueError(f"Source population exceeds combined data: {path}")
            traces = rst.traces_from_dataframe(frame, adc_mhz=adc_mhz,
                                              window_ns=window_ns, sampled=True)
            np.testing.assert_array_equal(traces, q_all[offset:stop],
                                          err_msg=f"Trace mismatch: {path}")
            pd.testing.assert_frame_equal(
                frame[METADATA_COLUMNS].reset_index(drop=True),
                metadata.iloc[offset:stop][METADATA_COLUMNS].reset_index(drop=True),
                check_dtype=False, check_exact=True)
            records.append(pd.DataFrame({"population": population,
                                         "source_file": path.stem,
                                         "source_row": np.arange(len(frame), dtype=np.int64)}))
            offset = stop
            del traces
        if i % 50 == 0 or i == len(files):
            print(f"Verified source files: {i}/{len(files)}", flush=True)
    if offset != len(metadata) or not records:
        raise ValueError("Source rows do not reproduce the combined training dataset.")
    return pd.concat(records, ignore_index=True)


@dataclass
class PreparedData:
    q: np.ndarray
    metadata: pd.DataFrame
    train_idx: np.ndarray
    val_idx: np.ndarray
    trace_scale: float
    pos_weight: float
    fingerprint: str
    summary: dict
    dataset_path: Path


def build_group_split(y, groups, *, split_seed=15, n_splits=5, validation_fold=1,
                      frozen_indices=None):
    """One-based fold number. Optional frozen indices are verified, not regenerated."""
    if not 1 <= validation_fold <= n_splits or n_splits < 2:
        raise ValueError("Invalid validation fold or number of folds.")
    if np.unique(groups).size < n_splits:
        raise ValueError("Insufficient nominal shower groups.")
    if frozen_indices is None:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                        random_state=split_seed)
        train_idx, val_idx = list(splitter.split(np.zeros(len(y)), y, groups))[validation_fold-1]
    else:
        train_idx, val_idx = (np.asarray(i) for i in frozen_indices)
        if any(i.ndim != 1 or not np.issubdtype(i.dtype, np.integer)
               for i in (train_idx, val_idx)):
            raise ValueError("Frozen indices must be one-dimensional integers.")
    train_idx, val_idx = (np.asarray(i, dtype=np.int64) for i in (train_idx, val_idx))
    if not np.array_equal(np.sort(np.r_[train_idx, val_idx]), np.arange(len(y))):
        raise ValueError("Partition has missing, repeated or out-of-range station indices.")
    if np.intersect1d(groups[train_idx], groups[val_idx]).size:
        raise ValueError("Overlapping nominal shower groups.")
    if any(set(np.unique(y[i])) != {0, 1} for i in (train_idx, val_idx)):
        raise ValueError("Both classes must occur in each partition.")
    return train_idx, val_idx


def _fingerprint(q, metadata):
    # Hash trace values and ordered physical/source metadata (no partition column).
    h = hashlib.sha256()
    h.update(str(q.shape).encode())
    h.update(str(q.dtype).encode())
    h.update(memoryview(np.ascontiguousarray(q)).cast("B"))
    h.update(pd.util.hash_pandas_object(metadata, index=False).to_numpy().tobytes())
    h.update(json.dumps(list(metadata.columns)).encode())
    return h.hexdigest()


def prepare_data(adc_mhz, *, repo_root=None, production=DEFAULT_PRODUCTION,
                 selection=DEFAULT_SELECTION, window_ns=500, min_st_dist=0,
                 max_st_dist=700, pe_min=13, split_seed=15, n_splits=5,
                 validation_fold=1, reference_checkpoint=None,
                 reuse_reference_split=True, expected_counts=None):
    """Audit training data, recover provenance and construct a group-disjoint split.

    With standard TT250 settings, reuse the original Notebook 8 split if its
    checkpoint exists. Verify its validation rows against the cached metadata
    when available. Other frequencies use the same nominal grouping algorithm.
    """
    adc = _adc(adc_mhz)
    if window_ns != 500:
        raise ValueError("The current production is defined for a 500 ns window.")
    if not (np.isfinite([min_st_dist, max_st_dist, pe_min]).all()
            and 0 <= min_st_dist <= max_st_dist and pe_min >= 0):
        raise ValueError("Invalid physical station cuts.")
    root = find_root(repo_root)
    path = get_dataset_path(adc, root, production, selection)
    frame = _read_frame(path)
    q_all = rst.traces_from_dataframe(frame, adc_mhz=adc, window_ns=window_ns, sampled=True)
    metadata = frame[METADATA_COLUMNS].reset_index(drop=True).copy()
    metadata.insert(0, "parquet_row", np.arange(len(metadata), dtype=np.int64))
    del frame
    if not metadata.IsThereMuon.isin([0, 1]).all():
        raise ValueError("Invalid station labels.")
    if not np.isfinite(metadata[METADATA_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite physical metadata.")
    if (metadata.total_pe < 0).any():
        raise ValueError("Negative total_pe.")
    source = recover_provenance(q_all, metadata, path.parents[3], adc_mhz=adc,
                                window_ns=window_ns, production=production, selection=selection)
    metadata = pd.concat([metadata, source], axis=1)
    metadata["shower_group"] = pd.factorize(pd.MultiIndex.from_frame(metadata[SHOWER_COLUMNS]),
                                             sort=False)[0].astype(np.int64)
    mask = (metadata.T_C.between(min_st_dist, max_st_dist, inclusive="both")
            & (metadata.total_pe >= pe_min)).to_numpy()
    q = np.ascontiguousarray(q_all[mask])
    metadata = metadata.loc[mask].reset_index(drop=True).copy()
    del q_all, source
    y = metadata.IsThereMuon.to_numpy(dtype=np.int64)
    groups = metadata.shower_group.to_numpy(dtype=np.int64)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Both classes are required after station selection.")
    charge = q.sum(axis=(1, 2), dtype=np.float64)
    if np.any(charge <= 0):
        raise ValueError("Zero-charge selected stations.")
    metadata["trace_total_pe"] = charge
    counts = (len(y), int((y == 1).sum()), int((y == 0).sum()))
    standard = (production == DEFAULT_PRODUCTION and selection == DEFAULT_SELECTION
                and (min_st_dist, max_st_dist, pe_min) == (0, 700, 13))
    if expected_counts is None and standard and adc == 250:
        expected_counts = EXPECTED_TT250_COUNTS
    if expected_counts is not None and counts != tuple(expected_counts):
        raise ValueError(f"Selected population mismatch: {counts} != {expected_counts}")
    frozen = None
    if reference_checkpoint is not None and not reuse_reference_split:
        raise ValueError("Explicit reference checkpoint requires reuse_reference_split=True.")
    if reuse_reference_split and reference_checkpoint is None and standard and adc == 250 \
            and (split_seed, n_splits, validation_fold) == (15, 5, 1):
        name = f"RingCNN_ST_B_TT{adc}_4FF"
        candidate = root / "models_ML" / name / production / selection / f"model_{name}.pt"
        if candidate.is_file():
            reference_checkpoint = candidate
        else:
            warnings.warn("Original TT250 checkpoint absent; reconstructing fold 1 from nominal groups.")
    ref_path = None
    if reference_checkpoint is not None:
        ref_path = Path(reference_checkpoint).expanduser().resolve()
        ckpt = torch.load(ref_path, map_location="cpu", weights_only=True)
        if ckpt["adc_mhz"] != adc or ckpt["window_ns"] != window_ns:
            raise ValueError("Reference checkpoint ADC/window mismatch.")
        frozen = (ckpt["train_idx"], ckpt["val_idx"])
    train_idx, val_idx = build_group_split(y, groups, split_seed=split_seed,
                                           n_splits=n_splits, validation_fold=validation_fold,
                                           frozen_indices=frozen)
    fingerprint = _fingerprint(q, metadata)
    if ref_path is not None:
        if "dataset_fingerprint" in ckpt and ckpt["dataset_fingerprint"] != fingerprint:
            raise ValueError("Reference data fingerprint mismatch.")
        reference_predictions = ref_path.parent / "validation_predictions.parquet"
        if reference_predictions.is_file():
            old = pd.read_parquet(reference_predictions, columns=list(metadata.columns))
            pd.testing.assert_frame_equal(old.reset_index(drop=True),
                metadata.iloc[val_idx].reset_index(drop=True), check_dtype=False, check_exact=True)
        elif "dataset_fingerprint" not in ckpt:
            warnings.warn("Legacy split indices verified for group disjointness; cached validation metadata absent.")
        print(f"Frozen split recovered: {ref_path}")
    # Compute the training maximum in chunks rather than duplicating all traces.
    max_charge_bin = max(float(q[train_idx[i:i+1024]].max()) for i in range(0, len(train_idx), 1024))
    scale = float(np.log1p(np.float32(max_charge_bin)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid training normalization.")
    if ref_path is not None and not np.isclose(scale, float(ckpt["trace_scale"]), rtol=1e-7, atol=0):
        raise ValueError("Reference normalization mismatch.")
    pos_weight = float((y[train_idx] == 0).sum() / (y[train_idx] == 1).sum())
    metadata["partition"] = "training"
    metadata.loc[val_idx, "partition"] = "validation"
    def stats(i):
        return dict(stations=len(i), muon_positive=int((y[i] == 1).sum()),
                    muon_negative=int((y[i] == 0).sum()), groups=int(np.unique(groups[i]).size))
    summary = dict(selected_stations=len(y), rejected_stations=int((~mask).sum()),
                   nominal_groups=int(np.unique(groups).size), training=stats(train_idx),
                   validation=stats(val_idx), positive_weight=pos_weight, trace_scale=scale,
                   trace_pe_agreement=float(np.isclose(charge, metadata.total_pe, atol=1e-5, rtol=0).mean()),
                   max_trace_pe_error=float(np.abs(charge-metadata.total_pe.to_numpy()).max()),
                   reference_checkpoint=str(ref_path) if ref_path else None)
    print(json.dumps(summary, indent=2), flush=True)
    return PreparedData(q, metadata, train_idx, val_idx, scale, pos_weight,
                        fingerprint, summary, path)


def build_dataloaders(data, *, batch_size, device, seed, chunk_size=1024):
    """Build CPU tensors in chunks; fit no statistics on validation data."""
    def dataset(indices):
        n, t = len(indices), data.q.shape[-1]
        ring = torch.empty((n, 2, 6, t), dtype=torch.float32)
        center = torch.empty((n, 2, t), dtype=torch.float32)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            r, c = rst.make_inputs(data.q[indices[start:end]], scale=data.trace_scale)
            if not torch.isfinite(r).all() or not torch.isfinite(c).all():
                raise ValueError("Nonfinite normalized trace inputs.")
            relative = r[:, 1].sum((1, 2)) + c[:, 1].sum(1)
            torch.testing.assert_close(relative, torch.ones_like(relative), atol=1e-6, rtol=1e-5)
            ring[start:end], center[start:end] = r, c
        m = data.metadata.iloc[indices]
        return TensorDataset(ring, center,
            torch.from_numpy(m.IsThereMuon.to_numpy(dtype=np.float32, copy=True)),
            torch.from_numpy(m.parquet_row.to_numpy(dtype=np.int64, copy=True)))
    generator = torch.Generator().manual_seed(seed)
    # Match Notebook 8: validation uses the global torch RNG for the iterator seed.
    kw = dict(batch_size=batch_size, drop_last=False, num_workers=0,
              pin_memory=device.type == "cuda")
    return (DataLoader(dataset(data.train_idx), shuffle=True, generator=generator, **kw),
            DataLoader(dataset(data.val_idx), shuffle=False, **kw), generator)


def compute_classification_metrics(labels, scores, target_fpr=0.03):
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    if labels.ndim != 1 or labels.shape != scores.shape or set(np.unique(labels)) != {0, 1}:
        raise ValueError("Expected matching binary labels and scores with both classes.")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Invalid sigmoid scores.")
    precision, recall, _ = precision_recall_curve(labels, scores)
    fpr, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    feasible = np.flatnonzero(fpr <= target_fpr)
    i = feasible[np.argmax(tpr[feasible])]
    return dict(PR_AUC=float(auc(recall, precision)), ROC_AUC=float(roc_auc_score(labels, scores)),
                TPR_at_target_FPR=float(tpr[i]), FPR_at_target=float(fpr[i]),
                Threshold_at_target_FPR=float(thresholds[i]),
                TPR_at_08=float(np.mean(scores[labels == 1] >= .8)),
                FPR_at_08=float(np.mean(scores[labels == 0] >= .8)))


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total = 0.0
    for ring, center, labels, _ in loader:
        ring, center, labels = (x.to(device, non_blocking=True) for x in (ring, center, labels))
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(ring, center), labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss.")
        loss.backward()
        optimizer.step()
        total += loss.item() * len(labels)
    return total / len(loader.dataset)


@torch.inference_mode()
def evaluate_model(model, loader, criterion, device, target_fpr=0.03):
    model.eval()
    total, ys, ps, rows = 0.0, [], [], []
    for ring, center, labels, row in loader:
        ring, center, labels = (x.to(device, non_blocking=True) for x in (ring, center, labels))
        logits = model(ring, center)
        loss = criterion(logits, labels)
        if not torch.isfinite(loss) or not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite validation output.")
        total += loss.item() * len(labels)
        ys.append(labels.cpu().numpy()); ps.append(torch.sigmoid(logits).cpu().numpy()); rows.append(row.numpy())
    y, p, ids = map(np.concatenate, (ys, ps, rows))
    metrics = compute_classification_metrics(y, p, target_fpr)
    metrics["Loss"] = total / len(loader.dataset)
    return metrics, y, p, ids


def _atomic(path, writer):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        writer(tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _save_pt(payload, path):
    _atomic(path, lambda p: torch.save(payload, p))


def _save_json(payload, path):
    _atomic(path, lambda p: p.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8"))


def _cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _rng_state(generator, device):
    np_state = np.random.get_state()
    return dict(python=random.getstate(), numpy=(np_state[0], np_state[1].tolist(),
                int(np_state[2]), int(np_state[3]), float(np_state[4])),
                torch=torch.get_rng_state(), loader=generator.get_state(),
                cuda=torch.cuda.get_rng_state_all() if device.type == "cuda" else [])


def _restore_rng(state, generator, device):
    random.setstate(state["python"])
    name, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(state["torch"])
    generator.set_state(state["loader"])
    if device.type == "cuda":
        torch.cuda.set_rng_state_all(state["cuda"])


def plot_learning_curves(history, *, best_epoch, baseline, target_fpr, adc_mhz,
                         save_dir, style_path=None, show=True):
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    with mpl.rc_context():
        if style_path is not None:
            plt.style.use(str(style_path))
        mpl.rcParams.update({"text.usetex": False, "font.family": "DejaVu Serif",
                             "mathtext.fontset": "dejavuserif"})
        fig, axes = plt.subplots(2, 2, figsize=(15, 10), layout="constrained")
        a, b, c, d = axes.ravel()
        a.plot(history.index, history.Train_loss, label="Training")
        a.plot(history.index, history.Validation_loss, label="Validation")
        a.set(title="Weighted binary cross-entropy", ylabel="Loss"); a.legend()
        b.plot(history.index, history.PR_AUC, label="Validation PR-AUC")
        b.axhline(baseline, color="gray", linestyle="--", label="Class-fraction baseline")
        b.scatter(best_epoch, history.loc[best_epoch, "PR_AUC"], color="black", zorder=5)
        b.set(title="Precision-recall performance", ylabel="PR-AUC"); b.legend()
        c.plot(history.index, history.ROC_AUC); c.axhline(.5, color="gray", linestyle="--")
        c.set(title="ROC performance", ylabel="ROC-AUC")
        d.plot(history.index, 100*history.TPR_at_target_FPR, label=f"FPR ≤ {target_fpr:.1%}")
        d.set(title="Muon identification efficiency", ylabel="TPR [%]"); d.legend()
        for ax in axes.ravel():
            ax.axvline(best_epoch, color="black", linestyle=":", alpha=.8)
            ax.set_xlabel("Epoch"); ax.minorticks_on(); ax.grid(alpha=.15)
            ax.tick_params(which="both", top=True, right=True)
        fig.suptitle(f"RingCNN-ST-B | Learning Curves (TT{adc_mhz})", fontsize=22)
        for ext in ("png", "pdf"):
            fig.savefig(Path(save_dir) / f"learning_curves.{ext}", dpi=300, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)


def train(adc_mhz=250, *, repo_root=None, production=DEFAULT_PRODUCTION,
          selection=DEFAULT_SELECTION, run_id="extended_v1", max_epochs=150,
          patience=20, batch_size=64, learning_rate=1e-3, weight_decay=1e-4,
          dropout=.2, use_scheduler=True, scheduler_patience=6, scheduler_factor=.5,
          min_lr=1e-6, target_fpr=.03, seed=42, split_seed=15, n_splits=5,
          validation_fold=1, min_st_dist=0, max_st_dist=700, pe_min=13,
          window_ns=500, reuse_reference_split=True, reference_checkpoint=None,
          expected_counts=None, device=None, deterministic=False, resume=False,
          overwrite=False, plot=True, show=True):
    """Train on SM/BKG only; select best epoch by validation trapezoidal PR-AUC.

    resume=True restores the latest completed epoch, optimizer, scheduler,
    best weights, RNGs and early-stopping counter. All settings except the
    maximum epoch limit must match. The original 50-epoch model is untouched.
    Resume on the same device/software stack; no cross-platform bitwise guarantee.
    """
    adc = _adc(adc_mhz)
    for name, val, lower in (("max_epochs", max_epochs, 1), ("patience", patience, 1),
                             ("batch_size", batch_size, 1), ("scheduler_patience", scheduler_patience, 0)):
        if not isinstance(val, int) or val < lower:
            raise ValueError(f"Invalid {name}.")
    if not (np.isfinite([learning_rate, weight_decay, dropout, scheduler_factor, min_lr, target_fpr]).all()
            and learning_rate > 0 and weight_decay >= 0 and 0 <= dropout < 1
            and 0 < scheduler_factor < 1 and 0 < min_lr <= learning_rate and 0 < target_fpr < 1):
        raise ValueError("Invalid optimization hyperparameters.")
    if overwrite:
        raise ValueError("Overwrite is disabled. Use a new run_id or resume=True.")
    root = find_root(repo_root)
    directory = get_model_directory(adc, root, production, selection, run_id)
    name = f"RingCNN_ST_B_TT{adc}_4FF"
    best_path = directory / f"model_{name}.pt"
    last_path = directory / "last_checkpoint.pt"
    if resume:
        if not last_path.is_file():
            raise FileNotFoundError(f"No resumable checkpoint: {last_path}")
        previous = torch.load(last_path, map_location="cpu", weights_only=True)
    else:
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"Run already exists: {directory}. Use resume=True or a new run_id.")
        previous = None
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if dev.type not in ("cpu", "cuda") or (dev.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"Unavailable/unsupported device: {dev}")
    if dev.type == "cuda":
        dev = torch.device("cuda", dev.index if dev.index is not None else torch.cuda.current_device())
    # Freeze all scientifically relevant configuration except the epoch budget.
    config = dict(model_name=name, run_id=run_id, adc_mhz=adc, production=production, selection=selection,
        max_epochs=max_epochs, patience=patience, batch_size=batch_size, learning_rate=float(learning_rate),
        weight_decay=float(weight_decay), dropout=float(dropout), use_scheduler=bool(use_scheduler),
        scheduler_patience=scheduler_patience, scheduler_factor=float(scheduler_factor), min_lr=float(min_lr),
        target_fpr=float(target_fpr), seed=seed, split_seed=split_seed, n_splits=n_splits,
        validation_fold=validation_fold, min_st_dist=float(min_st_dist), max_st_dist=float(max_st_dist),
        pe_min=float(pe_min), window_ns=window_ns, deterministic=bool(deterministic), device=str(dev),
        torch_version=str(torch.__version__), sklearn_version=sklearn.__version__,
        numpy_version=np.__version__, pandas_version=pd.__version__,
        architecture_sha256=hashlib.sha256(Path(rst.__file__).read_bytes()).hexdigest(),
        training_module_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        cpu_threads=torch.get_num_threads(), cuda_device_count=torch.cuda.device_count() if dev.type=="cuda" else 0,
        cuda_device_name=torch.cuda.get_device_name(dev) if dev.type=="cuda" else None,
        selection_metric="Validation trapezoidal PR-AUC", optimizer="AdamW", loss="Weighted BCEWithLogitsLoss")
    if previous is not None:
        if previous.get("checkpoint_version") != CHECKPOINT_VERSION:
            raise ValueError("Incompatible checkpoint version.")
        old_config = previous["training_configuration"]
        if {k:v for k,v in config.items() if k!="max_epochs"} != {k:v for k,v in old_config.items() if k!="max_epochs"}:
            raise ValueError("Resume configuration or software environment differs from checkpoint.")
        if max_epochs < old_config["max_epochs"]:
            raise ValueError("Resume cannot reduce the original epoch budget.")
        if previous["epochs_without_improvement"] >= patience and max_epochs > old_config["max_epochs"]:
            raise ValueError("Early stopping was reached; start a new experiment for further training.")
        # Reuse the exact stored split; the full data fingerprint is checked below.
        reference_checkpoint, reuse_reference_split = last_path, True
    print(f"RingCNN-ST-B | TT{adc} | {dev} | {run_id}", flush=True)
    data = prepare_data(adc, repo_root=root, production=production, selection=selection,
        window_ns=window_ns, min_st_dist=min_st_dist, max_st_dist=max_st_dist, pe_min=pe_min,
        split_seed=split_seed, n_splits=n_splits, validation_fold=validation_fold,
        reference_checkpoint=reference_checkpoint, reuse_reference_split=reuse_reference_split,
        expected_counts=expected_counts)
    if previous is not None and previous["dataset_fingerprint"] != data.fingerprint:
        raise ValueError("Training dataset differs from resumable checkpoint.")
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    train_loader, val_loader, generator = build_dataloaders(data, batch_size=batch_size, device=dev, seed=seed)
    # Raw traces are no longer needed after the normalized tensors are built.
    n_time_bins = data.q.shape[-1]
    data.q = None
    model = rst.RingCNNST(dropout=dropout).to(dev)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([data.pos_weight], dtype=torch.float32, device=dev))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=scheduler_factor,
                 patience=scheduler_patience, threshold=0., threshold_mode="abs", min_lr=min_lr)
                 if use_scheduler else None)
    directory.mkdir(parents=True, exist_ok=True)
    config_payload = dict(config)
    _save_json(config_payload, directory / "training_configuration.json")
    _save_json(data.summary, directory / "dataset_summary.json")
    # Source identity and split manifest are useful for downstream hybrid models.
    _atomic(directory / "station_partitions.parquet", lambda p: data.metadata.to_parquet(p, index=False))
    history, best_state, best_metrics = [], None, None
    best_epoch, best_pr_auc, stale, start_epoch = 0, -float("inf"), 0, 1
    common = dict(checkpoint_version=CHECKPOINT_VERSION, model_name=name, run_id=run_id,
        adc_mhz=adc, window_ns=window_ns, n_time_bins=n_time_bins, dropout=float(dropout),
        embedding_dim=int(model.embedding_dim), pos_weight=data.pos_weight,
        pmt_columns=list(rst.PMT_COLUMNS), trace_scale=data.trace_scale,
        train_idx=data.train_idx.tolist(), val_idx=data.val_idx.tolist(),
        training_configuration=config_payload, dataset_fingerprint=data.fingerprint)
    def inference_payload():
        return dict(common, model_state_dict=best_state, best_epoch=best_epoch,
                    best_pr_auc=best_pr_auc, validation_metrics=best_metrics)
    if previous is not None:
        model.load_state_dict(previous["model_state_dict"], strict=True)
        optimizer.load_state_dict(previous["optimizer_state_dict"])
        if scheduler is not None:
            scheduler.load_state_dict(previous["scheduler_state_dict"])
        best_state = previous["best_model_state_dict"]
        best_epoch, best_pr_auc = previous["best_epoch"], previous["best_pr_auc"]
        best_metrics, stale = previous["validation_metrics"], previous["epochs_without_improvement"]
        history = list(previous["history"])
        start_epoch = previous["epoch"] + 1
        if len(history) != start_epoch-1:
            raise ValueError("Checkpoint history/epoch mismatch.")
        _save_pt(inference_payload(), best_path)  # repair a missing/stale best export
        _restore_rng(previous["rng_state"], generator, dev)
        print(f"Resuming after epoch {start_epoch-1}; best epoch {best_epoch}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(" Epoch | Train loss |   Val loss |    PR-AUC |   ROC-AUC | TPR@target |   FPR@target |        LR |     sec")
    stop_reason = "early_stopping" if stale >= patience else "maximum_epochs"
    epoch_range = range(start_epoch, max_epochs+1) if stale < patience else range(0)
    for epoch in epoch_range:
        start = time.perf_counter()
        lr_used = float(optimizer.param_groups[0]["lr"])
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, dev)
        metrics, _, _, _ = evaluate_model(model, val_loader, criterion, dev, target_fpr)
        improved = metrics["PR_AUC"] > best_pr_auc
        if improved:
            best_pr_auc, best_epoch = metrics["PR_AUC"], epoch
            best_state, best_metrics, stale = _cpu_state(model), dict(metrics), 0
        else:
            stale += 1
        if scheduler is not None:
            scheduler.step(metrics["PR_AUC"])
        elapsed = time.perf_counter()-start
        history.append(dict(Epoch=epoch, Train_loss=train_loss, Validation_loss=metrics["Loss"],
            **{k:v for k,v in metrics.items() if k!="Loss"}, Learning_rate=lr_used,
            Next_learning_rate=float(optimizer.param_groups[0]["lr"]), Epoch_time_s=elapsed))
        # Persist the complete last state before the convenience best export.
        # An interruption between epochs can lose at most the unfinished epoch.
        last = dict(common, epoch=epoch, model_state_dict=_cpu_state(model),
                    optimizer_state_dict=optimizer.state_dict(),
                    scheduler_state_dict=scheduler.state_dict() if scheduler is not None else None,
                    best_model_state_dict=best_state, best_epoch=best_epoch, best_pr_auc=best_pr_auc,
                    validation_metrics=best_metrics, epochs_without_improvement=stale,
                    history=history, rng_state=_rng_state(generator, dev))
        _save_pt(last, last_path)
        if improved:
            _save_pt(inference_payload(), best_path)
        _atomic(directory / "training_history.csv", lambda p: pd.DataFrame(history).to_csv(p, index=False))
        print(f"{epoch:6d} | {train_loss:10.6f} | {metrics['Loss']:10.6f} | {metrics['PR_AUC']:9.6f} | "
              f"{metrics['ROC_AUC']:9.6f} | {metrics['TPR_at_target_FPR']:10.4%} | "
              f"{metrics['FPR_at_target']:12.4%} | {lr_used:9.2e} | {elapsed:7.2f}"
              + (" *" if improved else ""), flush=True)
        if stale >= patience:
            stop_reason = "early_stopping"
            break
    if best_state is None:
        raise RuntimeError("No completed validation epoch.")
    model.load_state_dict(best_state, strict=True)
    final_metrics, y, p, rows = evaluate_model(model, val_loader, criterion, dev, target_fpr)
    validation = data.metadata.iloc[data.val_idx].reset_index(drop=True).copy()
    np.testing.assert_array_equal(rows, validation.parquet_row.to_numpy())
    np.testing.assert_array_equal(y, validation.IsThereMuon.to_numpy())
    np.testing.assert_allclose(final_metrics["PR_AUC"], best_pr_auc, rtol=1e-6, atol=1e-7)
    validation["Pmu_ringcnn"] = p
    validation["Predicted_muon_08"] = (p >= .8).astype(np.int8)
    _save_pt(inference_payload(), best_path)
    _atomic(directory / "validation_predictions.parquet", lambda path: validation.to_parquet(path, index=False))
    training_history = pd.DataFrame(history).set_index("Epoch")
    summary = dict(best_epoch=best_epoch, completed_epochs=len(history), best_pr_auc=best_pr_auc,
                   stop_reason=stop_reason, validation_baseline=float(y.mean()),
                   validation_metrics={k:(v if np.isfinite(v) else None) for k,v in final_metrics.items()})
    _save_json(summary, directory / "training_summary.json")
    if plot:
        style = next((p for p in (root / "gamma_hadron_discrimination" / "plots.mplstyle",
                                  root / "plots.mplstyle") if p.is_file()), None)
        plot_learning_curves(training_history, best_epoch=best_epoch, baseline=float(y.mean()),
                             target_fpr=target_fpr, adc_mhz=adc, save_dir=directory,
                             style_path=style, show=show)
    print(f"Best epoch: {best_epoch}/{len(history)} | PR-AUC: {best_pr_auc:.6f} | {stop_reason}")
    print(f"Best model: {best_path}\nLast checkpoint: {last_path}")
    return dict(model=model, model_directory=directory, checkpoint_path=best_path,
                last_checkpoint_path=last_path, training_history=training_history,
                validation_predictions=validation, summary=summary, configuration=config_payload)
