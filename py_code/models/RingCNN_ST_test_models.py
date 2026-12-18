"""Frozen RingCNN-ST-B inference for the TT1000, TT250 and TT125 benchmarks.

Preserve every station, its source-file stem and original row index. Use
ADC-sampled traces and the training-only normalization stored in the best
checkpoint. Physical cuts and classification metrics belong to Notebooks
5 and 6. Optional embeddings are stored separately from the score table.
No training, calibration or selection on the independent populations.
"""
from pathlib import Path
import hashlib
import json
import os
import time
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch

from . import RingCNN_ST as rst
from .RingCNN_ST_train_models import (
    DEFAULT_PRODUCTION, DEFAULT_SELECTION, SUPPORTED_ADC,
    CHECKPOINT_VERSION, find_root, get_model_directory, _adc, _component,
)

SCORE_COLUMN = "Pmu_ringcnn"
POPULATIONS = ("test_protons", "test_gammas", "test_protons_SMONLY")
REQUIRED_METADATA = ("IsThereMuon", "total_pe", "T_C", "Nom_En", "Nom_Th")
OPTIONAL_METADATA = ("X_T", "Y_T", "R_T", "Nom_X_C", "Nom_Y_C", "frac_mu")
ID_COLUMNS = ["source_file", "station_index"]


def model_name(adc_mhz):
    return f"RingCNN_ST_B_TT{_adc(adc_mhz)}_4FF"


def get_prediction_root(adc_mhz, repo_root=None, run_id="extended_v1"):
    root = find_root(repo_root) / "output_files_ML" / model_name(adc_mhz)
    return root if run_id is None else root / "runs" / _component(run_id, "run_id")


def get_checkpoint_path(adc_mhz, repo_root=None, production=DEFAULT_PRODUCTION,
                        selection=DEFAULT_SELECTION, run_id="extended_v1"):
    root = find_root(repo_root)
    name = model_name(adc_mhz)
    if run_id is None:
        directory = root / "models_ML" / name / _component(production, "production") / _component(selection, "selection")
    else:
        directory = get_model_directory(adc_mhz, root, production, selection, run_id)
    return directory / f"model_{name}.pt"


def _device(device=None):
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if dev.type not in ("cpu", "cuda") or (dev.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"Unsupported or unavailable device: {dev}")
    return dev


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_model(checkpoint_path, *, expected_adc_mhz=None, expected_run_id=None,
               expected_production=None, expected_selection=None, device=None,
               require_completed=True):
    """Load the best inference export; never use the last optimizer state."""
    path = Path(checkpoint_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Best model not found: {path}")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    adc = _adc(ck["adc_mhz"])
    if ck["model_name"] != model_name(adc) or path.name != f"model_{model_name(adc)}.pt":
        raise ValueError("Checkpoint model identity mismatch.")
    if expected_adc_mhz is not None and adc != _adc(expected_adc_mhz):
        raise ValueError("Checkpoint ADC mismatch.")
    if "optimizer_state_dict" in ck or "best_model_state_dict" in ck:
        raise ValueError("Use the best inference export, not last_checkpoint.pt.")
    if tuple(ck["pmt_columns"]) != rst.PMT_COLUMNS:
        raise ValueError("Checkpoint PMT ordering mismatch.")
    if ck["n_time_bins"] != rst.expected_bins(adc, ck["window_ns"]):
        raise ValueError("Checkpoint temporal dimension mismatch.")
    scale = float(ck["trace_scale"])
    dropout = float(ck["dropout"])
    if not np.isfinite(scale) or scale <= 0 or not 0 <= dropout < 1:
        raise ValueError("Invalid checkpoint normalization or dropout.")
    if not isinstance(ck["best_epoch"], int) or ck["best_epoch"] < 1 or not 0 <= float(ck["best_pr_auc"]) <= 1:
        raise ValueError("Invalid best-epoch metadata.")
    config = ck.get("training_configuration", {})
    if expected_run_id is not None:
        if ck.get("run_id") != expected_run_id or ck.get("checkpoint_version") != CHECKPOINT_VERSION:
            raise ValueError("Versioned checkpoint identity mismatch.")
    for field, value in (("production", expected_production), ("selection", expected_selection)):
        if value is not None and (field in config or expected_run_id is not None) and config.get(field) != value:
            raise ValueError(f"Checkpoint {field} mismatch.")
    architecture_hash = config.get("architecture_sha256")
    if architecture_hash is not None and architecture_hash != _sha256(rst.__file__):
        raise ValueError("RingCNN_ST.py differs from the training architecture source.")
    if require_completed and ck.get("run_id") is not None:
        summary_path = path.parent / "training_summary.json"
        if not summary_path.is_file():
            raise RuntimeError("Training has not finalized: training_summary.json is missing.")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        last = torch.load(path.parent / "last_checkpoint.pt", map_location="cpu", weights_only=True)
        if (summary.get("stop_reason") not in ("maximum_epochs", "early_stopping")
            or summary.get("completed_epochs") != last.get("epoch")
            or summary.get("best_epoch") != ck["best_epoch"]
            or last.get("best_epoch") != ck["best_epoch"]
            or summary.get("best_pr_auc") != ck["best_pr_auc"]
            or last.get("best_pr_auc") != ck["best_pr_auc"]
            or last.get("dataset_fingerprint") != ck.get("dataset_fingerprint")):
            raise RuntimeError("Training summary and checkpoint states disagree. Finish training first.")
        best = last["best_model_state_dict"]
        if best.keys() != ck["model_state_dict"].keys() or any(
                not torch.equal(value, ck["model_state_dict"][key]) for key, value in best.items()):
            raise RuntimeError("Best export and last checkpoint disagree.")
        del last, best
    model = rst.RingCNNST(dropout=dropout)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    if model.embedding_dim != ck["embedding_dim"] or not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Invalid model parameters or embedding dimension.")
    model.to(_device(device)).eval()
    metadata = {k: v for k, v in ck.items() if k not in ("model_state_dict", "train_idx", "val_idx")}
    metadata["checkpoint_path"] = str(path)
    metadata["checkpoint_sha256"] = _sha256(path)
    return model, metadata


@torch.inference_mode()
def _predict_arrays(frame, model, metadata, *, batch_size=64, embeddings=False):
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if model.training:
        raise ValueError("Call model.eval() before inference.")
    if frame.empty or not frame.columns.is_unique:
        raise ValueError("Expected a nonempty frame with unique columns.")
    dev = next(model.parameters()).device
    scores, latent = [], []
    for start in range(0, len(frame), batch_size):
        q = rst.traces_from_dataframe(frame.iloc[start:start+batch_size],
            adc_mhz=metadata["adc_mhz"], window_ns=metadata["window_ns"], sampled=True)
        ring, center = rst.make_inputs(q, scale=metadata["trace_scale"])
        ring, center = ring.to(dev), center.to(dev)
        if embeddings:
            z = model.encode(ring, center)
            p = torch.sigmoid(model.head(z).squeeze(-1))
            latent.append(z.cpu().numpy())
        else:
            p = model.predict_scores(ring, center)
        scores.append(p.cpu().numpy())
    p = np.concatenate(scores).astype(np.float32, copy=False)
    if p.shape != (len(frame),) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid station scores.")
    z = np.concatenate(latent).astype(np.float32, copy=False) if embeddings else None
    if z is not None and (z.shape != (len(frame), model.embedding_dim) or not np.isfinite(z).all()):
        raise ValueError("Invalid latent representation.")
    return p, z


def extract_embeddings(frame, model, metadata, *, batch_size=64):
    """Return the 128-dimensional embedding in the supplied row order."""
    return _predict_arrays(frame, model, metadata, batch_size=batch_size, embeddings=True)[1]


def predict_dataframe(frame, model, metadata, *, source_file, batch_size=64, save_embeddings=False):
    """Return (station_scores, embeddings or None) for one original shower."""
    missing = set(REQUIRED_METADATA) - set(frame.columns)
    if missing or frame.empty or not frame.columns.is_unique:
        raise ValueError(f"Invalid shower frame; missing metadata: {sorted(missing)}")
    if not frame["IsThereMuon"].isin((0, 1)).all():
        raise ValueError("IsThereMuon must contain only 0 and 1.")
    if not np.isfinite(frame[["T_C", "total_pe"]].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite physical selection metadata.")
    if not isinstance(source_file, str) or not source_file:
        raise ValueError("A nonempty source-file stem is required.")
    columns = list(REQUIRED_METADATA) + [c for c in OPTIONAL_METADATA if c in frame]
    scores = frame[columns].reset_index(drop=True).copy()
    scores.insert(0, "source_file", source_file)
    scores.insert(1, "station_index", np.arange(len(frame), dtype=np.int32))
    p, z = _predict_arrays(frame, model, metadata, batch_size=batch_size, embeddings=save_embeddings)
    scores[SCORE_COLUMN] = p
    latent = None
    if z is not None:
        latent = pd.concat([scores[ID_COLUMNS], pd.DataFrame(z, columns=[f"ringcnn_z{i:03d}" for i in range(z.shape[1])])], axis=1)
    return scores, latent


def predict_directory(input_dir, model, metadata, *, batch_size=64,
                      save_embeddings=False, progress_every=100):
    """Predict sorted shower Parquets; preserve all row positions and IDs."""
    import pyarrow.parquet as pq
    files = sorted(Path(input_dir).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No shower Parquets: {input_dir}")
    required = list(rst.PMT_COLUMNS) + list(REQUIRED_METADATA)
    scores, embeddings = [], []
    for i, file in enumerate(files, 1):
        available = set(pq.read_schema(file).names)
        missing = set(required) - available
        if missing:
            raise ValueError(f"{file}: missing columns {sorted(missing)}")
        frame = pd.read_parquet(file, columns=required + [c for c in OPTIONAL_METADATA if c in available])
        try:
            s, z = predict_dataframe(frame, model, metadata, source_file=file.stem,
                batch_size=batch_size, save_embeddings=save_embeddings)
        except (ValueError, RuntimeError) as exc:
            raise RuntimeError(f"Inference failed for {file}: {exc}") from exc
        scores.append(s)
        if z is not None:
            embeddings.append(z)
        if progress_every and (i % progress_every == 0 or i == len(files)):
            print(f"Predicted {i:,}/{len(files):,} showers", flush=True)
    scores = pd.concat(scores, ignore_index=True)
    if scores.duplicated(ID_COLUMNS).any() or scores.source_file.nunique() != len(files):
        raise RuntimeError("Station/shower identifier mismatch.")
    latent = pd.concat(embeddings, ignore_index=True) if save_embeddings else None
    if latent is not None:
        pd.testing.assert_frame_equal(scores[ID_COLUMNS], latent[ID_COLUMNS])
    return scores, latent


def _atomic_write(path, writer, *, overwrite=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as f:
        temp = Path(f.name)
    try:
        writer(temp)
        if overwrite:
            temp.replace(path)
        else:
            # Atomic publication without replacing an existing file.
            os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return path


def save_predictions(scores, output_path, *, overwrite=False):
    if scores.empty or SCORE_COLUMN not in scores or scores.duplicated(ID_COLUMNS).any():
        raise ValueError("Invalid station score table.")
    return _atomic_write(output_path, lambda p: scores.to_parquet(p, index=False), overwrite=overwrite)


def filter_predictions(scores, *, min_st_dist=0, max_st_dist=700, pe_min=13):
    """Apply the common physical station cuts for subsequent evaluation."""
    if not 0 <= min_st_dist <= max_st_dist or pe_min < 0:
        raise ValueError("Invalid station selection.")
    return scores.loc[scores.T_C.between(min_st_dist, max_st_dist) & (scores.total_pe >= pe_min)].copy()


def test(adc_mhz=250, *, repo_root=None, production=DEFAULT_PRODUCTION,
         selection=DEFAULT_SELECTION, run_id="extended_v1", populations=POPULATIONS,
         batch_size=64, device=None, save_embeddings=False, overwrite=False,
         progress_every=100, require_completed=True):
    """Notebook 4 entry point. Separate output directories for each run and ADC.

    run_id=None reads the legacy model and writes to the legacy score layout.
    Use a single population or a tuple to rerun only a missing population.
    No station cuts are applied to saved predictions.
    """
    adc = _adc(adc_mhz)
    root = find_root(repo_root)
    name = model_name(adc)
    production, selection = _component(production, "production"), _component(selection, "selection")
    populations = (populations,) if isinstance(populations, str) else tuple(populations)
    if not populations or len(set(populations)) != len(populations) or not set(populations).issubset(POPULATIONS):
        raise ValueError(f"Choose unique populations from {POPULATIONS}.")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if run_id is None and overwrite:
        raise ValueError("Legacy predictions are protected; use a versioned run.")
    checkpoint_path = get_checkpoint_path(adc, root, production, selection, run_id)
    model, metadata = load_model(checkpoint_path, expected_adc_mhz=adc, expected_run_id=run_id,
        expected_production=production, expected_selection=selection, device=device,
        require_completed=require_completed)
    prediction_root = get_prediction_root(adc, root, run_id)
    inputs = root / "dfs_feats" / f"HAWCSim_array_TT{adc}"
    plans = {}
    for pop in populations:
        directory = inputs / pop / production / selection
        if not any(directory.glob("*.parquet")):
            raise FileNotFoundError(f"No shower Parquets: {directory}")
        dest = prediction_root / pop / production / selection
        score_path = dest / f"station_scores_{name}.parquet"
        embedding_path = dest / f"station_embeddings_{name}.parquet"
        info_path = dest / "inference_metadata.json"
        # Avoid keeping stale embeddings on a score-only overwrite.
        if embedding_path.exists() and not save_embeddings:
            raise FileExistsError(f"Existing embeddings require save_embeddings=True: {embedding_path}")
        for path in (score_path, info_path, *([embedding_path] if save_embeddings else [])):
            if path.exists() and not overwrite:
                raise FileExistsError(f"Output already exists: {path}")
        plans[pop] = directory, score_path, embedding_path, info_path
    print(f"RingCNN-ST-B | TT{adc} | {run_id or 'legacy'} | {next(model.parameters()).device}")
    print(f"Checkpoint: {checkpoint_path}\nBest epoch: {metadata['best_epoch']} | PR-AUC: {metadata['best_pr_auc']:.6f}")
    print(f"Time bins: {metadata['n_time_bins']} | Training scale: {metadata['trace_scale']:.8f}")
    records = []
    paths = {}
    for pop, (directory, score_path, embedding_path, info_path) in plans.items():
        start = time.perf_counter()
        print(f"\n{pop}", flush=True)
        scores, latent = predict_directory(directory, model, metadata, batch_size=batch_size,
            save_embeddings=save_embeddings, progress_every=progress_every)
        if _sha256(checkpoint_path) != metadata["checkpoint_sha256"]:
            raise RuntimeError("Checkpoint changed during inference. Do not run test during training.")
        save_predictions(scores, score_path, overwrite=overwrite)
        if latent is not None:
            _atomic_write(embedding_path, lambda p: latent.to_parquet(p, index=False), overwrite=overwrite)
        record = dict(Population=pop, Showers=int(scores.source_file.nunique()), Stations=len(scores),
            Muon_positive=int((scores.IsThereMuon == 1).sum()), Muon_negative=int((scores.IsThereMuon == 0).sum()),
            Mean_score=float(scores[SCORE_COLUMN].mean()), Inference_time_s=time.perf_counter()-start)
        info = dict(model_name=name, run_id=run_id, adc_mhz=adc, production=production, selection=selection,
            checkpoint_path=str(checkpoint_path), checkpoint_sha256=metadata["checkpoint_sha256"],
            best_epoch=metadata["best_epoch"], best_pr_auc=metadata["best_pr_auc"],
            trace_scale=metadata["trace_scale"], n_time_bins=metadata["n_time_bins"], window_ns=metadata["window_ns"],
            pmt_columns=list(rst.PMT_COLUMNS), score_column=SCORE_COLUMN, station_cuts_applied=False,
            score_semantics="sigmoid of weighted-BCE classifier logit; not calibrated probability",
            device=str(next(model.parameters()).device), batch_size=batch_size, input_dir=str(directory),
            embedding_dim=model.embedding_dim if save_embeddings else None, **record)
        _atomic_write(info_path, lambda p: p.write_text(json.dumps(info, indent=2), encoding="utf-8"), overwrite=overwrite)
        records.append(record)
        paths[pop] = score_path
        print(f"Saved: {score_path}")
        del scores, latent
    summary = pd.DataFrame(records).set_index("Population")
    print(summary.to_string())
    return dict(summary=summary, prediction_root=prediction_root, paths=paths, metadata=metadata)
