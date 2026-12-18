"""Notebook 4: frozen RingCNN-IC inference on the three IC test populations.

Use the 38 stored IC features and training-only preprocessing from the best
checkpoint. Save every station with its original shower stem and row number,
in the same cached-score schema as RingCNN-ST-B. No retraining, calibration,
threshold selection or physical cuts are applied to the saved scores.
"""
from pathlib import Path
from tempfile import NamedTemporaryFile
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from . import RingCNN_IC as ric
from .RingCNN_IC_train_models import (
    DEFAULT_PRODUCTION, DEFAULT_SELECTION, MODEL_NAME, CHECKPOINT_VERSION,
    find_root, get_model_directory,
)
from .RingCNN_ST_train_models import _component

SCORE_COLUMN = "Pmu_ringcnn"
POPULATIONS = ("test_protons", "test_gammas", "test_protons_SMONLY")
REQUIRED_METADATA = ("IsThereMuon", "total_pe", "T_C")
OPTIONAL_METADATA = (
    "Nom_En", "Nom_Th", "X_T", "Y_T", "R_T", "Nom_X_C", "Nom_Y_C", "frac_mu",
)
ID_COLUMNS = ["source_file", "station_index"]


def get_checkpoint_path(repo_root=None, production=DEFAULT_PRODUCTION,
                        selection=DEFAULT_SELECTION, run_id="extended_v1"):
    return get_model_directory(repo_root, production, selection, run_id) / f"model_{MODEL_NAME}.pt"


def get_prediction_root(repo_root=None, run_id="extended_v1"):
    return (find_root(repo_root) / "output_files_ML" / MODEL_NAME
            / "runs" / _component(run_id, "run_id"))


def _device(device=None):
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if dev.type not in ("cpu", "cuda") or (dev.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"Unsupported or unavailable device: {dev}")
    return dev


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_preprocessing(prep):
    if prep.get("version") != 1:
        raise ValueError("Unknown IC preprocessing version.")
    scales = np.array([prep["charge_log_scale"], prep["time_scale"],
                       prep["relative_time_scale"]], dtype=float)
    means = np.asarray(prep["global_mean"], dtype=float)
    global_scales = np.asarray(prep["global_scale"], dtype=float)
    if (means.shape != (len(ric.GLOBAL_COLUMNS),) or global_scales.shape != means.shape
        or not np.isfinite(means).all() or not np.isfinite(scales).all()
        or not np.isfinite(global_scales).all()
        or np.any(scales <= 0) or np.any(global_scales <= 0)):
        raise ValueError("Invalid saved IC preprocessing.")


def load_model(checkpoint_path, *, expected_run_id=None, expected_production=None,
               expected_selection=None, device=None, require_completed=True):
    """Load the best IC inference export and its exact frozen preprocessing."""
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Best model not found: {path}")
    checkpoint_sha = _sha256(path)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if (path.name != f"model_{MODEL_NAME}.pt" or ck.get("model_name") != MODEL_NAME
            or ck.get("checkpoint_version") != CHECKPOINT_VERSION):
        raise ValueError("Checkpoint model identity or version mismatch.")
    if "optimizer_state_dict" in ck or "best_model_state_dict" in ck:
        raise ValueError("Use the best inference export, not last_checkpoint.pt.")
    if tuple(ck["feature_columns"]) != ric.FEATURE_COLUMNS:
        raise ValueError("Checkpoint does not use the original 38 IC features.")
    config = ck["training_configuration"]
    if tuple(config["features"]) != ric.FEATURE_COLUMNS:
        raise ValueError("Training feature configuration mismatch.")
    if expected_run_id is not None and (
        ck.get("run_id") != expected_run_id or config.get("run_id") != expected_run_id
    ):
        raise ValueError("Checkpoint run_id mismatch.")
    for field, expected in (("production", expected_production), ("selection", expected_selection)):
        if expected is not None and config.get(field) != expected:
            raise ValueError(f"Checkpoint {field} mismatch.")
    if config["architecture_sha256"] != _sha256(ric.__file__):
        raise ValueError("RingCNN_IC.py differs from the source used during training.")
    _validate_preprocessing(ck["preprocessing"])
    dropout = float(ck["dropout"])
    if not 0 <= dropout < 1 or not isinstance(ck["best_epoch"], int) or ck["best_epoch"] < 1:
        raise ValueError("Invalid checkpoint dropout or epoch.")
    if not 0 <= float(ck["best_pr_auc"]) <= 1:
        raise ValueError("Invalid checkpoint PR-AUC.")
    if require_completed:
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
            or last.get("dataset_fingerprint") != ck["dataset_fingerprint"]
            or last.get("preprocessing") != ck["preprocessing"]):
            raise RuntimeError("Training summary and checkpoint states disagree. Finish training first.")
        best = last["best_model_state_dict"]
        weights = ck["model_state_dict"]
        if best.keys() != weights.keys() or any(not torch.equal(v, weights[k]) for k,v in best.items()):
            raise RuntimeError("Best export and last checkpoint disagree.")
        del last, best, weights
    model = ric.RingCNNIC(dropout=dropout)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    if model.embedding_dim != ck["embedding_dim"] or not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Invalid model parameters or embedding dimension.")
    model.to(_device(device)).eval()
    if _sha256(path) != checkpoint_sha:
        raise RuntimeError("Checkpoint was modified while loading.")
    metadata = {k:v for k,v in ck.items() if k not in ("model_state_dict", "train_idx", "val_idx")}
    metadata.update(checkpoint_path=str(path), checkpoint_sha256=checkpoint_sha)
    return model, metadata


def _make_inference_inputs(frame, *, preprocessing):
    """Use the trained transform, with an explicit central-only exception.

    Training had an active peripheral reference in every selected row.
    A station with charge only on ch0 has no physical reference time.
    Its absolute center time is valid, but its relative time is undefined.
    Keep the trained tensor dimensions and use zero for undefined relative
    time. The entire ring is inactive, which distinguishes this case from
    the ordinary active-reference input. This is inference outside the
    observed training support, not a new fitted preprocessing transform.
    """
    has_ref = frame["chref_pe"].to_numpy(dtype=float) > 0
    if has_ref.all():
        return ric.make_inputs(frame, preprocessing=preprocessing)
    rare = frame.iloc[np.flatnonzero(~has_ref)]
    q = rare.loc[:, list(ric.CHARGE_COLUMNS)].to_numpy(dtype=np.float64)
    f = rare.loc[:, list(ric.NORM_COLUMNS)].to_numpy(dtype=np.float64)
    t = rare.loc[:, list(ric.TIME_COLUMNS)].to_numpy(dtype=np.float64)
    dt = rare.loc[:, list(ric.RELATIVE_COLUMNS)].to_numpy(dtype=np.float64)
    g = rare.loc[:, list(ric.GLOBAL_COLUMNS)].to_numpy(dtype=np.float64)
    total = g[:, 2]
    if (not np.isfinite(q).all() or np.any(q[:, :6] != 0)
            or np.any(q[:, 6] <= 0)):
        raise ValueError("Inactive reference with non-central-only or invalid charge.")
    if (not np.isfinite(total).all() or not np.allclose(total, q[:, 6], rtol=0, atol=1e-6)
            or not np.isfinite(f).all()
            or not np.allclose(f, q / total[:, None], rtol=1e-6, atol=1e-7)):
        raise ValueError("Invalid central-only charge normalization.")
    if (not np.isnan(t[:, :6]).all() or not np.isfinite(t[:, 6]).all()):
        raise ValueError("Invalid central-only absolute-time validity.")
    # NaN or an explicit zero placeholder can represent an undefined
    # relative time here; a nonzero value would violate the IC convention.
    if not np.all(np.isnan(dt) | (dt == 0)):
        raise ValueError("Nonzero relative time without an active reference.")
    if np.isinf(g).any():
        raise ValueError("Infinite IC global feature.")
    for col in (0, 2, 5):
        if not np.isfinite(g[:, col]).all() or np.any(g[:, col] < 0):
            raise ValueError(f"Invalid central-only feature {ric.GLOBAL_COLUMNS[col]}.")

    # Exactly the training scales and channels; no re-fitting.
    # q=0, charge fraction=0, missing time=0 and mask=0 on the whole ring.
    r_rare = np.zeros((len(rare), 5, 6), dtype=np.float32)
    c_rare = np.column_stack((
        np.log1p(q[:, 6]) / preprocessing["charge_log_scale"],
        f[:, 6],
        t[:, 6] / preprocessing["time_scale"],
        np.zeros(len(rare)),  # Undefined; no reference time is fabricated.
        np.ones(len(rare)),   # Absolute center time is valid.
    )).astype(np.float32)
    g = g.copy()
    g[:, [2, 5]] = np.log1p(g[:, [2, 5]])
    gmask = np.isfinite(g)
    gs = (g - np.asarray(preprocessing["global_mean"])) / np.asarray(preprocessing["global_scale"])
    g_rare = np.concatenate((np.where(gmask, gs, 0.), gmask), axis=1).astype(np.float32)

    # Restore original row positions, including exceptional stations.
    arrays = [np.empty((len(frame), *x.shape[1:]), dtype=np.float32)
              for x in (r_rare, c_rare, g_rare)]
    for out, values in zip(arrays, (r_rare, c_rare, g_rare)):
        out[~has_ref] = values
    if has_ref.any():
        ordinary = ric.make_inputs(frame.iloc[np.flatnonzero(has_ref)], preprocessing=preprocessing)
        for out, values in zip(arrays, ordinary):
            out[has_ref] = values.numpy()
    if not all(np.isfinite(x).all() for x in arrays):
        raise ValueError("Nonfinite IC inference inputs.")
    return tuple(torch.from_numpy(np.ascontiguousarray(x)) for x in arrays)


@torch.inference_mode()
def _predict_arrays(frame, model, metadata, *, batch_size=512, embeddings=False):
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if model.training:
        raise ValueError("Call model.eval() before inference.")
    if frame.empty or not frame.columns.is_unique:
        raise ValueError("Expected a nonempty frame with unique columns.")
    dev = next(model.parameters()).device
    scores, latent = [], []
    for start in range(0, len(frame), batch_size):
        batch = frame.iloc[start:start+batch_size]
        # The identical transform used in training, with the stored training scales.
        inputs = tuple(x.to(dev) for x in _make_inference_inputs(
            batch, preprocessing=metadata["preprocessing"]))
        if embeddings:
            z = model.encode(*inputs)
            p = torch.sigmoid(model.head(z).squeeze(-1))
            latent.append(z.cpu().numpy())
        else:
            p = model.predict_scores(*inputs)
        scores.append(p.cpu().numpy())
    p = np.concatenate(scores).astype(np.float32, copy=False)
    if p.shape != (len(frame),) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid station scores.")
    z = np.concatenate(latent).astype(np.float32, copy=False) if embeddings else None
    if z is not None and (z.shape != (len(frame), model.embedding_dim) or not np.isfinite(z).all()):
        raise ValueError("Invalid latent representation.")
    return p, z


def extract_embeddings(frame, model, metadata, *, batch_size=512):
    """The 128-dimensional latent vector, preserving input station order."""
    return _predict_arrays(frame, model, metadata, batch_size=batch_size, embeddings=True)[1]


def predict_dataframe(frame, model, metadata, *, source_file,
                      batch_size=512, save_embeddings=False):
    missing = set(REQUIRED_METADATA) - set(frame.columns)
    if missing or frame.empty or not frame.columns.is_unique:
        raise ValueError(f"Invalid shower frame; missing metadata: {sorted(missing)}")
    if not frame.IsThereMuon.isin([0,1]).all():
        raise ValueError("IsThereMuon must be binary.")
    physical = frame[["T_C", "total_pe"]].to_numpy(dtype=float)
    if not np.isfinite(physical).all() or np.any(physical < 0):
        raise ValueError("Nonfinite or negative selection metadata.")
    if not isinstance(source_file, str) or not source_file:
        raise ValueError("A nonempty source-file stem is required.")
    columns = list(REQUIRED_METADATA) + [c for c in OPTIONAL_METADATA if c in frame]
    scores = frame[columns].reset_index(drop=True).copy()
    scores.insert(0, "source_file", source_file)
    scores.insert(1, "station_index", np.arange(len(frame), dtype=np.int32))
    p, z = _predict_arrays(frame, model, metadata, batch_size=batch_size, embeddings=save_embeddings)
    scores[SCORE_COLUMN] = p
    scores["reference_inactive"] = (frame["chref_pe"].to_numpy(dtype=float) == 0)
    latent = None if z is None else pd.concat(
        [scores[ID_COLUMNS], pd.DataFrame(z, columns=[f"ringcnn_z{i:03d}" for i in range(z.shape[1])])],
        axis=1)
    return scores, latent


def predict_directory(input_dir, model, metadata, *, batch_size=512,
                      save_embeddings=False, progress_every=100):
    import pyarrow.parquet as pq
    files = sorted(Path(input_dir).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No shower Parquets: {input_dir}")
    # T_C and total_pe are both features and metadata; read each field once.
    required = list(dict.fromkeys([*ric.FEATURE_COLUMNS, *REQUIRED_METADATA]))
    scores, embeddings = [], []
    for i, file in enumerate(files, 1):
        available = set(pq.read_schema(file).names)
        missing = set(required) - available
        if missing:
            raise ValueError(f"{file}: missing IC columns {sorted(missing)}")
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
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as handle:
        temp = Path(handle.name)
    try:
        writer(temp)
        if overwrite:
            temp.replace(path)
        else:
            os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return path


def filter_predictions(scores, *, min_st_dist=0, max_st_dist=700, pe_min=13):
    if not 0 <= min_st_dist <= max_st_dist or pe_min < 0:
        raise ValueError("Invalid station selection.")
    return scores.loc[scores.T_C.between(min_st_dist, max_st_dist, inclusive="both")
                      & (scores.total_pe >= pe_min)].copy()


def _population_audit(scores, reference, *, min_st_dist, max_st_dist, pe_min):
    """Audit selected shower counts, muon truth and metadata multisets.

    Not a unique physical station matching: source stems, distance, charge and
    truth can repeat. No score-dependent filtering and no resampling.
    """
    cuts = dict(min_st_dist=min_st_dist, max_st_dist=max_st_dist, pe_min=pe_min)
    a, b = filter_predictions(scores, **cuts), filter_predictions(reference, **cuts)
    a_ids, b_ids = set(scores.source_file.astype(str)), set(reference.source_file.astype(str))
    event_index = pd.Index(sorted(a_ids | b_ids), name="source_file")
    def counts(df):
        return df.groupby("source_file").IsThereMuon.agg(stations="size", muons="sum").reindex(event_index, fill_value=0)
    ca, cb = counts(a), counts(b)
    def signatures(df):
        f = df[["source_file", "T_C", "total_pe", "IsThereMuon"]].copy()
        f["source_file"] = f.source_file.astype(str)
        # The production stores distances on a 0.1 m grid. Six decimal
        # places tolerate insignificant floating-point storage differences.
        f["T_C"] = f.T_C.astype(float).round(6)
        return f.groupby(list(f.columns)).size()
    sa, sb = signatures(a).align(signatures(b), fill_value=0)
    result = dict(
        selected_IC=int(len(a)), selected_TT1000=int(len(b)),
        muon_positive_IC=int(a.IsThereMuon.sum()), muon_positive_TT1000=int(b.IsThereMuon.sum()),
        missing_IC_events=len(b_ids-a_ids), extra_IC_events=len(a_ids-b_ids),
        station_count_mismatches=int((ca.stations != cb.stations).sum()),
        truth_count_mismatches=int((ca.muons != cb.muons).sum()),
        metadata_signature_mismatches=int((sa != sb).sum()),
    )
    result["status"] = "agrees" if all(result[k]==0 for k in (
        "missing_IC_events", "extra_IC_events", "station_count_mismatches",
        "truth_count_mismatches", "metadata_signature_mismatches")) else "mismatch"
    return result


def test(*, repo_root=None, production=DEFAULT_PRODUCTION,
         selection=DEFAULT_SELECTION, run_id="extended_v1", populations=POPULATIONS,
         batch_size=512, device=None, save_embeddings=False, overwrite=False,
         progress_every=100, require_completed=True, audit_reference=True):
    """Notebook 4 entry point. Save unfiltered cached station scores."""
    root = find_root(repo_root)
    production, selection = _component(production, "production"), _component(selection, "selection")
    populations = (populations,) if isinstance(populations, str) else tuple(populations)
    if not populations or len(set(populations)) != len(populations) or not set(populations).issubset(POPULATIONS):
        raise ValueError(f"Choose unique populations from {POPULATIONS}.")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if not isinstance(progress_every, int) or progress_every < 0:
        raise ValueError("progress_every must be a nonnegative integer.")
    checkpoint = get_checkpoint_path(root, production, selection, run_id)
    model, metadata = load_model(checkpoint, expected_run_id=run_id,
        expected_production=production, expected_selection=selection,
        device=device, require_completed=require_completed)
    prediction_root = get_prediction_root(root, run_id)
    config = metadata["training_configuration"]
    cuts = {k:config[k] for k in ("min_st_dist", "max_st_dist", "pe_min")}
    reference_run = _component(config["reference_run_id"], "reference_run_id")
    reference_root = root / "output_files_ML" / "RingCNN_ST_B_TT1000_4FF" / "runs" / reference_run
    plans = {}
    for pop in populations:
        source = root / "dfs_feats" / "HAWCSim_array" / pop / production / selection
        if not any(source.glob("*.parquet")):
            raise FileNotFoundError(f"No IC shower Parquets: {source}")
        dest = prediction_root / pop / production / selection
        score_path = dest / f"station_scores_{MODEL_NAME}.parquet"
        latent_path = dest / f"station_embeddings_{MODEL_NAME}.parquet"
        info_path = dest / "inference_metadata.json"
        if latent_path.exists() and not save_embeddings:
            raise FileExistsError(f"Existing embeddings require save_embeddings=True: {latent_path}")
        for path in (score_path, info_path, *([latent_path] if save_embeddings else [])):
            if path.exists() and not overwrite:
                raise FileExistsError(f"Output already exists: {path}")
        plans[pop] = (source, score_path, latent_path, info_path)
    print(f"RingCNN-IC | {run_id} | {next(model.parameters()).device}")
    print(f"Checkpoint: {checkpoint}\nBest epoch: {metadata['best_epoch']} | PR-AUC: {metadata['best_pr_auc']:.6f}")
    print(f"Input: {len(ric.FEATURE_COLUMNS)} original IC features | Frozen training preprocessing")
    records, paths, audits = [], {}, {}
    for pop, (source, score_path, latent_path, info_path) in plans.items():
        start = time.perf_counter()
        print(f"\n{pop}", flush=True)
        scores, latent = predict_directory(source, model, metadata, batch_size=batch_size,
            save_embeddings=save_embeddings, progress_every=progress_every)
        if _sha256(checkpoint) != metadata["checkpoint_sha256"]:
            raise RuntimeError("Checkpoint changed during inference. Do not test during training.")
        selected = filter_predictions(scores, **cuts)
        ref_path = reference_root / pop / production / selection / "station_scores_RingCNN_ST_B_TT1000_4FF.parquet"
        audit = dict(status="not_requested")
        if audit_reference:
            if ref_path.is_file():
                reference = pd.read_parquet(ref_path, columns=["source_file", *REQUIRED_METADATA])
                audit = _population_audit(scores, reference, **cuts)
                audit["reference_path"] = str(ref_path)
                print("TT1000 population audit:", json.dumps(audit, indent=2))
                if audit["status"] != "agrees":
                    print("WARNING: population mismatch. Investigate before comparing model performance.")
                del reference
            else:
                audit = dict(status="not_available", reference_path=str(ref_path))
                print("TT1000 cached scores not found; population agreement not verified.")
        n_exception = int(scores.reference_inactive.sum())
        n_exception_selected = int(selected.reference_inactive.sum())
        if n_exception:
            print(f"Central-only stations: {n_exception:,} ({n_exception_selected:,} selected). "
                  "Scores are outside the observed reference-active training support.")
        records.append(dict(Population=pop, Showers=int(scores.source_file.nunique()), Stations=len(scores),
            Muon_positive=int((scores.IsThereMuon==1).sum()), Muon_negative=int((scores.IsThereMuon==0).sum()),
            Selected_stations=len(selected), Selected_muon_positive=int(selected.IsThereMuon.sum()),
            Selected_muon_negative=int((selected.IsThereMuon==0).sum()),
            Reference_inactive=n_exception, Selected_reference_inactive=n_exception_selected,
            Mean_score=float(scores[SCORE_COLUMN].mean()), Inference_time_s=time.perf_counter()-start))
        info = dict(model_name=MODEL_NAME, run_id=run_id, representation="IC",
            production=production, selection=selection,
            checkpoint_path=str(checkpoint), checkpoint_sha256=metadata["checkpoint_sha256"],
            best_epoch=metadata["best_epoch"], best_pr_auc=metadata["best_pr_auc"],
            feature_columns=list(ric.FEATURE_COLUMNS), preprocessing=metadata["preprocessing"],
            score_column=SCORE_COLUMN, station_cuts_applied=False, audit_selection=cuts,
            inactive_reference_policy="central-only: zero-fill undefined relative times; absolute center time retained; reference_inactive flag",
            score_semantics="sigmoid of weighted-BCE classifier logit; not calibrated probability",
            reference_population_audit=audit, device=str(next(model.parameters()).device),
            batch_size=batch_size, input_dir=str(source),
            embedding_dim=model.embedding_dim if save_embeddings else None, **records[-1])
        _atomic_write(score_path, lambda p: scores.to_parquet(p, index=False), overwrite=overwrite)
        if latent is not None:
            _atomic_write(latent_path, lambda p: latent.to_parquet(p, index=False), overwrite=overwrite)
        _atomic_write(info_path, lambda p: p.write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf-8"), overwrite=overwrite)
        audits[pop], paths[pop] = audit, score_path
        print(f"Saved: {score_path}")
        del scores, latent, selected
    summary = pd.DataFrame(records).set_index("Population")
    print("\n" + summary.to_string())
    return dict(summary=summary, prediction_root=prediction_root, paths=paths,
                metadata=metadata, reference_audits=audits)
