"""Train RingCNN-IC on the official IC features and TT1000 reference split.

The IC parquet lacks source/shower identifiers. A verified multiset of cyclic
charge signatures transfers partition labels; signatures present in both
partitions are excluded, never resolved by arbitrary row order.
"""
from pathlib import Path
import hashlib
import json
import random
import time

import numpy as np
import pandas as pd
import torch
import sklearn
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from . import RingCNN_IC as ric
from . import RingCNN_ST_train_models as tt_train

DEFAULT_PRODUCTION = tt_train.DEFAULT_PRODUCTION
DEFAULT_SELECTION = tt_train.DEFAULT_SELECTION
MODEL_NAME = "RingCNN_IC_4FF"
CHECKPOINT_VERSION = 1
# Shared implementation of metrics and checkpoint I/O; TT files remain untouched.
find_root = tt_train.find_root
compute_classification_metrics = tt_train.compute_classification_metrics
_save_pt = tt_train._save_pt
_save_json = tt_train._save_json
_atomic = tt_train._atomic
_cpu_state = tt_train._cpu_state

def get_dataset_path(repo_root=None, production=DEFAULT_PRODUCTION, selection=DEFAULT_SELECTION):
    return (find_root(repo_root) / "dfs_feats" / "HAWCSim_array" / "train" / "sm_bkg"
            / tt_train._component(production, "production") / tt_train._component(selection, "selection")
            / "df_mPMT_NOADC_13bkg13smu_pe.parquet")

def get_model_directory(repo_root=None, production=DEFAULT_PRODUCTION,
                        selection=DEFAULT_SELECTION, run_id="extended_v1"):
    return (find_root(repo_root) / "models_ML" / MODEL_NAME
            / tt_train._component(production, "production") / tt_train._component(selection, "selection")
            / "runs" / tt_train._component(run_id, "run_id"))

def _integer(x, name, *, nonnegative=True):
    x = np.asarray(x, dtype=np.float64)
    if (not np.isfinite(x).all() or (nonnegative and np.any(x < 0))
            or not np.allclose(x, np.rint(x), rtol=0, atol=1e-6)):
        raise ValueError(f"Invalid integer-valued {name}.")
    return np.rint(x).astype(np.int64)

def _signature(frame, q):
    """Canonical lexicographically smallest cyclic rotation; no reflection."""
    q = _integer(q, "PMT charge")
    y = _integer(frame.IsThereMuon, "target")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid binary target.")
    distance = frame.T_C.to_numpy(dtype=float)
    if not np.isfinite(distance).all() or np.any(distance < 0):
        raise ValueError("Invalid station distance.")
    dkey = np.rint(10 * distance).astype(np.int64)
    if not np.allclose(distance, dkey / 10., rtol=0, atol=1e-4):
        raise ValueError("T_C does not follow the verified 0.1 m grid.")
    total = _integer(frame.total_pe, "total_pe")
    if not np.array_equal(total, q.sum(axis=1)):
        raise ValueError("PMT charge conservation failed.")
    ring = q[:, :6]
    best = ring.copy()
    # Vectorized lexicographic comparison of each of the six rotations.
    for shift in range(1, 6):
        cur = np.roll(ring, shift, axis=1)
        diff = cur != best
        first = diff.argmax(axis=1)
        ix = np.arange(len(cur))
        take = diff.any(axis=1) & (cur[ix, first] < best[ix, first])
        best[take] = cur[take]
    return pd.MultiIndex.from_arrays([y, dkey, total, q[:, 6], *best.T],
        names=["IsThereMuon", "T_C_key", "total_pe", "ch0_pe", *[f"canonical_q{i}" for i in range(6)]])

def _transfer(ic_sig, tt_sig, tt_partition):
    """Transfer labels only when ALL TT occurrences of a signature agree."""
    ic_counts = pd.Series(1, index=ic_sig).groupby(level=list(range(ic_sig.nlevels))).sum().sort_index()
    tt_counts = pd.Series(1, index=tt_sig).groupby(level=list(range(tt_sig.nlevels))).sum().sort_index()
    if not ic_counts.equals(tt_counts):
        differences = pd.concat([ic_counts.rename("IC"), tt_counts.rename("TT")], axis=1).fillna(0)
        mismatched = differences[differences.IC != differences.TT]
        raise ValueError(f"Canonical station populations differ ({len(mismatched)} signatures).\n{mismatched.head(10)}")
    ref = pd.Series(np.asarray(tt_partition), index=tt_sig, name="partition")
    grouped = ref.groupby(level=list(range(tt_sig.nlevels)), sort=False)
    partition_map = grouped.first()
    ambiguous = grouped.nunique().loc[lambda s: s > 1].index
    partition_map.loc[ambiguous] = "excluded_ambiguous"
    labels = partition_map.reindex(ic_sig).to_numpy()
    if pd.isna(labels).any():
        raise ValueError("Some IC rows were not assigned a partition.")
    return labels, ambiguous

def _selected(frame, min_st_dist, max_st_dist, pe_min):
    if not np.isfinite(frame[["T_C", "total_pe", "IsThereMuon"]].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite station metadata.")
    return (frame.T_C.between(min_st_dist, max_st_dist, inclusive="both")
            & (frame.total_pe >= pe_min)).to_numpy()

def prepare_data(*, repo_root=None, production=DEFAULT_PRODUCTION,
                 selection=DEFAULT_SELECTION, reference_run_id="extended_v1",
                 min_st_dist=0, max_st_dist=700, pe_min=13):
    """Read inputs; verify reference rows and match the complete signature multiset."""
    root = find_root(repo_root)
    if not (np.isfinite([min_st_dist, max_st_dist, pe_min]).all()
            and 0 <= min_st_dist <= max_st_dist and pe_min > 0):
        raise ValueError("Invalid station cuts.")
    path = get_dataset_path(root, production, selection)
    frame = pd.read_parquet(path, columns=[*ric.FEATURE_COLUMNS, "IsThereMuon"])
    mask = _selected(frame, min_st_dist, max_st_dist, pe_min)
    selected = frame.loc[mask].reset_index(drop=True).copy()
    selected.insert(0, "parquet_row", np.flatnonzero(mask))
    del frame
    q = selected.loc[:, list(ric.CHARGE_COLUMNS)].to_numpy()
    ic_sig = _signature(selected, q)
    ref_dir = tt_train.get_model_directory(1000, root, production, selection, reference_run_id)
    ref_path = ref_dir / "station_partitions.parquet"
    reference = pd.read_parquet(ref_path)
    required = {"parquet_row", "IsThereMuon", "T_C", "total_pe", "partition", "shower_group"}
    if not required.issubset(reference.columns):
        raise ValueError(f"Reference missing columns: {sorted(required-set(reference.columns))}")
    if not reference.partition.isin(["training", "validation"]).all() or reference.shower_group.isna().any():
        raise ValueError("Invalid reference partitions or missing shower groups.")
    if reference.groupby("shower_group").partition.nunique().max() != 1:
        raise ValueError("Reference partition is not group-disjoint.")
    tt_path = tt_train.get_dataset_path(1000, root, production, selection)
    tt_meta = pd.read_parquet(tt_path, columns=["IsThereMuon", "T_C", "total_pe"])
    tt_mask = _selected(tt_meta, min_st_dist, max_st_dist, pe_min)
    tt_rows = np.flatnonzero(tt_mask)
    ref_rows = _integer(reference.parquet_row, "reference parquet row")
    if not np.array_equal(np.sort(ref_rows), tt_rows):
        raise ValueError("Reference does not cover exactly the selected TT1000 rows.")
    tt_selected = tt_meta.iloc[ref_rows].reset_index(drop=True)
    for col in tt_selected.columns:
        np.testing.assert_allclose(tt_selected[col], reference[col], rtol=0, atol=1e-6,
                                   err_msg=f"Reference {col} mismatch")
    # Only read one waveform column at a time; sum selected rows. No huge (N,7,T) tensor.
    tt_charge = []
    for pmt in ric.PMTS:
        column = f"ch_{pmt}"
        values = pd.read_parquet(tt_path, columns=[column]).iloc[ref_rows][column]
        chunks = []
        for start in range(0, len(values), 1024):
            v = np.stack(values.iloc[start:start+1024].to_numpy())
            if v.ndim != 2 or v.shape[1] != 500 or not np.isfinite(v).all() or np.any(v < 0):
                raise ValueError(f"Invalid TT1000 waveform in {column}.")
            chunks.append(v.sum(axis=1, dtype=np.float64))
        tt_charge.append(np.concatenate(chunks))
        del values
    tt_sig = _signature(tt_selected, np.column_stack(tt_charge))
    partitions, ambiguous = _transfer(ic_sig, tt_sig, reference.partition)
    selected["partition"] = partitions
    train_idx = np.flatnonzero(partitions == "training")
    val_idx = np.flatnonzero(partitions == "validation")
    excluded_idx = np.flatnonzero(partitions == "excluded_ambiguous")
    if len(train_idx) + len(val_idx) + len(excluded_idx) != len(selected):
        raise ValueError("Incomplete partition accounting.")
    for idx in (train_idx, val_idx):
        if set(selected.iloc[idx].IsThereMuon.unique()) != {0, 1}:
            raise ValueError("Both classes required in each partition.")
    if set(ic_sig[train_idx]).intersection(set(ic_sig[val_idx])):
        raise ValueError("A canonical signature crosses IC partitions.")
    # No arbitrary per-station source IDs are assigned to IC rows.
    excluded = selected.iloc[excluded_idx][["parquet_row", "IsThereMuon", "T_C", "total_pe"]].copy()
    tt_excluded = reference.loc[tt_sig.isin(ambiguous)].copy()
    if len(excluded) != len(tt_excluded):
        raise ValueError("Ambiguous signature counts differ.")
    if production == DEFAULT_PRODUCTION and selection == DEFAULT_SELECTION and reference_run_id == "extended_v1" and (min_st_dist,max_st_dist,pe_min)==(0,700,13):
        actual = (len(selected), len(train_idx), len(val_idx), len(excluded_idx))
        if actual != (32699, 26190, 6507, 2):
            raise ValueError(f"Unexpected campaign counts: {actual}. Expected (32699,26190,6507,2).")
    # Validate every retained row, then fit train-only transforms.
    preprocessing = ric.fit_preprocessing(selected.iloc[train_idx])
    inputs = ric.make_inputs(selected, preprocessing=preprocessing)
    y = selected.IsThereMuon.to_numpy(dtype=np.int64)
    pos_weight = float((y[train_idx] == 0).sum() / (y[train_idx] == 1).sum())
    def stats(idx):
        return dict(stations=len(idx), muon_positive=int((y[idx]==1).sum()),
                    muon_negative=int((y[idx]==0).sum()))
    summary = dict(selected_stations=len(selected), rejected_stations=int((~mask).sum()),
        ambiguous_signatures=len(ambiguous), excluded_ambiguous=len(excluded),
        training=stats(train_idx), validation=stats(val_idx), positive_weight=pos_weight,
        reference_partition=str(ref_path), reference_group_disjoint=True,
        signature_multiset_agreement=True)
    fingerprint = hashlib.sha256(pd.util.hash_pandas_object(selected, index=False).to_numpy().tobytes()).hexdigest()
    print(json.dumps(summary, indent=2), flush=True)
    return dict(frame=selected, train_idx=train_idx, val_idx=val_idx,
                preprocessing=preprocessing, inputs=inputs, positive_weight=pos_weight,
                summary=summary, fingerprint=fingerprint, excluded_tt=tt_excluded)

def _loaders(data, batch_size, dev, seed):
    y = torch.as_tensor(data["frame"].IsThereMuon.to_numpy(), dtype=torch.float32)
    rows = torch.as_tensor(data["frame"].parquet_row.to_numpy(), dtype=torch.int64)
    generator = torch.Generator().manual_seed(seed)
    def build(idx, shuffle):
        idx = torch.as_tensor(idx, dtype=torch.long)
        ds = TensorDataset(*(a[idx] for a in data["inputs"]), y[idx], rows[idx])
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                          pin_memory=(dev.type=="cuda"), generator=generator if shuffle else None)
    return build(data["train_idx"], True), build(data["val_idx"], False), generator

def _train_epoch(model, loader, criterion, optimizer, dev):
    model.train()
    total = 0.
    for ring, center, glob, y, _ in loader:
        ring, center, glob, y = (v.to(dev, non_blocking=True) for v in (ring, center, glob, y))
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(ring, center, glob), y)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss.")
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
    return total / len(loader.dataset)

@torch.inference_mode()
def _evaluate(model, loader, criterion, dev, target_fpr):
    model.eval()
    total, labels, scores, rows = 0., [], [], []
    for ring, center, glob, y, idx in loader:
        ring, center, glob, y = (v.to(dev, non_blocking=True) for v in (ring, center, glob, y))
        logits = model(ring, center, glob)
        loss = criterion(logits, y)
        if not torch.isfinite(loss) or not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite validation output.")
        total += loss.item() * len(y)
        labels.append(y.cpu().numpy())
        scores.append(torch.sigmoid(logits).cpu().numpy())
        rows.append(idx.numpy())
    y, p, idx = map(np.concatenate, (labels, scores, rows))
    metrics = compute_classification_metrics(y, p, target_fpr)
    metrics["Loss"] = total / len(loader.dataset)
    return metrics, y, p, idx

def plot_learning_curves(history, *, best_epoch, baseline, target_fpr, save_dir, style_path=None, show=True):
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    with mpl.rc_context():
        if style_path is not None:
            plt.style.use(str(style_path))
        mpl.rcParams.update({"text.usetex": False, "font.family": "DejaVu Serif", "mathtext.fontset": "dejavuserif"})
        fig, axes = plt.subplots(2, 2, figsize=(15, 10), layout="constrained")
        a,b,c,d = axes.ravel()
        a.plot(history.index, history.Train_loss, label="Training")
        a.plot(history.index, history.Validation_loss, label="Validation")
        a.set(title="Weighted binary cross-entropy",ylabel="Loss"); a.legend()
        b.plot(history.index,history.PR_AUC,label="Validation PR-AUC")
        b.axhline(baseline,color="gray",linestyle="--",label="Class-fraction baseline")
        b.scatter(best_epoch,history.loc[best_epoch,"PR_AUC"],color="black",zorder=5)
        b.set(title="Precision-recall performance",ylabel="PR-AUC"); b.legend()
        c.plot(history.index,history.ROC_AUC); c.axhline(.5,color="gray",linestyle="--")
        c.set(title="ROC performance",ylabel="ROC-AUC")
        d.plot(history.index,100*history.TPR_at_target_FPR,label=f"FPR ≤ {target_fpr:.1%}")
        d.set(title="Muon identification efficiency",ylabel="TPR [%]"); d.legend()
        for ax in axes.ravel():
            ax.axvline(best_epoch,color="black",linestyle=":",alpha=.8)
            ax.set_xlabel("Epoch"); ax.minorticks_on(); ax.grid(alpha=.15)
            ax.tick_params(which="both",top=True,right=True)
        fig.suptitle("RingCNN-IC | Learning Curves",fontsize=22)
        for ext in ("png","pdf"):
            fig.savefig(Path(save_dir)/f"learning_curves.{ext}",dpi=300,bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)

def train(*, repo_root=None, production=DEFAULT_PRODUCTION,
          selection=DEFAULT_SELECTION, run_id="extended_v1",
          reference_run_id="extended_v1", max_epochs=150, patience=20,
          batch_size=64, learning_rate=1e-3, weight_decay=1e-4, dropout=.2,
          use_scheduler=True, scheduler_patience=6, scheduler_factor=.5,
          min_lr=1e-6, target_fpr=.03, seed=42, min_st_dist=0, max_st_dist=700,
          pe_min=13, device=None, deterministic=False, resume=False,
          overwrite=False, plot=True, show=True):
    """Train, select best by validation PR-AUC, save a resumable run."""
    for name, val, lower in (("max_epochs",max_epochs,1),("patience",patience,1),
                             ("batch_size",batch_size,1),("scheduler_patience",scheduler_patience,0)):
        if not isinstance(val,int) or val < lower:
            raise ValueError(f"Invalid {name}.")
    if not (np.isfinite([learning_rate, weight_decay, dropout, scheduler_factor, min_lr,target_fpr]).all()
            and learning_rate>0 and weight_decay>=0 and 0<=dropout<1
            and 0<scheduler_factor<1 and 0<min_lr<=learning_rate and 0<target_fpr<1):
        raise ValueError("Invalid hyperparameters.")
    if overwrite:
        raise ValueError("Overwrite is disabled. Use a new run_id or resume=True.")
    root = find_root(repo_root)
    directory = get_model_directory(root, production, selection, run_id)
    best_path = directory / f"model_{MODEL_NAME}.pt"
    last_path = directory / "last_checkpoint.pt"
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if dev.type not in ("cpu","cuda") or (dev.type=="cuda" and not torch.cuda.is_available()):
        raise ValueError(f"Unavailable device: {dev}")
    if dev.type=="cuda":
        dev = torch.device("cuda", dev.index if dev.index is not None else torch.cuda.current_device())
    previous = None
    if resume:
        if not last_path.is_file():
            raise FileNotFoundError(f"No resumable checkpoint: {last_path}")
        previous = torch.load(last_path,map_location="cpu",weights_only=True)
    elif directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"Run already exists: {directory}. Use resume=True or new run_id.")
    config = dict(model_name=MODEL_NAME,run_id=run_id,reference_run_id=reference_run_id,
        production=production,selection=selection,max_epochs=max_epochs,patience=patience,
        batch_size=batch_size,learning_rate=float(learning_rate),weight_decay=float(weight_decay),
        dropout=float(dropout),use_scheduler=bool(use_scheduler),scheduler_patience=scheduler_patience,
        scheduler_factor=float(scheduler_factor),min_lr=float(min_lr),target_fpr=float(target_fpr),
        seed=seed,min_st_dist=float(min_st_dist),max_st_dist=float(max_st_dist),pe_min=float(pe_min),
        deterministic=bool(deterministic),device=str(dev),torch_version=str(torch.__version__),
        sklearn_version=sklearn.__version__,numpy_version=np.__version__,pandas_version=pd.__version__,
        cpu_threads=torch.get_num_threads(),cuda_device_count=torch.cuda.device_count() if dev.type=="cuda" else 0,
        cuda_device_name=torch.cuda.get_device_name(dev) if dev.type=="cuda" else None,
        architecture_sha256=hashlib.sha256(Path(ric.__file__).read_bytes()).hexdigest(),
        training_module_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        shared_training_sha256=hashlib.sha256(Path(tt_train.__file__).read_bytes()).hexdigest(),
        features=list(ric.FEATURE_COLUMNS),selection_metric="Validation trapezoidal PR-AUC",
        optimizer="AdamW",loss="Weighted BCEWithLogitsLoss")
    if previous is not None:
        if previous["checkpoint_version"]!=CHECKPOINT_VERSION:
            raise ValueError("Checkpoint version mismatch.")
        old = previous["training_configuration"]
        if {k:v for k,v in config.items() if k!="max_epochs"} != {k:v for k,v in old.items() if k!="max_epochs"} or max_epochs<old["max_epochs"]:
            raise ValueError("Resume configuration differs from checkpoint.")
    print(f"RingCNN-IC | {dev} | {run_id}",flush=True)
    data = prepare_data(repo_root=root,production=production,selection=selection,
        reference_run_id=reference_run_id,min_st_dist=min_st_dist,max_st_dist=max_st_dist,pe_min=pe_min)
    if previous is not None and (previous["dataset_fingerprint"]!=data["fingerprint"]
                                  or previous["preprocessing"]!=data["preprocessing"]):
        raise ValueError("Dataset or preprocessing changed since the last checkpoint.")
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=deterministic
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if dev.type=="cuda":
        torch.cuda.manual_seed_all(seed)
    train_loader,val_loader,generator = _loaders(data,batch_size,dev,seed)
    model = ric.RingCNNIC(dropout=dropout).to(dev)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([data["positive_weight"]],dtype=torch.float32,device=dev))
    optimizer = torch.optim.AdamW(model.parameters(),lr=learning_rate,weight_decay=weight_decay)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="max",
        factor=scheduler_factor,patience=scheduler_patience,threshold=0.,threshold_mode="abs",min_lr=min_lr)
        if use_scheduler else None)
    directory.mkdir(parents=True,exist_ok=True)
    _save_json(config,directory/"training_configuration.json")
    _save_json(data["summary"],directory/"dataset_summary.json")
    _save_json(data["preprocessing"],directory/"preprocessing.json")
    manifest = data["frame"][["parquet_row","IsThereMuon","T_C","total_pe",*ric.CHARGE_COLUMNS,"partition"]].copy()
    _atomic(directory/"station_partitions.parquet",lambda p: manifest.to_parquet(p,index=False))
    _atomic(directory/"excluded_reference_stations.parquet",lambda p: data["excluded_tt"].to_parquet(p,index=False))
    common = dict(checkpoint_version=CHECKPOINT_VERSION,model_name=MODEL_NAME,run_id=run_id,
        dropout=float(dropout),embedding_dim=model.embedding_dim,feature_columns=list(ric.FEATURE_COLUMNS),
        preprocessing=data["preprocessing"],pos_weight=data["positive_weight"],
        train_idx=data["train_idx"].tolist(),val_idx=data["val_idx"].tolist(),
        training_configuration=config,dataset_fingerprint=data["fingerprint"])
    history,best_state,best_metrics=[],None,None
    best_epoch,best_pr_auc,stale,start_epoch=0,-float("inf"),0,1
    def best_payload():
        return dict(common,model_state_dict=best_state,best_epoch=best_epoch,
                    best_pr_auc=best_pr_auc,validation_metrics=best_metrics)
    if previous is not None:
        model.load_state_dict(previous["model_state_dict"],strict=True)
        optimizer.load_state_dict(previous["optimizer_state_dict"])
        if scheduler is not None:
            scheduler.load_state_dict(previous["scheduler_state_dict"])
        best_state=previous["best_model_state_dict"]
        best_epoch,best_pr_auc=previous["best_epoch"],previous["best_pr_auc"]
        best_metrics,stale=previous["validation_metrics"],previous["epochs_without_improvement"]
        history=list(previous["history"])
        start_epoch=previous["epoch"]+1
        if len(history)!=start_epoch-1:
            raise ValueError("Checkpoint history/epoch mismatch.")
        _save_pt(best_payload(),best_path)
        tt_train._restore_rng(previous["rng_state"],generator,dev)
        print(f"Resuming after epoch {start_epoch-1}; best epoch {best_epoch}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(" Epoch | Train loss |   Val loss |    PR-AUC |   ROC-AUC | TPR@target |   FPR@target |        LR |     sec")
    stop_reason="early_stopping" if stale>=patience else "maximum_epochs"
    for epoch in (range(start_epoch,max_epochs+1) if stale<patience else ()):
        start=time.perf_counter()
        lr=float(optimizer.param_groups[0]["lr"])
        train_loss=_train_epoch(model,train_loader,criterion,optimizer,dev)
        metrics,_,_,_=_evaluate(model,val_loader,criterion,dev,target_fpr)
        improved=metrics["PR_AUC"]>best_pr_auc
        if improved:
            best_pr_auc,best_epoch=metrics["PR_AUC"],epoch
            best_state,best_metrics,stale=_cpu_state(model),dict(metrics),0
        else:
            stale+=1
        if scheduler is not None:
            scheduler.step(metrics["PR_AUC"])
        elapsed=time.perf_counter()-start
        history.append(dict(Epoch=epoch,Train_loss=train_loss,Validation_loss=metrics["Loss"],
            **{k:v for k,v in metrics.items() if k!="Loss"},Learning_rate=lr,
            Next_learning_rate=float(optimizer.param_groups[0]["lr"]),Epoch_time_s=elapsed))
        last=dict(common,epoch=epoch,model_state_dict=_cpu_state(model),
            optimizer_state_dict=optimizer.state_dict(),
            scheduler_state_dict=scheduler.state_dict() if scheduler is not None else None,
            best_model_state_dict=best_state,best_epoch=best_epoch,best_pr_auc=best_pr_auc,
            validation_metrics=best_metrics,epochs_without_improvement=stale,
            history=history,rng_state=tt_train._rng_state(generator,dev))
        _save_pt(last,last_path)
        if improved:
            _save_pt(best_payload(),best_path)
        _atomic(directory/"training_history.csv",lambda p: pd.DataFrame(history).to_csv(p,index=False))
        print(f"{epoch:6d} | {train_loss:10.6f} | {metrics['Loss']:10.6f} | {metrics['PR_AUC']:9.6f} | "
            f"{metrics['ROC_AUC']:9.6f} | {metrics['TPR_at_target_FPR']:10.4%} | "
            f"{metrics['FPR_at_target']:12.4%} | {lr:9.2e} | {elapsed:7.2f}"+(" *" if improved else ""),flush=True)
        if stale>=patience:
            stop_reason="early_stopping"
            break
    if best_state is None:
        raise RuntimeError("No completed validation epoch.")
    model.load_state_dict(best_state,strict=True)
    final_metrics,y,p,rows=_evaluate(model,val_loader,criterion,dev,target_fpr)
    validation=manifest.iloc[data["val_idx"]].reset_index(drop=True).copy()
    np.testing.assert_array_equal(rows,validation.parquet_row.to_numpy())
    np.testing.assert_array_equal(y,validation.IsThereMuon.to_numpy())
    np.testing.assert_allclose(final_metrics["PR_AUC"],best_pr_auc,rtol=1e-6,atol=1e-7)
    validation["Pmu_ringcnn"]=p
    validation["Predicted_muon_08"]=(p>=.8).astype(np.int8)
    _save_pt(best_payload(),best_path)
    _atomic(directory/"validation_predictions.parquet",lambda path: validation.to_parquet(path,index=False))
    training_history=pd.DataFrame(history).set_index("Epoch")
    summary=dict(best_epoch=best_epoch,completed_epochs=len(history),best_pr_auc=best_pr_auc,
        stop_reason=stop_reason,validation_baseline=float(y.mean()),
        validation_metrics={k:(v if np.isfinite(v) else None) for k,v in final_metrics.items()})
    _save_json(summary,directory/"training_summary.json")
    if plot:
        style=next((p for p in (root/"gamma_hadron_discrimination"/"plots.mplstyle",root/"plots.mplstyle") if p.is_file()),None)
        plot_learning_curves(training_history,best_epoch=best_epoch,baseline=float(y.mean()),
            target_fpr=target_fpr,save_dir=directory,style_path=style,show=show)
    print(f"Best epoch: {best_epoch}/{len(history)} | PR-AUC: {best_pr_auc:.6f} | {stop_reason}")
    print(f"Best model: {best_path}\nLast checkpoint: {last_path}")
    return dict(model=model,model_directory=directory,checkpoint_path=best_path,
        last_checkpoint_path=last_path,training_history=training_history,
        validation_predictions=validation,summary=summary,configuration=config)
