"""Notebook 5 orchestration: cached station scores, existing TT plots, legacy IC.

TT plotting is delegated unchanged to each algorithm's test module.
No training or inference. IC TXT scores are already filtered and rounded.
Legacy IC and cached neural-network scores (IC and TT) use the TT plotting convention.
Feature importance is optional for cached classifiers.
Versioned cached predictions and figures use runs/<run_id> directories.
"""
from pathlib import Path
import importlib
import json

import numpy as np
import pandas as pd

PRODUCTION = '100160TeV_025deg_4FF_180R175h_Black'
SELECTION = '13petrain_13petest_500ns'
MODELS = {
    'xgboost': ('XGBoost', 'Pmu_xgb'),
    'lightgbm': ('LightGBM', 'Pmu_lgbm'),
    'catboost': ('CatBoost', 'Pmu_catboost'),
    'ringcnn': ('RingCNN_ST_B', 'Pmu_ringcnn'),
    'ringcnn_ic': ('RingCNN', 'Pmu_ringcnn'),
}


def _root(repo_root=None):
    path = Path.cwd().resolve() if repo_root is None else Path(repo_root).expanduser().resolve()
    for p in (path, *path.parents):
        if (p / 'dfs_feats').is_dir() and (p / 'py_code' / 'models').is_dir():
            return p
    raise FileNotFoundError('Repository root not found.')


def _identity(model, adc_mhz):
    key = str(model).strip().lower()
    key = {'xgb':'xgboost', 'lgbm':'lightgbm', 'cb':'catboost', 'ringcnn-st-b':'ringcnn', 'ringcnn_st_b':'ringcnn', 'ringcnn-ic':'ringcnn_ic'}.get(key, key)
    if key not in MODELS:
        raise ValueError('Choose XGBoost, LightGBM, CatBoost, RingCNN-ST-B or RingCNN-IC.')
    if adc_mhz is None or str(adc_mhz).upper() == 'IC':
        if key == 'ringcnn':
            raise ValueError('RingCNN-ST-B requires a TT sampling frequency.')
        adc = None
    elif str(adc_mhz) in ('1000', '250', '125'):
        adc = int(adc_mhz)
    else:
        raise ValueError('ADC must be 1000, 250, 125 or None (IC).')
    if key == 'ringcnn_ic' and adc is not None:
        raise ValueError('RingCNN-IC does not use a sampling frequency; pass adc_mhz=None.')
    name, score = MODELS[key]
    rep = 'IC' if adc is None else f'TT{adc}'
    label = ('RingCNN-IC' if key == 'ringcnn_ic' else
             f'RingCNN-ST-B {rep}' if key == 'ringcnn' else f'{name} {rep}')
    return name, score, adc, f'{name}_{rep}_4FF', label


def _style(root, style_path):
    if style_path is not None:
        p = Path(style_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(p)
        return p
    for p in (root / 'gamma_hadron_discrimination' / 'plots.mplstyle', root / 'plots.mplstyle'):
        if p.is_file():
            return p
    raise FileNotFoundError('Project plots.mplstyle not found.')


def _check_options(min_st_dist, max_st_dist, pe_min, threshold, bins=30, top_n=20):
    if not (0 <= min_st_dist <= max_st_dist and pe_min >= 0 and 0 <= threshold <= 1):
        raise ValueError('Invalid station cuts or score threshold.')
    if not isinstance(bins, int) or bins < 2 or not isinstance(top_n, int) or top_n < 1:
        raise ValueError('Invalid bins or top_n.')


def _load_ic_txt(folder, score):
    files = sorted(folder.glob('*.txt'))
    if not files:
        raise FileNotFoundError(f'No IC TXT predictions: {folder}')
    frames = []
    for file in files:
        arr = np.loadtxt(file, ndmin=2)
        if arr.shape[1] != 4:
            raise ValueError(f'Expected 4 TXT columns: {file}')
        y, p = arr[:, 2], arr[:, 3]
        keep = ~(np.isnan(y) & np.isnan(p))
        y, p = y[keep], p[keep]
        if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError(f'Invalid labels or scores: {file}')
        frames.append(pd.DataFrame({'IsThereMuon': y.astype(np.int8), score: p, 'source_file': file.stem}))
    return pd.concat(frames, ignore_index=True)


def _validate_identifier(value, field):
    """Validate a single directory or filename component."""
    if (not isinstance(value, str) or not value.strip()
            or value in ('.', '..') or Path(value).name != value
            or '\\' in value or '\x00' in value):
        raise ValueError(f'Invalid {field}.')
    return value


def _load_populations(root, identity, production, selection, min_st_dist, max_st_dist, pe_min, *, run_id=None):
    name, score, adc, model_name, label = identity
    frames = []
    legacy_ic = adc is None and name == "XGBoost"
    if legacy_ic and (min_st_dist, max_st_dist, pe_min) != (0, 700, 13):
        raise ValueError('Legacy IC predictions are prefiltered: use 0–700 m and 13 PE.')
    directory = 'HAWCSim_array' if legacy_ic else model_name
    prediction_root = root / 'output_files_ML' / directory
    if run_id is not None:
        if legacy_ic:
            raise ValueError('Legacy IC predictions do not support run_id.')
        prediction_root = prediction_root / 'runs' / _validate_identifier(run_id, 'run_id')
    for pop in ('test_protons', 'test_protons_SMONLY'):
        folder = prediction_root / pop / production / selection
        if legacy_ic:
            df = _load_ic_txt(folder, score)
        else:
            path = folder / f'station_scores_{model_name}.parquet'
            if not path.is_file():
                raise FileNotFoundError(f'Run Notebook 4 for {label} first: {path}')
            df = pd.read_parquet(path, columns=['source_file', 'IsThereMuon', score, 'T_C', 'total_pe'])
        frames.append(df)
    return tuple(frames)


def _groups(proton, smonly, score):
    for frame in (proton, smonly):
        p = frame[score].to_numpy(dtype=float)
        if frame.empty or not frame['IsThereMuon'].isin([0, 1]).all() or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError('Invalid or empty station population.')
    groups = (
        ('mu', 'red', r'Stations with $\mu^{\pm}$', proton.loc[proton.IsThereMuon == 1, score].to_numpy(dtype=float)),
        ('nonmu', 'black', r'Stations without $\mu^{\pm}$', proton.loc[proton.IsThereMuon == 0, score].to_numpy(dtype=float)),
        ('SMONLY', 'blue', r'Stations with single $\mu^{\pm}$', smonly.loc[smonly.IsThereMuon == 1, score].to_numpy(dtype=float)),
    )
    if any(len(x[3]) == 0 for x in groups):
        raise ValueError('At least one station group is empty.')
    return groups


def _ic_importance(root, production, selection, metadata_path=None, importance_path=None):
    """Use the saved IC gain TXT; do not invent a TT frequency or metadata."""
    meta = None
    if metadata_path is not None:
        path = Path(metadata_path).expanduser().resolve()
        meta = json.loads(path.read_text())
    elif importance_path is None:
        candidates = []
        for path in (root / 'models_ML').rglob('*_metadata.json'):
            try:
                m = json.loads(path.read_text())
            except (ValueError, OSError):
                continue
            if m.get('model_type') != 'XGBoost IC NOADC':
                continue
            if (m.get('min_st_dist'), m.get('max_st_dist'), m.get('pe_min')) != (0, 700, 13):
                continue
            context = str(path) + ' ' + str(m.get('training_file', ''))
            if production in context and selection in context:
                candidates.append((path, m))
        if len(candidates) != 1:
            raise FileNotFoundError('Cannot uniquely identify the IC importance metadata. Pass ic_metadata_path or ic_importance_path explicitly. Candidates: ' + str([str(p) for p, _ in candidates]))
        path, meta = candidates[0]
    if meta is not None:
        if meta.get('model_type') != 'XGBoost IC NOADC' or (meta.get('min_st_dist'), meta.get('max_st_dist'), meta.get('pe_min')) != (0, 700, 13):
            raise ValueError('IC metadata does not match the reference model and cuts.')
    if importance_path is None:
        importance_path = path.parent / meta['importance_file']
    else:
        importance_path = Path(importance_path).expanduser().resolve()
    gain = pd.read_csv(importance_path, sep=r'\s+', header=None, names=['feature', 'gain'], dtype={'feature': str, 'gain': float})
    if gain.feature.duplicated().any() or not np.isfinite(gain.gain).all() or (gain.gain < 0).any() or gain.gain.sum() <= 0:
        raise ValueError(f'Invalid IC gain file: {importance_path}')
    if meta is not None and not set(gain.feature).issubset(meta['feature_names']):
        raise ValueError('IC importance features do not match metadata.')
    return gain.set_index('feature').gain


def _plot_ic(groups, gain, save_dir, style, bins, threshold, top_n, overwrite, *,
             prefix='XGBoost_IC_4FF', title='XGBoost IC | 4FF'):
    """Plot station scores in the project format, with optional XGBoost gain."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    cut = f'{threshold:g}'.replace('.', 'p')
    stems = (f'{prefix}_single_station_probability_distribution',
             f'{prefix}_single_station_ICDF_threshold_Pmu_{cut}')
    if gain is not None:
        stems += (f'{prefix}_feature_importance_top{top_n}_gain',)
    paths = [save_dir / f'{stem}.{ext}' for stem in stems for ext in ('png','pdf')]
    if not overwrite and any(p.exists() for p in paths):
        raise FileExistsError('Figure output exists; use overwrite=True.')
    save_dir.mkdir(parents=True, exist_ok=True)
    def finish(fig, stem):
        fig.tight_layout()
        for ext in ('png','pdf'):
            fig.savefig(save_dir / f'{stem}.{ext}', dpi=300, bbox_inches='tight')
        plt.show()
        plt.close(fig)
    result = {'plots': [str(p) for p in paths]}
    with plt.style.context(str(style)), mpl.rc_context({'text.usetex':False, 'font.family':'DejaVu Serif','font.serif':['DejaVu Serif'],'mathtext.fontset':'dejavuserif'}):
        fig, ax = plt.subplots(figsize=(7,6))
        edges = np.linspace(0,1,bins+1)
        for _, color, label, values in groups:
            ax.hist(values, bins=edges, density=True, histtype='stepfilled', color=color, alpha=.10)
            ax.hist(values, bins=edges, density=True, histtype='step', color=color, linewidth=1.5, label=label)
        ax.set_title(title, fontsize=20)
        ax.set_xlabel(r'$P_{\mu}^{i}$', fontsize=20)
        ax.set_ylabel('Normalized Counts [A.U.]', fontsize=20)
        ax.set_xlim(0,1); ax.set_xticks(np.linspace(0,1,6)); ax.tick_params(labelsize=16)
        ax.legend(frameon=True, facecolor='white', edgecolor='black', fontsize=12)
        ax.grid(True, alpha=.2)
        finish(fig, stems[0])
        fig, ax = plt.subplots(figsize=(7,6))
        offsets = {'mu':(8,6), 'nonmu':(8,-12), 'SMONLY':(8,10)}
        for key, color, label, values in groups:
            counts, edges = np.histogram(values, bins=bins, range=(0,1))
            survival = np.r_[np.cumsum(counts[::-1])[::-1]/len(values), 0.0]
            ax.step(edges, survival, where='post', color=color, linewidth=1.5, label=label)
            fraction = float(np.mean(values >= threshold))
            result['IC80_'+key] = fraction
            ax.scatter(threshold, fraction, color=color, s=25, zorder=5)
            ax.annotate(f'{fraction:.3f}', xy=(threshold,fraction), xytext=offsets[key], textcoords='offset points', color=color, fontsize=12, bbox=dict(boxstyle='round,pad=0.15', facecolor='white',edgecolor=color))
        ax.axvline(threshold,color='gray',linestyle='--',linewidth=1)
        ax.set_title(title,fontsize=20); ax.set_xlabel(r'$P_{\mu}^{i}$',fontsize=24); ax.set_ylabel('Inverse CDF',fontsize=24)
        ax.set_xlim(-.05,1.05); ax.set_ylim(0,1.05); ax.set_xticks(np.linspace(0,1,6)); ax.set_yticks(np.linspace(0,1,6)); ax.tick_params(labelsize=18)
        ax.legend(frameon=True,facecolor='white',edgecolor='black',fontsize=12); ax.grid(True,alpha=.2)
        finish(fig, stems[1])
        # Cached neural-network scores do not require tree gain.
        if gain is None:
            return result
        normalized = (gain/gain.sum()).sort_values(ascending=False,kind='stable')
        chosen = normalized[normalized>0].head(top_n).copy()
        if 'T_C' in normalized and 'T_C' not in chosen and normalized['T_C']>0:
            chosen.loc['T_C'] = normalized['T_C']
        fig, ax = plt.subplots(figsize=(16,9)); x = np.arange(len(chosen))
        ax.bar(x,chosen.values,color='black',alpha=.10)
        ax.bar(x,chosen.values,facecolor='none',edgecolor='black',linewidth=1.5)
        ax.set_xticks(x,chosen.index,rotation=90); ax.tick_params(axis='x',labelsize=17); ax.tick_params(axis='y',labelsize=20)
        ax.set_ylabel('Normalized XGBoost Gain',fontsize=26); ax.set_yscale('log'); ax.set_title(title,fontsize=20); ax.grid(True,axis='y',alpha=.2)
        if 'T_C' in chosen:
            ax.get_xticklabels()[chosen.index.get_loc('T_C')].set_color('blue')
        finish(fig,stems[2])
        if 'T_C' in normalized:
            result['T_C_rank'] = int(normalized.index.get_loc('T_C')+1)
            result['T_C_normalized_gain'] = float(normalized['T_C'])
    return result


def run(model, adc_mhz=None, *, repo_root=None, production=PRODUCTION, selection=SELECTION,
        min_st_dist=0, max_st_dist=700, pe_min=13, bins=30, threshold=.8, top_n=20,
        style_path=None, overwrite=False, ic_metadata_path=None, ic_importance_path=None,
        run_id=None):
    """Generate the applicable Notebook 5 diagnostics for one model."""
    _check_options(min_st_dist,max_st_dist,pe_min,threshold,bins,top_n)
    root = _root(repo_root)
    ident = _identity(model,adc_mhz)
    name, score, adc, model_name, label = ident
    if name in ('RingCNN_ST_B', 'RingCNN'):
        return run_cached(model_name, score, adc, label=label,
                          repo_root=root, production=production, selection=selection,
                          min_st_dist=min_st_dist, max_st_dist=max_st_dist,
                          pe_min=pe_min, bins=bins, threshold=threshold,
                          style_path=style_path, overwrite=overwrite, run_id=run_id)
    if run_id is not None:
        raise NotImplementedError('Versioned run() is currently implemented for RingCNN-ST-B and RingCNN-IC.')
    style = _style(root,style_path)
    proton, smonly = _load_populations(root,ident,production,selection,min_st_dist,max_st_dist,pe_min)
    if adc is not None or name in ("LightGBM", "CatBoost"):
        module = importlib.import_module(f".{name}_test_models" if name == "LightGBM" else f".{name}_TT_test_models", package=__package__)
        path = root / 'models_ML' / model_name / production / selection / f'model_{model_name}.joblib'
        estimator, metadata = module.load_model(path, expected_adc_mhz=adc)
        plot_dir = root / 'pictures' / production / f'{model_name}_d{min_st_dist:g}{max_st_dist:g}_pe{pe_min:g}_500ns'
        result = module.plot_single_station_performance(proton_scores=proton,smonly_scores=smonly,model=estimator,metadata=metadata,save_dir=plot_dir,min_st_dist=min_st_dist,max_st_dist=max_st_dist,pe_min=pe_min,bins=bins,threshold=threshold,top_n=top_n,style_path=str(style),overwrite=overwrite)
    else:
        gain = _ic_importance(root,production,selection,ic_metadata_path,ic_importance_path)
        plot_dir = root / 'pictures' / production / 'XGB_IC_13peSM_13peBKG_13peTEST_d0700_500ns'
        result = _plot_ic(_groups(proton,smonly,score),gain,plot_dir,style,bins,threshold,top_n,overwrite)
        for key, text in [('mu','muons'),('nonmu','non-muons'),('SMONLY','SMONLY')]:
            print(f'ICDF {text} at P_mu={threshold:g}: {result["IC80_"+key]:.6f}')
        print(f'Figures saved in: {plot_dir}')
    return {**result,'model':label,'threshold':threshold,'plot_dir':str(plot_dir)}


def compare_models(models, *, repo_root=None, production=PRODUCTION, selection=SELECTION,
                   min_st_dist=0,max_st_dist=700,pe_min=13,threshold=.8,overwrite=False,
                   comparison_id=None):
    """Compare cached scores; entries are (model, adc) or (model, adc, run_id)."""
    _check_options(min_st_dist,max_st_dist,pe_min,threshold)
    root = _root(repo_root); rows = []
    if comparison_id is not None:
        _validate_identifier(comparison_id, 'comparison_id')
    for entry in models:
        if len(entry) == 2:
            model, adc = entry
            run_id = None
        elif len(entry) == 3:
            model, adc, run_id = entry
        else:
            raise ValueError('Expected (model, adc) or (model, adc, run_id).')
        if run_id is not None and comparison_id is None:
            raise ValueError('Provide comparison_id when comparing versioned models.')
        ident = _identity(model,adc)
        name,score,adc,model_name,label = ident
        proton,smonly = _load_populations(root,ident,production,selection,min_st_dist,max_st_dist,pe_min,run_id=run_id)
        if run_id is not None:
            label = f'{label} [{run_id}]'
        if name in ('RingCNN_ST_B', 'RingCNN'):
            proton = _filter_cached(proton, min_st_dist, max_st_dist, pe_min)
            smonly = _filter_cached(smonly, min_st_dist, max_st_dist, pe_min)
        elif adc is not None or name in ("LightGBM", "CatBoost"):
            module = importlib.import_module(f".{name}_test_models" if name == "LightGBM" else f".{name}_TT_test_models", package=__package__)
            proton = module.filter_predictions(proton,min_st_dist=min_st_dist,max_st_dist=max_st_dist,pe_min=pe_min)
            smonly = module.filter_predictions(smonly,min_st_dist=min_st_dist,max_st_dist=max_st_dist,pe_min=pe_min)
        groups = _groups(proton,smonly,score)
        rates = {key:float(np.mean(p>=threshold)) for key,_,_,p in groups}
        rows.append({'Model':label,'P_cut':threshold,'ICDF_muons':rates['mu'],'ICDF_nonmuons':rates['nonmu'],'ICDF_SMONLY':rates['SMONLY'],'LR_positive':rates['mu']/rates['nonmu'] if rates['nonmu']>0 else np.nan})
    if not rows:
        raise ValueError('No models provided.')
    df = pd.DataFrame(rows).set_index('Model')
    tag = '080' if threshold==.8 else f'{threshold:g}'.replace('.','p')
    suffix = '' if (min_st_dist,max_st_dist,pe_min,selection)==(0,700,13,SELECTION) else f'_d{min_st_dist:g}{max_st_dist:g}_pe{pe_min:g}_{selection}'
    if comparison_id is not None:
        suffix += f'_{comparison_id}'
    path = root / 'results_files_ML' / production / f'station_comparison_Pcut{tag}{suffix}.csv'
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True); df.to_csv(path)
    print(f'Results: {path}')
    return df


# ============================================================
# GENERIC ANALYSIS OF CACHED STATION SCORES
# ============================================================

def _filter_cached(frame, min_st_dist, max_st_dist, pe_min):
    """Apply the standard physical station selection."""
    return frame.loc[
        frame['T_C'].between(min_st_dist, max_st_dist, inclusive='both')
        & (frame['total_pe'] >= pe_min)
    ].copy()


def run_cached(model_name, score_column, adc_mhz=None, *, label=None,
               repo_root=None, production=PRODUCTION, selection=SELECTION,
               min_st_dist=0, max_st_dist=700, pe_min=13, bins=30,
               threshold=.8, style_path=None, overwrite=False, run_id=None):
    """Generate standard station plots and metrics from cached IC or TT scores.

    No estimator loading, training, inference, calibration or tree gain
    is required. Neural networks, hybrid classifiers and ensembles can
    use this interface if their saved predictions follow the cached Parquet schema.
    """
    from sklearn.metrics import precision_recall_curve, roc_auc_score, auc

    _check_options(min_st_dist, max_st_dist, pe_min, threshold, bins)
    if adc_mhz is None or str(adc_mhz).upper() == 'IC':
        adc_mhz = None
    elif str(adc_mhz) in ('1000', '250', '125'):
        adc_mhz = int(adc_mhz)
    else:
        raise ValueError('ADC must be 1000, 250, 125 MHz or None (IC).')
    if not isinstance(model_name, str) or not model_name or Path(model_name).name != model_name or model_name in ('.', '..') or '\\' in model_name:
        raise ValueError('Invalid model directory name.')
    root = _root(repo_root)
    style = _style(root, style_path)
    label = model_name if label is None else label
    title = label if '4FF' in label else f'{label} | 4FF'
    identity = (model_name, score_column, adc_mhz, model_name, label)

    proton, smonly = _load_populations(
        root, identity, production, selection,
        min_st_dist, max_st_dist, pe_min, run_id=run_id
    )
    if run_id is not None:
        label = f'{label} [{run_id}]'
        title = f'{title} | {run_id}'
    proton = _filter_cached(proton, min_st_dist, max_st_dist, pe_min)
    smonly = _filter_cached(smonly, min_st_dist, max_st_dist, pe_min)
    groups = _groups(proton, smonly, score_column)

    y_true = proton['IsThereMuon'].to_numpy(dtype=int)
    y_score = proton[score_column].to_numpy(dtype=float)
    precision, recall, _ = precision_recall_curve(y_true, y_score)

    plot_dir = root / 'pictures' / production / (
        f'{model_name}_d{min_st_dist:g}{max_st_dist:g}_pe{pe_min:g}_500ns'
    )
    if run_id is not None:
        plot_dir = plot_dir / 'runs' / run_id

    result = _plot_ic(
        groups=groups, gain=None, save_dir=plot_dir, style=style,
        bins=bins, threshold=threshold, top_n=20, overwrite=overwrite,
        prefix=model_name, title=title
    )
    tpr = result['IC80_mu']
    fpr = result['IC80_nonmu']
    result.update({
        'PR_AUC': float(auc(recall, precision)),
        'ROC_AUC': float(roc_auc_score(y_true, y_score)),
        'PR_baseline': float(y_true.mean()),
        'LR_positive': tpr / fpr if fpr > 0 else (np.inf if tpr > 0 else np.nan),
        'N_mu': int((y_true == 1).sum()),
        'N_nonmu': int((y_true == 0).sum()),
        'N_SMONLY': len(groups[2][3]),
        'model': label,
        'run_id': run_id,
        'threshold': threshold,
        'plot_dir': str(plot_dir),
    })

    print('\n' + '=' * 75)
    print(f'{label.upper()} | SINGLE-STATION PERFORMANCE')
    print('=' * 75)
    for key, text in [('mu', 'muons'), ('nonmu', 'non-muons'), ('SMONLY', 'SMONLY')]:
        print(f'ICDF {text} at P_mu={threshold:g}: {result["IC80_" + key]:.6f}')
    print(f'PR-AUC       : {result["PR_AUC"]:.6f}')
    print(f'ROC-AUC      : {result["ROC_AUC"]:.6f}')
    print(f'PR baseline  : {result["PR_baseline"]:.6f}')
    print(f'LR positive  : {result["LR_positive"]:.6f}')
    print(f'Muon stations     : {result["N_mu"]:,}')
    print(f'Non-muon stations : {result["N_nonmu"]:,}')
    print(f'SMONLY stations   : {result["N_SMONLY"]:,}')
    print(f'Figures saved in: {plot_dir}')
    return result
