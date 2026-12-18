"""Notebook 6: shared event-level analysis for IC and TT classifiers.

Only reads cached station predictions. No training or inference.
Default: P_cut=0.8, common frozen event partition, 80% gamma target.
The legacy IC TXT files are already station-filtered and rounded.
Muon counts refer to muon-positive stations, not individual particles.
Versioned predictions and station-normalized discriminants are supported.
D_mu in normalized output is the active discriminant; D_mu_original is the raw sum.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

PRODUCTION = '100160TeV_025deg_4FF_180R175h_Black'
SELECTION = '13petrain_13petest_500ns'
MODELS = {
    'xgboost': ('XGBoost', 'XGB', 'Pmu_xgb'),
    'lightgbm': ('LightGBM', 'LGBM', 'Pmu_lgbm'),
    'catboost': ('CatBoost', 'CB', 'Pmu_catboost'),
    'ringcnn': ('RingCNN_ST_B', 'RingCNN_ST_B', 'Pmu_ringcnn'),
    'ringcnn_ic': ('RingCNN', 'RingCNN', 'Pmu_ringcnn'),
}
EXPECTED = {('gamma', 'validation'): 300, ('proton', 'validation'): 500,
            ('gamma', 'test'): 329, ('proton', 'test'): 609}


def find_root(repo_root=None):
    root = Path.cwd().resolve() if repo_root is None else Path(repo_root).expanduser().resolve()
    for path in (root, *root.parents):
        if (path / 'dfs_feats').is_dir() and (path / 'py_code' / 'models').is_dir():
            return path
    raise FileNotFoundError('Repository root not found.')


def _component(value, name):
    if not isinstance(value, str) or not value or value in ('.', '..') or Path(value).name != value or '\\' in value:
        raise ValueError(f'Invalid {name}: {value!r}')
    return value


@dataclass(frozen=True)
class Configuration:
    root: Path
    algorithm: str
    adc_mhz: int | None
    production: str = PRODUCTION
    selection: str = SELECTION
    p_cut: float = 0.8
    target_eff: float = 0.8
    min_st_dist: float = 0
    max_st_dist: float = 700
    pe_min: float = 13
    optimize: bool = False
    prediction_directory: str | None = None
    score_column_override: str | None = None
    partition_override: Path | None = None
    run_id: str | None = None
    discriminant: str = "sum"

    @property
    def algorithm_name(self): return MODELS[self.algorithm][0]
    @property
    def representation(self): return 'IC' if self.adc_mhz is None else f'TT{self.adc_mhz}'
    @property
    def model_name(self): return f'{self.algorithm_name}_{self.representation}_4FF'
    @property
    def display_name(self):
        if self.algorithm == 'ringcnn_ic':
            return 'RingCNN-IC'
        name = 'RingCNN-ST-B' if self.algorithm == 'ringcnn' else self.algorithm_name
        return f'{name} {self.representation}'
    @property
    def title(self):
        title = f'{self.display_name} | 4FF'
        if self.run_id is not None: title += f' | {self.run_id}'
        return title
    @property
    def label(self):
        label = self.display_name
        if self.run_id is not None: label += f' [{self.run_id}]'
        return label
    @property
    def normalized(self): return self.discriminant == 'normalized'
    @property
    def discriminant_label(self): return r'$\widetilde{D}_\mu$' if self.normalized else r'$D_\mu$'
    @property
    def version_tag(self): return '_DmuNorm' if self.normalized else ''
    def _output_dir(self, path):
        return path if self.run_id is None else path / 'runs' / self.run_id
    @property
    def legacy_ic(self): return self.algorithm == 'xgboost' and self.adc_mhz is None and self.prediction_directory is None
    @property
    def score_column(self): return self.score_column_override or MODELS[self.algorithm][2]
    @property
    def directory_tag(self):
        suffix = '' if self.adc_mhz is None and self.algorithm == 'xgboost' else '_4FF'
        return f'{MODELS[self.algorithm][1]}_{self.representation}{suffix}'
    @property
    def cut_tag(self):
        tag = 'PcutOpt' if self.optimize else ('Pcut080' if self.p_cut == 0.8 else f'Pcut{self.p_cut:.12g}'.replace('.', 'p'))
        if self.target_eff != 0.8:
            tag += f'_gammaEff{self.target_eff:.12g}'.replace('.', 'p')
        if self.selection != SELECTION:
            tag += f'_{self.selection}'
        return tag
    @property
    def prediction_root(self):
        directory = self.prediction_directory or ('HAWCSim_array' if self.legacy_ic else self.model_name)
        return self._output_dir(self.root / 'output_files_ML' / directory)
    @property
    def partition_path(self):
        return self.partition_override or (self.root / 'results_files_ML' / self.production /
            'XGB_TT1000_4FF_d0700_pe13_500ns' / 'event_level_Dmu.csv')
    @property
    def distance_tag(self): return f'd{self.min_st_dist:g}{self.max_st_dist:g}'
    @property
    def results_dir(self):
        tag = f'{self.directory_tag}_{self.distance_tag}_pe{self.pe_min:g}_500ns'
        return self._output_dir(self.root / 'results_files_ML' / self.production / (tag + self.version_tag))
    @property
    def plot_dir(self):
        tag = f'{self.directory_tag}_13peSM_13peBKG_13peTEST_{self.distance_tag}_500ns'
        if self.pe_min != 13:
            tag += f'_pe{self.pe_min:g}'
        return self._output_dir(self.root / 'pictures' / self.production / (tag + self.version_tag))


def configuration(model, adc_mhz=None, *, repo_root=None, production=PRODUCTION,
                  selection=SELECTION, p_cut=0.8, target_eff=0.8, optimize=False,
                  min_st_dist=0, max_st_dist=700, pe_min=13,
                  prediction_directory=None, score_column=None, partition_path=None,
                  run_id=None, discriminant='sum'):
    aliases = {'xgb':'xgboost', 'lgbm':'lightgbm', 'cb':'catboost',
               'ringcnn-st-b':'ringcnn', 'ringcnn_st_b':'ringcnn',
               'ringcnn-ic':'ringcnn_ic'}
    key = str(model).strip().lower()
    key = aliases.get(key, key)
    if key not in MODELS:
        raise ValueError(f'Unknown model: {model}. Choose XGBoost, LightGBM, CatBoost, RingCNN-ST-B or RingCNN-IC.')
    if adc_mhz is None or str(adc_mhz).upper() == 'IC':
        adc = None
    elif str(adc_mhz) in ('1000', '250', '125'):
        adc = int(adc_mhz)
    else:
        raise ValueError('ADC must be 1000, 250, 125 or None (IC).')
    if not (0 <= p_cut <= 1 and 0 < target_eff < 1 and 0 <= min_st_dist <= max_st_dist and pe_min >= 0):
        raise ValueError('Invalid cuts or target efficiency.')
    if key == 'ringcnn' and adc is None:
        raise ValueError('RingCNN-ST-B requires a TT sampling frequency.')
    if key == 'ringcnn_ic' and adc is not None:
        raise ValueError('RingCNN-IC does not use a sampling frequency; pass adc_mhz=None.')
    if discriminant not in ('sum', 'normalized'):
        raise ValueError("Use discriminant='sum' or 'normalized'.")
    if run_id is not None:
        _component(run_id, 'run_id')
        if key == 'xgboost' and adc is None and prediction_directory is None:
            raise ValueError('Legacy IC predictions do not support run_id.')
    cfg = Configuration(find_root(repo_root), key, adc, production, selection,
                        p_cut, target_eff, min_st_dist, max_st_dist, pe_min, optimize,
                        prediction_directory, score_column,
                        Path(partition_path).expanduser().resolve() if partition_path else None,
                        run_id, discriminant)
    if cfg.legacy_ic and (min_st_dist, max_st_dist, pe_min) != (0, 700, 13):
        raise ValueError('Legacy IC TXT files cannot be re-filtered: use the original 0–700 m, 13 PE selection.')
    return cfg


def load_partition(cfg):
    df = pd.read_csv(cfg.partition_path, dtype={'source_file': str})
    if df['source_file'].isna().any():
        raise ValueError('Missing event IDs in reference partition.')
    df['event_id'] = df['source_file'].map(lambda v: Path(v).stem)
    df = df[['primary', 'event_id', 'partition']].copy()
    if df.duplicated(['primary','event_id']).any():
        raise ValueError('Duplicate event IDs in reference partition.')
    actual = df.groupby(['primary','partition']).size().to_dict()
    if actual != EXPECTED:
        raise ValueError(f'Unexpected reference partition: {actual}')
    return df


def _validate_scores(p, y, source):
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError(f'Invalid station probabilities: {source}')
    if not np.isin(y, [0, 1]).all():
        raise ValueError(f'Invalid station labels: {source}')


def load_station_events(cfg):
    """Return {(primary, event_id): (probabilities, binary truth)}."""
    events = {}
    def add(primary, event_id, p, y):
        key = (primary, Path(str(event_id)).stem)
        if key in events:
            raise ValueError(f'Duplicate event ID: {key}')
        _validate_scores(p, y, key)
        events[key] = (p, y.astype(np.int8))
    for primary, population in [('gamma', 'test_gammas'), ('proton', 'test_protons')]:
        folder = cfg.prediction_root / population / cfg.production / cfg.selection
        if cfg.legacy_ic:
            files = sorted(folder.glob('*.txt'))
            if not files:
                raise FileNotFoundError(f'No IC TXT predictions: {folder}')
            for file in files:
                arr = np.loadtxt(file, ndmin=2)
                if arr.shape[1] != 4:
                    raise ValueError(f'Expected 4 TXT columns: {file}')
                y, p = arr[:, 2], arr[:, 3]
                # Only paired NaN padding is discarded. Other invalid values fail.
                keep = ~(np.isnan(y) & np.isnan(p))
                add(primary, file.stem, p[keep], y[keep])
        else:
            path = folder / f'station_scores_{cfg.model_name}.parquet'
            if not path.is_file():
                raise FileNotFoundError(f'Run Notebook 4 for {cfg.label} first: {path}')
            cols = ['source_file', cfg.score_column, 'IsThereMuon', 'T_C', 'total_pe']
            df = pd.read_parquet(path, columns=cols)
            if df['source_file'].isna().any():
                raise ValueError(f'Missing event IDs: {path}')
            for source, group in df.groupby('source_file', sort=True):
                sel = group.loc[group['T_C'].between(cfg.min_st_dist, cfg.max_st_dist) &
                                (group['total_pe'] >= cfg.pe_min)]
                add(primary, source, sel[cfg.score_column].to_numpy(dtype=float),
                    sel['IsThereMuon'].to_numpy())
    return events


def build_event_table(stations, partition, p_cut, *, discriminant="sum"):
    expected = set(zip(partition.primary, partition.event_id))
    if set(stations) != expected:
        raise ValueError(f'Event IDs mismatch: missing={list(expected-set(stations))[:5]}, '
                         f'extra={list(set(stations)-expected)[:5]}')
    records = []
    for row in partition.itertuples(index=False):
        p, y = stations[(row.primary, row.event_id)]
        tagged = p >= p_cut
        truth = y == 1
        tp = tagged & truth
        fp = tagged & ~truth
        records.append(dict(primary=row.primary, event_id=row.event_id,
                            partition=row.partition, D_mu=float(p[tagged].sum()),
                            n_stations=len(p), n_tagged=int(tagged.sum()),
                            n_mu_true=int(truth.sum()), n_mu_tagged_true=int(tp.sum()),
                            n_false_tags=int(fp.sum()), n_missed_mu=int((truth & ~tagged).sum()),
                            D_mu_TP=float(p[tp].sum()), D_mu_FP=float(p[fp].sum()),
                            sum_all_scores=float(p.sum())))
    events = pd.DataFrame(records)
    if discriminant == 'normalized':
        empty = events.n_stations <= 0
        if empty.any():
            raise ValueError('Normalized D_mu undefined for zero selected stations: '
                             + str(events.loc[empty, ['primary','event_id']].head().to_dict('records')))
        events['D_mu_original'] = events['D_mu']
        events['D_mu_norm'] = events.D_mu_original / events.n_stations
        events['D_mu'] = events['D_mu_norm']
    elif discriminant != 'sum':
        raise ValueError('Invalid discriminant.')
    return events


def _sample(events, primary, split, column='D_mu'):
    return events.loc[(events.primary == primary) & (events.partition == split), column].to_numpy()


def optimize_station_threshold(stations, partition, target_eff=0.8, *, discriminant="sum"):
    """Optional historical 300-point scan, using validation only."""
    expected = set(zip(partition.primary, partition.event_id))
    if set(stations) != expected:
        raise ValueError('Cannot optimize with mismatched event IDs.')
    groups = {primary: [stations[(primary, row.event_id)][0]
                        for row in partition.itertuples(index=False)
                        if row.primary == primary and row.partition == 'validation']
              for primary in ('gamma','proton')}
    thresholds = np.linspace(0,1,300)
    # Sort once and use suffix sums for the full threshold scan.
    def scan(arrays):
        result = []
        for p in arrays:
            p = np.sort(p)
            sums = np.r_[np.cumsum(p[::-1])[::-1], 0.]
            values = sums[np.searchsorted(p, thresholds, side='left')]
            if discriminant == 'normalized':
                if not len(p): raise ValueError('Normalized D_mu undefined for zero selected stations.')
                values = values / len(p)
            result.append(values)
        return np.asarray(result)
    g, p = scan(groups['gamma']), scan(groups['proton'])
    cuts = np.percentile(g, 100*target_eff, axis=0)
    fpr = np.mean(p <= cuts, axis=0)
    table = pd.DataFrame({'P_cut':thresholds, 'D_mu_cut_validation':cuts, 'proton_FPR_validation':fpr})
    # Preserve historical first-minimum tie rule.
    return float(thresholds[np.argmin(fpr)]), table


def evaluate_at_cut(gamma, proton, d_cut, p_cut):
    ng, np_ = int(np.sum(gamma <= d_cut)), int(np.sum(proton <= d_cut))
    S, B = ng/len(gamma), np_/len(proton)
    return {'P_cut':p_cut, 'D_mu_cut':float(d_cut), 'Gamma_efficiency':S,
            'Surviving_gammas':ng, 'Surviving_protons':np_, 'Proton_FPR':B,
            'Rejection':1/B if B else np.nan, 'Quality_factor':S/np.sqrt(B) if B else np.nan}


@dataclass
class Analysis:
    config: Configuration
    events: pd.DataFrame
    metrics: pd.DataFrame
    fpr: pd.DataFrame
    quality: pd.DataFrame
    p_cut: float
    threshold_scan: pd.DataFrame | None = None

    @property
    def gammas(self): return _sample(self.events, 'gamma', 'test')
    @property
    def protons(self): return _sample(self.events, 'proton', 'test')
    @property
    def validation_cut(self): return float(self.metrics.loc['Validation-selected cut','D_mu_cut'])


def _write_csv(df, path, overwrite, *, index=False):
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index)


def save_results(result, overwrite=True):
    cfg = result.config
    tag = cfg.cut_tag
    files = {'event_level_Dmu': (result.events, False),
             'gamma_hadron_metrics': (result.metrics, True),
             'fpr_vs_effgamma': (result.fpr, False),
             'quality_factor': (result.quality, False)}
    if result.threshold_scan is not None:
        files['station_threshold_optimization'] = (result.threshold_scan, False)
    for name, (df, index) in files.items():
        _write_csv(df, cfg.results_dir / f'{name}_{tag}.csv', overwrite, index=index)
    # Separate metadata; never overwrite the frozen partition CSV.
    path = cfg.results_dir / f'analysis_metadata_{tag}.json'
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    path.write_text(json.dumps(dict(model=cfg.label, adc_mhz=cfg.adc_mhz,
        p_cut=result.p_cut, target_eff=cfg.target_eff, production=cfg.production,
        selection=cfg.selection, partition=str(cfg.partition_path), prediction_root=str(cfg.prediction_root),
        min_st_dist=cfg.min_st_dist, max_st_dist=cfg.max_st_dist, pe_min=cfg.pe_min,
        run_id=cfg.run_id, discriminant=cfg.discriminant,
        D_mu_definition="sum of tagged scores / n_stations" if cfg.normalized else "sum of tagged scores",
        optimize=cfg.optimize, quality_percentiles=list(np.linspace(0,100,20)),
        count_definition='muon-positive stations, not individual muons'), indent=2))


def analyze(model, adc_mhz=None, *, save=True, overwrite=True, verbose=True, **kwargs):
    cfg = configuration(model, adc_mhz, **kwargs)
    partition = load_partition(cfg)
    stations = load_station_events(cfg)
    p_cut, scan = cfg.p_cut, None
    if cfg.optimize:
        p_cut, scan = optimize_station_threshold(stations, partition, cfg.target_eff, discriminant=cfg.discriminant)
    events = build_event_table(stations, partition, p_cut, discriminant=cfg.discriminant)
    g, p = _sample(events,'gamma','test'), _sample(events,'proton','test')
    gv = _sample(events,'gamma','validation')
    test_cut = np.percentile(g, 100*cfg.target_eff)
    val_cut = np.percentile(gv, 100*cfg.target_eff)
    metrics = pd.DataFrame({
        'Fixed gamma efficiency':evaluate_at_cut(g,p,test_cut,p_cut),
        'Validation-selected cut':evaluate_at_cut(g,p,val_cut,p_cut)}).T
    thr = np.unique(np.r_[g,p])
    fpr = pd.DataFrame(dict(D_mu_threshold=thr,
        Gamma_efficiency=np.searchsorted(np.sort(g),thr,side='right')/len(g),
        Proton_FPR=np.searchsorted(np.sort(p),thr,side='right')/len(p)))
    qt = np.percentile(g,np.linspace(0,100,20))
    S = np.searchsorted(np.sort(g),qt,side='right')/len(g)
    B = np.searchsorted(np.sort(p),qt,side='right')/len(p)
    Q = np.divide(S,np.sqrt(B),out=np.full_like(S,np.nan),where=B>0)
    quality = pd.DataFrame(dict(D_mu_threshold=qt,Gamma_efficiency=S,Proton_FPR=B,Quality_factor=Q))
    result = Analysis(cfg,events,metrics,fpr,quality,p_cut,scan)
    if save: save_results(result,overwrite)
    if verbose:
        print(f'{cfg.title} | {cfg.discriminant} | P_cut = {p_cut:.6f}')
        print(f'Validation: {len(gv)} gammas, {len(_sample(events,"proton","validation"))} protons')
        print(f'Test: {len(g)} gammas, {len(p)} protons')
        print(f'Mean D_mu: gammas = {g.mean():.6f}; protons = {p.mean():.6f}')
        _display(metrics.round(6))
        if np.isfinite(Q).any():
            i = np.nanargmax(Q)
            print(f'Maximum sampled Q (descriptive): {Q[i]:.6f}; gamma efficiency: {S[i]:.6f}; proton FPR: {B[i]:.6f}')
        if save: print(f'Results: {cfg.results_dir}')
    return result


def _display(table):
    try:
        from IPython.display import display
        display(table)
    except ImportError:
        print(table.to_string())


def _style(cfg):
    path = cfg.root / 'gamma_hadron_discrimination' / 'plots.mplstyle'
    if not path.is_file(): path = cfg.root / 'plots.mplstyle'
    if not path.is_file(): raise FileNotFoundError(f'Missing project style: {path}')
    plt.style.use(str(path))
    mpl.rcParams.update({'text.usetex':False,'font.family':'DejaVu Serif',
        'font.serif':['DejaVu Serif'],'mathtext.fontset':'dejavuserif'})


def _axes(ax, title, xlabel, ylabel, *, tick_size=22, tick_length=6):
    for spine in ax.spines.values(): spine.set_linewidth(2)
    ax.tick_params(axis='both',which='major',labelsize=tick_size,length=tick_length)
    ax.minorticks_off()
    ax.set_xlabel(xlabel,fontsize=24); ax.set_ylabel(ylabel,fontsize=24)
    ax.set_title(title,fontsize=20,pad=10); ax.grid(True,alpha=.2)


def _legend(ax, fontsize=13, **kwargs):
    return ax.legend(fontsize=fontsize,edgecolor='black',facecolor='white',framealpha=1,**kwargs)


def _save_figure(fig, result, suffix, overwrite, show):
    cfg = result.config
    cfg.plot_dir.mkdir(parents=True,exist_ok=True)
    fig.tight_layout()
    paths = []
    for ext in ('png','pdf'):
        path = cfg.plot_dir / f'{cfg.model_name}_{cfg.cut_tag}_{suffix}.{ext}'
        if path.exists() and not overwrite:
            plt.close(fig); raise FileExistsError(path)
        fig.savefig(path,dpi=300,bbox_inches='tight'); paths.append(path)
    if show: plt.show()
    plt.close(fig)
    return paths


def plot_diagnostics(result, *, overwrite=True, show=True):
    """The five diagnostic figures; one shared XGBoost TT reference style.

    Keep existing LightGBM filename suffixes for report compatibility.
    """
    cfg = result.config
    g,p,cut = result.gammas,result.protons,result.validation_cut
    files = []
    names = ('Dmu_distribution','Dmu_distribution_log','Dmu_CDF','FPR_vs_effgamma','quality_factor') if cfg.algorithm == 'lightgbm' else ('event_discriminant_linear','event_discriminant_log','event_cdf','fpr_vs_effgamma','signal_to_sqrt_background')
    with mpl.rc_context():
        _style(cfg)
        # Normalized scores are bounded by one; use the full observed range.
        upper = min(1., max(.1, np.ceil(max(g.max(),p.max(),cut)*20)/20)) if cfg.normalized else None
        bins = np.linspace(0,upper if cfg.normalized else max(100,g.max(),p.max()),90)
        for log,suffix in zip((False,True),names[:2]):
            fig,ax = plt.subplots(figsize=(7,6))
            for data,color,label in [(p,'red','p'),(g,'black',r'$\gamma$')]:
                ax.hist(data,bins=bins,density=True,histtype='step',color=color,linewidth=1.5,
                        label=f'{label}\nmean = {data.mean():.{4 if cfg.normalized else 2}f}\nentries = {len(data)}')
            ax.axvspan(0,cut,color='black',alpha=.10,label=r'$\gamma$ acceptance')
            _axes(ax,cfg.title,cfg.discriminant_label,'Normalized Counts [a.u.]')
            ax.set_xlim(-.02*upper,upper*1.02) if cfg.normalized else ax.set_xlim(-1,65 if log else 60)
            if log: ax.set_yscale('log'); ax.set_ylim(bottom=5e-5)
            _legend(ax); files += _save_figure(fig,result,suffix,overwrite,show)
        fig,ax = plt.subplots(figsize=(7,6))
        for data,color,label in [(p,'red','p'),(g,'black',r'$\gamma$')]:
            x,counts = np.unique(data,return_counts=True)
            y = np.cumsum(counts)/len(data)
            # Extend the plateau to the right plot edge without inventing F=0 values.
            ax.step(np.r_[x,max(upper if cfg.normalized else 31,x[-1])],np.r_[y,1.],where='post',color=color,linewidth=1.5,
                    label=f'{label} | entries = {len(data)}')
        ax.axvspan(0,cut,color='black',alpha=.10,label=r'$\gamma$ acceptance')
        _axes(ax,cfg.title,cfg.discriminant_label,'CDF')
        ax.set_yscale('log'); ax.set_ylim(5e-5,1.5)
        ax.set_xlim(-.02*upper,upper*1.02) if cfg.normalized else ax.set_xlim(-2,31)
        ax.text(.97,.08,f'Test proton FPR = {np.mean(p<=cut):.3e}',transform=ax.transAxes,
                ha='right',fontsize=12,bbox=dict(facecolor='white',edgecolor='black'))
        _legend(ax); files += _save_figure(fig,result,names[2],overwrite,show)
        fig,ax = plt.subplots(figsize=(7,6))
        ax.plot(result.fpr.Gamma_efficiency,np.ma.masked_less_equal(result.fpr.Proton_FPR.to_numpy(),0),
                color='black',linewidth=1.8,label=f'p\nentries = {len(p)}\n$\\gamma$\nentries = {len(g)}')
        _axes(ax,cfg.title,r'Efficiency, $\epsilon_\gamma$','FPR')
        ax.set_yscale('log'); ax.set_xlim(-.1,1.1); ax.set_ylim(.51e-3,1.6)
        ax.set_xticks([0,.2,.4,.6,.8,1]); _legend(ax,14)
        files += _save_figure(fig,result,names[3],overwrite,show)
        fig,ax = plt.subplots(figsize=(7,6))
        ax.plot(result.quality.Gamma_efficiency,result.quality.Quality_factor,color='black',linewidth=1.8)
        _axes(ax,cfg.title,r'$S$',r'$S/\sqrt{B}$')
        ax.set_xlim(0,1.1); ax.set_xticks([0,.2,.4,.6,.8,1])
        files += _save_figure(fig,result,names[4],overwrite,show)
    print(f'Figures: {cfg.plot_dir}')
    return files

# ============================================================
# MUON-POSITIVE STATION COUNTING (IC CELLS 17–25)
# ============================================================

def _binned_response(n, d, width, minimum):
    """Disjoint integer-count bins; include the largest observed count."""
    if len(n) == 0:
        return pd.DataFrame(columns=['left','right','center','mean_count','entries','mean_D_mu','sem_D_mu'])
    start = int(n.min()) // width * width
    edges = np.arange(start, int(n.max()) + width + 1, width)
    rows = []
    for lo, hi in zip(edges[:-1],edges[1:]):
        mask = (n >= lo) & (n < hi)
        if mask.sum() > minimum:
            rows.append(dict(left=lo,right=hi,center=(lo+hi)/2,
                mean_count=float(n[mask].mean()),entries=int(mask.sum()),
                mean_D_mu=float(d[mask].mean()),sem_D_mu=float(d[mask].std(ddof=0)/np.sqrt(mask.sum()))))
    return pd.DataFrame(rows,columns=['left','right','center','mean_count','entries','mean_D_mu','sem_D_mu'])


def fit_muon_counting(result, *, mode='all', calibration_split='validation'):
    """Weighted fit D_mu = a N + b, then N_hat=(D_mu-b)/a.

    mode='all': truth-positive stations before the probability cut.
    mode='tagged': truth-positive stations surviving the probability cut.
    WLS is the analytic solution of the linear chi-square used in the IC.
    Fit against the mean true count per bin (rather than its midpoint).
    Test-relative residuals use the actual event count, never the bin center.
    """
    if result.config.normalized:
        raise ValueError('Muon-count calibration requires the unnormalized D_mu sum.')
    if mode not in ('all','tagged') or calibration_split not in ('validation','test'):
        raise ValueError('Use mode=all/tagged and calibration_split=validation/test.')
    column = 'n_mu_true' if mode == 'all' else 'n_mu_tagged_true'
    width, minimum = (5,20) if mode == 'all' else (1,10)
    def proton_data(split):
        return result.events.loc[(result.events.primary=='proton') &
                                 (result.events.partition==split)].copy()
    cal, test = proton_data(calibration_split),proton_data('test')
    cal_bins = _binned_response(cal[column].to_numpy(),cal.D_mu.to_numpy(),width,minimum)
    used = cal_bins.loc[cal_bins.sem_D_mu > 0].copy()
    if len(used) < 3:
        raise ValueError(f'{result.config.label}, {mode}: fewer than three populated calibration bins '
                         'with positive uncertainty. No reliable two-parameter fit.')
    x,y,sigma = (used[k].to_numpy(dtype=float) for k in ('mean_count','mean_D_mu','sem_D_mu'))
    X = np.column_stack([x,np.ones(len(x))]); Xw = X/sigma[:,None]; yw = y/sigma
    beta,_,rank,_ = np.linalg.lstsq(Xw,yw,rcond=None)
    if rank != 2 or not np.isfinite(beta).all() or beta[0] <= 0:
        raise ValueError(f'{result.config.label}, {mode}: invalid calibration slope or rank.')
    cov = np.linalg.inv(Xw.T@Xw)
    a,b = map(float,beta)
    errors = np.sqrt(np.diag(cov))
    chi2 = float(np.sum(((y-X@beta)/sigma)**2))
    test['N_true'] = test[column]
    test['N_reco'] = (test.D_mu-b)/a
    truth = test.N_true.to_numpy(dtype=float)
    reco = test.N_reco.to_numpy(dtype=float)
    test['relative_error'] = np.divide(reco-truth,truth,out=np.full_like(truth,np.nan),where=truth>0)
    test_bins = _binned_response(truth,test.D_mu.to_numpy(),width,minimum)
    resolution_rows = []
    for row in test_bins.itertuples(index=False):
        mask = (truth >= row.left) & (truth < row.right) & (truth > 0)
        # Preserve the sign convention of the IC bias/resolution panel.
        err = -test.loc[mask,'relative_error'].to_numpy()
        if len(err) > minimum:
            lo,hi = np.percentile(err,[16,84])
            resolution_rows.append(dict(left=row.left,right=row.right,center=row.center,
                mean_count=float(truth[mask].mean()),entries=len(err),resolution=(hi-lo)/2,
                bias=float(err.mean()),bias_sem=float(err.std(ddof=1)/np.sqrt(len(err)))))
    resolution = pd.DataFrame(resolution_rows,columns=['left','right','center','mean_count','entries','resolution','bias','bias_sem'])
    return dict(mode=mode,column=column,calibration_split=calibration_split,bin_width=width,
        min_entries_exclusive=minimum,a=a,b=b,a_error=float(errors[0]),b_error=float(errors[1]),
        covariance=cov,chi2=chi2,ndf=len(used)-2,calibration_bins=cal_bins,
        used_bins=used,test_bins=test_bins,resolution=resolution,events=test)


def _residual_plot(result, study, *, low_count=False, overwrite=True, show=True):
    data = study['events']; mode=study['mode']
    selection = data.N_true > 0
    if low_count: selection &= data.N_true < 20
    delta = data.loc[selection,'relative_error'].to_numpy()
    if not len(delta):
        warnings.warn(f'No positive-count test events for {mode}, low_count={low_count}.')
        return [],None
    p16,p84 = np.percentile(delta,[16,84]); bias=float(delta.mean()); resolution=float((p84-p16)/2)
    fig,ax = plt.subplots(figsize=(7,6))
    count,bins,_ = ax.hist(delta,bins=20 if low_count else (25 if mode=='all' else 30),
                           histtype='step',color='black',linewidth=1.5,density=True)
    centers=(bins[:-1]+bins[1:])/2
    mask=(centers>=p16)&(centers<=p84)
    ax.bar(centers[mask],count[mask],width=np.diff(bins)[mask],align='center',color='gray',alpha=.3,edgecolor='none')
    ax.axvline(bias,linestyle='--',linewidth=1.5,color='red')
    _axes(ax,result.config.title,r'$(\hat{N}_{\mu}-N_{\mu})/N_{\mu}$','Normalized Counts [a.u.]',tick_length=4)
    # The displayed ranges match the IC diagnostic panels. The statistics use all selected events.
    ax.set_xticks([-2,-1,0,1,2]); ax.set_xlim(-2.5,2.5) if mode=='tagged' else ax.set_xlim(-2.1,2.1)
    ymax = 1.6 if low_count else (2.3 if mode=='all' else 1.75)
    ax.set_yticks(np.arange(0,ymax,.2)); ax.set_ylim(0,ymax)
    handles=[Line2D([0],[0],color='red',linestyle='--',linewidth=2),Patch(facecolor='gray',alpha=.3),Line2D([],[],linestyle='none')]
    _legend(ax,14,handles=handles,labels=[f'Mean = {bias:.2f}',rf'$\sigma_{{68\%}}$ = {resolution:.2f}',f'entries = {len(delta)}'])
    tag=f'muon_{mode}' + ('_test_calibrated' if study['calibration_split']=='test' else '')
    tag += '_residual' + ('_Nlt20' if low_count else '')
    paths=_save_figure(fig,result,tag,overwrite,show)
    return paths,dict(mode=mode,subset='0<N<20' if low_count else 'N>0',entries=len(delta),bias=bias,resolution_68=resolution,p16=p16,p84=p84)


def plot_muon_counting(result, *, modes=('all','tagged'), calibration_split='validation', overwrite=True, show=True):
    """IC counting study: five all-muon-station panels and four tagged panels.

    Default calibration uses validation protons; all response, residual and
    resolution diagnostics use test protons. Fit failure is explicit and
    never fabricates coefficients. Test calibration is exploratory only.
    """
    if isinstance(modes,str): modes=(modes,)
    if calibration_split=='test':
        warnings.warn('Test calibration is descriptive; do not interpret it as independent performance.')
    if not modes or any(m not in ('all','tagged') for m in modes):
        raise ValueError('modes must contain all and/or tagged.')
    # Fit both requested modes first, to avoid a partial figure set if calibration fails.
    studies={mode:fit_muon_counting(result,mode=mode,calibration_split=calibration_split) for mode in modes}
    cfg=result.config; files=[]; summary=[]; residuals=[]
    # Keep test-calibrated exploratory files separate from the default validation study.
    with mpl.rc_context():
        _style(cfg)
        for mode,study in studies.items():
            data=study['events']; n=data.N_true.to_numpy(); d=data.D_mu.to_numpy()
            bins=study['test_bins']; a,b=study['a'],study['b']; r=study['resolution']
            tag=f'muon_{mode}'
            if calibration_split=='test': tag += '_test_calibrated'
            fig,ax=plt.subplots(figsize=(7,6))
            h=ax.hist2d(n,d,bins=20,cmap='viridis',norm=LogNorm(vmin=1))
            if not bins.empty:
                ax.errorbar(bins.mean_count,bins.mean_D_mu,yerr=bins.sem_D_mu,fmt='o',color='black',
                            markersize=6,elinewidth=1.4,markeredgewidth=1.2)
            xx=np.linspace(0,max(100,n.max()),300)
            line,=ax.plot(xx,a*xx+b,color='black',linewidth=1.8)
            _axes(ax,cfg.title,r'$N_\mu$',r'$\sum_i P_\mu^i$',tick_size=24,tick_length=4)
            ax.set_xlim(-3,n.max()+5) if mode=='all' else ax.set_xlim(-1,n.max()+3)
            ax.set_ylim(-3,55) if mode=='all' else ax.set_ylim(-1,d.max()+5)
            cbar=fig.colorbar(h[3],ax=ax); cbar.ax.tick_params(labelsize=16)
            fitlabel=(f'Fit ({calibration_split})\n$a = {a:.3f} \\pm {study["a_error"]:.3f}$\n'
                      f'$b = {b:.3f} \\pm {study["b_error"]:.3f}$\n'
                      f'$\\chi^2$/ndf = {study["chi2"]:.1f}/{study["ndf"]}')
            legend=_legend(ax,12,handles=[line],labels=[fitlabel],loc='upper left')
            _legend(ax,12,handles=[Line2D([],[],linestyle='none')],labels=[f'Hist\nentries = {len(n)}'],
                    loc='upper left',bbox_to_anchor=(0,.80),handlelength=0,handletextpad=0)
            ax.add_artist(legend)
            files+=_save_figure(fig,result,tag+'_response',overwrite,show)
            # Count histogram (IC: 15 bins for all, 10 for tagged).
            fig,ax=plt.subplots(figsize=(7,6))
            ax.hist(n,color='black',histtype='step',bins=15 if mode=='all' else 10,linewidth=1.5)
            _axes(ax,cfg.title,r'$N_\mu$','Counts',tick_length=4)
            files+=_save_figure(fig,result,tag+'_true_count',overwrite,show)
            # Combined resolution and bias panels.
            fig,axs=plt.subplots(1,2,figsize=(14,6))
            axs[0].scatter(r.mean_count,r.resolution,color='black',s=45,edgecolors='black',linewidths=1)
            axs[1].errorbar(r.mean_count,r.bias,yerr=r.bias_sem,fmt='o',color='red',markersize=6,markeredgewidth=1)
            for ax,ylabel in zip(axs,[r'$\sigma_{68\%}(1-\hat{N}_{\mu}/N_{\mu})$',r'$\langle 1-\hat{N}_{\mu}/N_{\mu}\rangle$']):
                _axes(ax,cfg.title,r'$N_\mu$',ylabel,tick_length=4)
                ax.set_ylabel(ylabel,fontsize=26)
                ax.set_xticks([0,10,20,30,40,50,60,70] if mode=='all' else [0,5,10,15,20])
                ax.set_xlim(6,62) if mode=='all' else ax.set_xlim(2,17)
            axs[0].set_yticks(np.arange(0,.81,.1) if mode=='all' else [.1,.3,.5,.7,.9])
            axs[0].set_ylim(.075,.85) if mode=='all' else axs[0].set_ylim(0,1.1)
            axs[1].set_yticks([-.3,-.15,0,.15,.3]); axs[1].set_ylim(-.35,.35)
            files+=_save_figure(fig,result,tag+'_bias_resolution',overwrite,show)
            for low_count in ([False,True] if mode=='all' else [False]):
                paths,row=_residual_plot(result,study,low_count=low_count,overwrite=overwrite,show=show)
                files+=paths
                if row is not None: residuals.append(row)
            # Keep calibration and all numerical results, including values outside plot limits.
            for name,df in [('calibration_bins',study['calibration_bins']),('test_bins',bins),
                            ('bias_resolution',r),('reconstructed_counts',data)]:
                _write_csv(df,cfg.results_dir/f'{tag}_{name}_{cfg.cut_tag}.csv',overwrite)
            summary.append(dict(mode=mode,calibration_split=calibration_split,a=a,b=b,
                a_error=study['a_error'],b_error=study['b_error'],chi2=study['chi2'],ndf=study['ndf'],
                cov_ab=float(study['covariance'][0,1]),mean_true_count=float(n.mean()),
                mean_reconstructed_count=float(data.N_reco.mean())))
    summary_df=pd.DataFrame(summary); residual_df=pd.DataFrame(residuals)
    calib_tag='' if calibration_split=='validation' else '_test_calibrated'
    _write_csv(summary_df,cfg.results_dir/f'muon_calibration{calib_tag}_{cfg.cut_tag}.csv',overwrite)
    _write_csv(residual_df,cfg.results_dir/f'muon_residual_summary{calib_tag}_{cfg.cut_tag}.csv',overwrite)
    _display(summary_df.round(6)); _display(residual_df.round(6))
    return dict(studies=studies,calibration=summary_df,residuals=residual_df,files=files)


def run(model, adc_mhz=None, *, stage='diagnostic', overwrite=True, show=True, **kwargs):
    """One-cell entry point. stage='diagnostic', 'full', or 'numerical'."""
    if stage not in ('diagnostic','full','numerical'):
        raise ValueError('Use stage=diagnostic, full or numerical.')
    if stage == 'full' and kwargs.get('discriminant', 'sum') == 'normalized':
        raise ValueError('Use stage=diagnostic or numerical for normalized D_mu.')
    result=analyze(model,adc_mhz,overwrite=overwrite,**kwargs)
    if stage in ('diagnostic','full'):
        plot_diagnostics(result,overwrite=overwrite,show=show)
    if stage=='full':
        plot_muon_counting(result,overwrite=overwrite,show=show)
    return result


def compare_models(models, *, repo_root=None, overwrite=True, save=True, comparison_id=None, **kwargs):
    """Recompute from cached predictions to avoid stale CSVs. No figures or inference."""
    results=[]; fixed=[]; validation=[]; checks=[]
    if not models: raise ValueError('Provide at least one (model, adc_mhz) pair.')
    if comparison_id is not None: _component(comparison_id, 'comparison_id')
    for entry in models:
        options = dict(kwargs)
        if len(entry) == 2:
            model,adc = entry
        elif len(entry) == 3:
            model,adc,options['run_id'] = entry
        else:
            raise ValueError('Expected (model, adc) or (model, adc, run_id).')
        if save and options.get('run_id') is not None and comparison_id is None:
            raise ValueError('Provide comparison_id for versioned comparisons.')
        result=analyze(model,adc,repo_root=repo_root,save=False,verbose=False,**options)
        if any(r.config.label == result.config.label for r in results):
            raise ValueError(f'Duplicate model: {result.config.label}')
        results.append(result)
        label=result.config.label
        print(f'Processed: {label}')
        fixed.append({'Model':label,**result.metrics.loc['Fixed gamma efficiency'].to_dict()})
        validation.append({'Model':label,**result.metrics.loc['Validation-selected cut'].to_dict()})
    ref=results[0].events.set_index(['primary','event_id']).sort_index()
    for result in results:
        current=result.events.set_index(['primary','event_id']).sort_index()
        if not current.index.equals(ref.index):
            raise ValueError('Event IDs differ between models.')
        checks.append(dict(Model=result.config.label,station_count_mismatches=int((current.n_stations!=ref.n_stations).sum()),
            truth_count_mismatches=int((current.n_mu_true!=ref.n_mu_true).sum()),
            partition_mismatches=int((current.partition!=ref.partition).sum())))
    fixed=pd.DataFrame(fixed).set_index('Model'); validation=pd.DataFrame(validation).set_index('Model')
    consistency=pd.DataFrame(checks).set_index('Model')
    def styled(table):
        return table.style.format({'P_cut':'{:.2f}','D_mu_cut':'{:.6f}','Gamma_efficiency':'{:.6f}',
            'Surviving_gammas':'{:.0f}','Surviving_protons':'{:.0f}','Proton_FPR':'{:.6f}',
            'Rejection':'{:.3f}','Quality_factor':'{:.6f}'},na_rep='Undefined').highlight_max(
            subset=['Rejection','Quality_factor'],color='#d4edda').highlight_min(
            subset=['Proton_FPR','Surviving_protons'],color='#d4edda')
    # Preserve the comparative table column names previously used in Notebook 6.
    rename={'Gamma_efficiency':'Gamma efficiency','Surviving_gammas':'Surviving gammas','Surviving_protons':'Surviving protons',
            'Proton_FPR':'Proton FPR','Quality_factor':'Quality factor'}
    print('\nMODEL COMPARISON | FIXED GAMMA EFFICIENCY'); _display(styled(fixed))
    print('\nMODEL COMPARISON | VALIDATION-SELECTED CUT'); _display(styled(validation))
    print(f'\nStation and truth counts relative to {results[0].config.label}'); _display(consistency)
    if consistency.to_numpy().any(): warnings.warn('Some shower counts differ; verify the station selections before interpreting the comparison.')
    if save:
        cfg=results[0].config
        directory=cfg.root/'results_files_ML'/cfg.production/f'model_comparison_{cfg.cut_tag}{cfg.version_tag}'
        if comparison_id is not None: directory=directory/comparison_id
        _write_csv(fixed.rename(columns=rename),directory/'fixed_gamma_efficiency.csv',overwrite,index=True)
        _write_csv(validation.rename(columns=rename),directory/'validation_selected_cut.csv',overwrite,index=True)
        _write_csv(consistency,directory/'station_population_consistency.csv',overwrite,index=True)
        print(f'Results: {directory}')
    return dict(fixed=fixed,validation=validation,consistency=consistency,analyses=results)
