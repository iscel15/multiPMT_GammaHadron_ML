"""Notebook 6: seven comparative panels for all 16 IC/TT classifiers.

Reads cached Notebook 4 predictions via gamma_hadron_analysis. No training,
inference or change to the shared event partition. All panel filenames are stable.
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

if __package__:
    from . import gamma_hadron_analysis as gh
else:
    import gamma_hadron_analysis as gh

ARCHITECTURES = ("XGBoost", "LightGBM", "CatBoost", "RingCNN")
REPRESENTATIONS = ("IC", "TT1000", "TT250", "TT125")
FREQUENCIES = (None, 1000, 250, 125)
COLORS = dict(zip(REPRESENTATIONS, ["#222222", "#4878A8", "#54A080", "#C48B48"]))
STYLES = dict(zip(REPRESENTATIONS, ["-", "--", "-.", ":"]))
D_LABEL = r"$D_\mu/n_T$"
PLOT_SETTINGS = {
    "text.usetex": False, "font.family": "DejaVu Serif",
    "mathtext.fontset": "dejavuserif", "axes.titlesize": 13,
    "axes.labelsize": 13, "legend.fontsize": 9, "figure.dpi": 110,
}


def model_entry(architecture, rep, adc, run_id):
    if architecture == "RingCNN":
        model = "RingCNN-IC" if adc is None else "RingCNN-ST-B"
        label = model if adc is None else f"{model} {rep}"
        return model, adc, run_id, label
    return architecture, adc, None, f"{architecture} {rep}"


def sample(events, primary, split):
    return events.loc[(events.primary == primary) & (events.partition == split),
                      "D_mu_norm"].to_numpy(float)


def gain(new, old):
    return 100 * (new / old - 1) if np.isfinite(new) and np.isfinite(old) and old > 0 else np.nan


def curves(g, p, thresholds):
    S = np.searchsorted(np.sort(g), thresholds, side="right") / len(g)
    B = np.searchsorted(np.sort(p), thresholds, side="right") / len(p)
    Q = np.divide(S, np.sqrt(B), out=np.full_like(S, np.nan), where=B > 0)
    return pd.DataFrame(dict(D_mu_threshold=thresholds, Gamma_efficiency=S,
                             Proton_FPR=B, Quality_factor=Q))


def _save_show(fig, folder, name, show, overwrite, dpi):
    paths = [folder / f"{name}.{ext}" for ext in ("png", "pdf")]
    try:
        for path in paths:
            if path.exists() and not overwrite:
                raise FileExistsError(path)
        for path in paths:
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
        if show:
            from IPython.display import display, Image
            display(Image(filename=str(paths[0]), width=1500))
        return paths
    finally:
        plt.close(fig)


def run(*, repo_root=None, production=gh.PRODUCTION, selection=gh.SELECTION,
        p_cut=0.8, target_eff=0.8, min_st_dist=0, max_st_dist=700,
        pe_min=13, run_id="extended_v1", overwrite=True, show=True,
        show_tables=False, dpi=300, figures_dir=None, results_dir=None):
    """Generate seven original-format panels extended to all four architectures.

    Returns the tables and cached event-level analyses as a dictionary.
    Missing model predictions or mismatched event populations are errors.
    Zero observed background stays zero; Q and rejection remain undefined.
    """
    root = gh.find_root(repo_root)
    if run_id is None:
        raise ValueError("Specify the RingCNN run_id (e.g. extended_v1).")
    opts = dict(repo_root=root, production=production, selection=selection,
                p_cut=p_cut, target_eff=target_eff, min_st_dist=min_st_dist,
                max_st_dist=max_st_dist, pe_min=pe_min, optimize=False)
    cfg = gh.configuration("RingCNN-IC", None, run_id=run_id, **opts)
    tag = f"model_comparison_{cfg.cut_tag}_DmuNorm"
    figures_dir = (Path(figures_dir) if figures_dir is not None else
                   root / "pictures" / production / tag / "all_models")
    results_dir = (Path(results_dir) if results_dir is not None else
                   root / "results_files_ML" / production / tag / "all_models")
    normalized_analyses = {}
    fixed_rows, val_rows, gain_rows, checks = [], [], [], []
    reference = None
    for architecture in ARCHITECTURES:
        for rep, adc in zip(REPRESENTATIONS, FREQUENCIES):
            model, adc, version, label = model_entry(architecture, rep, adc, run_id)
            original = gh.analyze(model, adc, run_id=version, discriminant="sum",
                                  save=False, verbose=False, **opts)
            events = original.events.copy()
            n = events.n_stations.to_numpy(float)
            if not np.isfinite(n).all() or (n <= 0).any():
                raise ValueError(f"{label}: invalid shower multiplicity.")
            events["D_mu_norm"] = events.D_mu.to_numpy(float) / n
            if not events.D_mu_norm.between(0, 1 + 1e-12).all():
                raise ValueError(f"{label}: invalid normalized discriminant.")
            current = events.set_index(["primary", "event_id"]).sort_index()[
                ["partition", "n_stations", "n_mu_true"]]
            if reference is None:
                reference = current.copy()
            if (not current.index.equals(reference.index)
                    or not current.partition.equals(reference.partition)):
                raise ValueError(f"{label}: inconsistent event IDs or partition.")
            checks.append(dict(Model=label, Showers=len(events), Selected_stations=int(n.sum()),
                Station_count_mismatches=int((current.n_stations != reference.n_stations).sum()),
                Truth_count_mismatches=int((current.n_mu_true != reference.n_mu_true).sum())))
            gv, pv = (sample(events, primary, "validation") for primary in ("gamma", "proton"))
            g, p = (sample(events, primary, "test") for primary in ("gamma", "proton"))
            if (len(gv), len(pv), len(g), len(p)) != (300, 500, 329, 609):
                raise ValueError(f"{label}: unexpected population sizes.")
            cf, cv = np.percentile(g, 100 * target_eff), np.percentile(gv, 100 * target_eff)
            mf = gh.evaluate_at_cut(g, p, cf, p_cut)
            mt = gh.evaluate_at_cut(g, p, cv, p_cut)
            mv = gh.evaluate_at_cut(gv, pv, cv, p_cut)
            of = original.metrics.loc["Fixed gamma efficiency"]
            ot = original.metrics.loc["Validation-selected cut"]
            common = dict(Model=label, Architecture=architecture, Representation=rep)
            fixed_rows.append(dict(**common, **mf))
            val_rows.append(dict(**common, **mt, Validation_gamma_eff=mv["Gamma_efficiency"],
                                 Validation_protons=mv["Surviving_protons"], Validation_Q=mv["Quality_factor"]))
            gain_rows.append(dict(**common,
                Q_original_fixed=of["Quality_factor"], Q_normalized_fixed=mf["Quality_factor"],
                Gain_fixed_pct=gain(mf["Quality_factor"], of["Quality_factor"]),
                Q_original_test=ot["Quality_factor"], Q_normalized_test=mt["Quality_factor"],
                Gain_test_pct=gain(mt["Quality_factor"], ot["Quality_factor"]),
                Original_test_protons=int(ot["Surviving_protons"]),
                Normalized_test_protons=mt["Surviving_protons"]))
            normalized_analyses[(architecture, rep)] = dict(
                label=label, events=events, original=original,
                gamma_test=g, proton_test=p, gamma_validation=gv, proton_validation=pv,
                cut_fixed=cf, cut_validation=cv, metrics_fixed=mf, metrics_test=mt,
                metrics_validation=mv, fpr=curves(g, p, np.unique(np.r_[g, p])),
                quality=curves(g, p, np.percentile(g, np.linspace(0, 100, 20))))

    fixed = pd.DataFrame(fixed_rows).set_index("Model")
    validation = pd.DataFrame(val_rows).set_index("Model")
    improvements = pd.DataFrame(gain_rows).set_index("Model")
    consistency = pd.DataFrame(checks).set_index("Model")
    if consistency[["Station_count_mismatches", "Truth_count_mismatches"]].to_numpy().any():
        warnings.warn("Station or truth counts differ across classifiers. Check population consistency before interpreting comparisons.")
    tables = {"normalized_fixed_results": fixed,
              "normalized_validation_results": validation,
              "normalization_improvements": improvements,
              "normalized_consistency": consistency}

    figures_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    names = ("01_normalized_distribution_linear", "02_normalized_distribution_log",
             "03_normalized_cdf", "04_normalized_fpr", "05_normalized_quality",
             "06_original_vs_normalized_quality", "07_relative_quality_improvement")
    if not overwrite:
        planned = [figures_dir / f"{name}.{ext}" for name in names for ext in ("png", "pdf")]
        planned += [results_dir / f"{name}.csv" for name in tables]
        for path in planned:
            if path.exists():
                raise FileExistsError(path)
    for name, table in tables.items():
        table.to_csv(results_dir / f"{name}.csv")
    if show_tables:
        from IPython.display import display
        for name, table in tables.items():
            display(table)

    xmax = max(0.01, min(1.0, 1.05 * max(
        max(r["gamma_test"].max(), r["proton_test"].max())
        for r in normalized_analyses.values())))
    bins = np.linspace(0, xmax, 65)
    n_arch, n_rep = len(ARCHITECTURES), len(REPRESENTATIONS)
    paths = []

    def finish(fig, name):
        paths.extend(_save_show(fig, figures_dir, name, show, overwrite, dpi))

    with mpl.rc_context():
        style_path = root / "gamma_hadron_discrimination" / "plots.mplstyle"
        if not style_path.is_file():
            style_path = root / "plots.mplstyle"
        if style_path.is_file():
            plt.style.use(str(style_path))
        mpl.rcParams.update(PLOT_SETTINGS)

        # 1–2: architecture rows and representation columns, as in original.
        for log, name in zip((False, True), names[:2]):
            fig, axes = plt.subplots(n_arch, n_rep, figsize=(18, 14.5),
                                     sharex=True, sharey=True, layout="constrained")
            for i, architecture in enumerate(ARCHITECTURES):
                for j, rep in enumerate(REPRESENTATIONS):
                    ax, r = axes[i, j], normalized_analyses[(architecture, rep)]
                    for key, color, label in [("gamma_test", "black", r"$\gamma$"),
                                              ("proton_test", "red", "p")]:
                        data = r[key]
                        ax.hist(data, bins=bins, density=True, histtype="step", color=color,
                                lw=1.5, label=f"{label} | mean={data.mean():.4f}")
                    ax.axvspan(0, r["cut_validation"], color="gray", alpha=0.12)
                    ax.axvline(r["cut_validation"], color="gray", ls="--", lw=1)
                    if log:
                        ax.set_yscale("log")
                    ax.set(xlim=(0, xmax), title=r["label"])
                    if i == n_arch - 1:
                        ax.set_xlabel(D_LABEL)
                    if j == 0:
                        ax.set_ylabel("Probability density")
                    ax.legend(loc="upper right")
                    ax.grid(alpha=0.15)
            fig.suptitle(f"Normalized discriminant | {'Logarithmic' if log else 'Linear'} distributions",
                         fontsize=19)
            finish(fig, name)

        # 3–5: one panel per architecture, with all four representations.
        panel_titles = [("cdf", "Cumulative distributions"), ("fpr", "Proton FPR vs gamma efficiency"),
                        ("quality", "Quality factor")]
        for (kind, title), name in zip(panel_titles, names[2:5]):
            fig, axes = plt.subplots(1, n_arch, figsize=(22, 5.6),
                                     sharex=True, sharey=True, layout="constrained")
            for ax, architecture in zip(axes, ARCHITECTURES):
                for rep in REPRESENTATIONS:
                    r = normalized_analyses[(architecture, rep)]
                    if kind == "cdf":
                        for key, color in [("gamma_test", "black"), ("proton_test", "red")]:
                            x, count = np.unique(r[key], return_counts=True)
                            y = np.cumsum(count) / count.sum()
                            ax.step(np.r_[x, xmax], np.r_[y, 1.0], where="post", color=color,
                                    ls=STYLES[rep], lw=1.6)
                    else:
                        c = r[kind]
                        # Do not introduce artificial FPR floors or finite Q for zero background.
                        y = c.Proton_FPR.where(c.Proton_FPR > 0) if kind == "fpr" else c.Quality_factor
                        ax.plot(c.Gamma_efficiency, y, color=COLORS[rep], ls=STYLES[rep],
                                lw=1.8, label=rep)
                        m = r["metrics_test"]
                        v = m["Proton_FPR"] if kind == "fpr" else m["Quality_factor"]
                        if np.isfinite(v) and v > 0:
                            ax.scatter(m["Gamma_efficiency"], v, color=COLORS[rep],
                                       edgecolor="black", s=33, zorder=5)
                if kind == "cdf":
                    ax.set(xlim=(0, xmax), ylim=(5e-4, 1.2), yscale="log", xlabel=D_LABEL)
                    handles = [Line2D([0], [0], color="black", label=r"$\gamma$"),
                               Line2D([0], [0], color="red", label="p")]
                    handles += [Line2D([0], [0], color="gray", ls=STYLES[rep], label=rep)
                                for rep in REPRESENTATIONS]
                    ax.legend(handles=handles, loc="lower right", ncol=2)
                else:
                    ax.axvline(target_eff, color="gray", ls=":", lw=1)
                    ax.set(xlim=(0, 1.02), xlabel=r"Gamma efficiency, $\epsilon_\gamma$")
                    if kind == "fpr":
                        ax.set(yscale="log", ylim=(0.8 / 609, 1.2))
                    else:
                        ax.set_ylim(bottom=0)
                    ax.legend(loc="best")
                ax.set_title(architecture)
                ax.grid(alpha=0.2)
            axes[0].set_ylabel({"cdf": "CDF", "fpr": r"Proton FPR, $\epsilon_p$",
                                "quality": r"$Q=\epsilon_\gamma/\sqrt{\epsilon_p}$"}[kind])
            fig.suptitle(f"Normalized discriminant | {title}", fontsize=19)
            finish(fig, name)

        # 6: original vs normalized Q at fixed efficiency and validation cut.
        fig, axes = plt.subplots(2, n_arch, figsize=(22, 9), sharey="row", layout="constrained")
        x = np.arange(n_rep)
        for i, suffix in enumerate(("fixed", "test")):
            for j, architecture in enumerate(ARCHITECTURES):
                ax = axes[i, j]
                t = improvements.loc[improvements.Architecture == architecture].set_index(
                    "Representation").reindex(REPRESENTATIONS)
                for offset, col, color, name in [
                        (-0.18, f"Q_original_{suffix}", "#B0B0B0", r"$D_\mu$"),
                        (0.18, f"Q_normalized_{suffix}", "#4878A8", D_LABEL)]:
                    v = t[col].to_numpy(float)
                    bars = ax.bar(x + offset, np.where(np.isfinite(v), v, 0.0), 0.36,
                                  color=color, edgecolor="black", lw=0.6, label=name)
                    ax.bar_label(bars, labels=[f"{a:.2f}" if np.isfinite(a) else "—" for a in v],
                                 padding=3, fontsize=9, rotation=90)
                ax.set_xticks(x, REPRESENTATIONS)
                ax.set_title(f"{architecture} | {'Fixed efficiency' if i == 0 else 'Validation cut'}")
                ax.margins(y=0.24)
                ax.grid(axis="y", alpha=0.2)
                ax.set_axisbelow(True)
                if j == 0:
                    ax.set_ylabel("Quality factor")
                ax.legend(loc="upper left")
        fig.suptitle("Original vs normalized quality factor", fontsize=19)
        finish(fig, names[5])

        # 7: relative Q improvements, symmetric shared color scale.
        matrices = [improvements.pivot(index="Representation", columns="Architecture",
                    values=f"Gain_{suffix}_pct").reindex(index=REPRESENTATIONS,
                    columns=ARCHITECTURES).to_numpy(float) for suffix in ("fixed", "test")]
        finite = np.concatenate([m[np.isfinite(m)] for m in matrices])
        vmax = max(1.0, np.abs(finite).max()) if finite.size else 1.0
        norm = mpl.colors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
        for ax, m, title in zip(axes, matrices, ("Fixed gamma efficiency", "Validation-selected cut")):
            im = ax.imshow(m, cmap="RdYlGn", norm=norm, aspect="auto")
            ax.set_xticks(np.arange(n_arch), ARCHITECTURES)
            ax.set_yticks(np.arange(n_rep), REPRESENTATIONS)
            ax.set_title(title)
            for i, j in np.ndindex(m.shape):
                v = m[i, j]
                ax.text(j, i, f"{v:+.2f}%" if np.isfinite(v) else "—",
                        ha="center", va="center", color="black", fontsize=12)
        fig.colorbar(im, ax=axes, label="Relative Q improvement [%]")
        fig.suptitle("Impact of multiplicity normalization", fontsize=19)
        finish(fig, names[6])

    return dict(**tables, analyses=normalized_analyses, figures=paths,
                figures_dir=figures_dir, results_dir=results_dir)
