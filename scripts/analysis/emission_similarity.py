#!/usr/bin/env python3
"""State emission discriminability: pairwise cosine similarity and Gini index.

Reads {analysis_dir}/{method}/{bin,bw}_emissions/state_emissions.tsv and
computes, per method × emission type:

  1. Mean pairwise cosine similarity between states — higher means states look
     more alike, i.e. a less discriminative label space. Only plotted for the
     inter-dataset binarized comparison (plot_out_binem).
  2. Mean per-state Gini index — higher means signal concentrated in a few
     marks, i.e. a sharper, more specific state signature.

Bigwig (continuous) emissions are expected to show lower Gini than binarized
ones, which is what motivates overlap-based rather than emission-based label
transfer.
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import matplotlib
import seaborn as sns
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from utils import (METHOD_ORDER, DISPLAY_NAMES, scatter_points, strip_points,
                   save_fig, fig_width, STRIP_SIZE, BAR_STYLE, TITLE_STYLE,
                   AXIS_FONTSIZE, TICK_FONTSIZE,
                   LEGEND_FONTSIZE, LEGEND_TITLE_FONTSIZE, LABEL_FONTSIZE,
                   set_style)

set_style()


METHODS_POOLED = [m for m in METHOD_ORDER
                  if not m.endswith("_rep1") and not m.endswith("_rep2")]

EMISSION_COLORS = {
    "bin": "#5B8DB8",
    "bw":  "#E07B54",
}
EMISSION_LABELS = {
    "bin": "Binarized",
    "bw":  "Bigwig (continuous)",
}
EMISSION_TYPES = ["bin", "bw"]
EMISSION_SUBDIRS = {
    "bin": "bin_emissions",
    "bw":  "bw_emissions",
}


def _load_emissions_tsv(path):
    """Load state_emissions.tsv; return (states, mat, marks) or None."""
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path, sep="\t", index_col=0)
        if df.empty:
            return None
        return list(df.index), df.values.astype(float), list(df.columns)
    except Exception:
        return None


def _analysis_base(analysis_dir, method):
    """Analysis subdirectory for *method*; 'ref' lives one level above the
    variant dir (analysis/ref/ rather than analysis/ovlp/ref/).
    """
    if method == "ref":
        return os.path.join(os.path.dirname(analysis_dir), "ref")
    return os.path.join(analysis_dir, method)


def _pairwise_cosine_sim(mat):
    """Mean, std and raw values of all pairwise cosine similarities.

    mat : (n_states, n_marks) — each row is a state emission vector.
    """
    n = len(mat)
    if n < 2:
        return np.nan, np.nan, np.array([])
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    normed = mat / np.where(norms > 0, norms, 1.0)
    sims = (normed @ normed.T)[np.triu_indices(n, k=1)]
    return float(np.mean(sims)), float(np.std(sims)), sims


def _gini_index(vec):
    """Gini coefficient of one state's emission vector: 0 = signal equal across
    all marks, 1 = all signal in one mark.
    """
    vec = np.abs(np.asarray(vec, dtype=float))
    total = vec.sum()
    if total == 0:
        return np.nan
    vec = np.sort(vec)
    n = len(vec)
    return float((2.0 * np.dot(np.arange(1, n + 1), vec) / (n * total)) - (n + 1.0) / n)


def _mean_gini(mat):
    """Mean, std and raw values of per-state Gini indices."""
    ginis = np.array([_gini_index(row) for row in mat])
    valid = ginis[~np.isnan(ginis)]
    if len(valid) == 0:
        return np.nan, np.nan, valid
    return (float(np.mean(valid)),
            float(np.std(valid) if len(valid) > 1 else 0.0),
            valid)


def collect_records(datasets, analysis_dirs, methods):
    """DataFrame of dataset, method, emission_type, mean/std sim and gini, plus
    the raw sims/ginis for point overlays.

    Only rows whose TSV exists are produced, so missing bigwig emission files
    degrade the plots gracefully instead of raising.
    """
    records = []
    for ds, adir in zip(datasets, analysis_dirs):
        for method in methods:
            base = _analysis_base(adir, method)
            for etype in EMISSION_TYPES:
                path = os.path.join(base, EMISSION_SUBDIRS[etype],
                                    "state_emissions.tsv")
                res = _load_emissions_tsv(path)
                if res is None:
                    continue
                _, mat, _ = res
                mean_sim, std_sim, sims = _pairwise_cosine_sim(mat)
                mean_g, std_g, ginis = _mean_gini(mat)
                records.append({
                    "dataset":       ds,
                    "method":        method,
                    "emission_type": etype,
                    "mean_sim":      mean_sim,
                    "std_sim":       std_sim,
                    "mean_gini":     mean_g,
                    "std_gini":      std_g,
                    "sims":          np.asarray(sims, dtype=float),
                    "ginis":         np.asarray(ginis, dtype=float),
                })
    return pd.DataFrame(records)


def _grouped_bars(ax, methods, df_slice, y_col, err_col, points_col=None):
    """Grouped bars (bin/bw hue) for the methods list on *ax*.

    points_col : column holding the raw observations behind each mean, which
        are scattered on top of the bars.
    """
    n = len(methods)
    width = 0.35
    offsets = {"bin": -width / 2, "bw": width / 2}
    x = np.arange(n)

    for etype in EMISSION_TYPES:
        means, errs, points = [], [], []
        for method in methods:
            row = df_slice[
                (df_slice["method"] == method) &
                (df_slice["emission_type"] == etype)
            ]
            means.append(float(row[y_col].iloc[0]) if not row.empty else np.nan)
            errs.append(float(row[err_col].iloc[0]) if not row.empty else np.nan)
            points.append(row[points_col].iloc[0]
                          if points_col and not row.empty else [])

        means, errs = np.array(means), np.array(errs)
        ax.bar(x + offsets[etype], np.nan_to_num(means),
               width=width * 0.9, color=EMISSION_COLORS[etype],
               label=EMISSION_LABELS[etype], edgecolor=BAR_STYLE["edgecolor"], linewidth=BAR_STYLE["linewidth"])
        valid = ~np.isnan(means) & ~np.isnan(errs)
        if valid.any():
            ax.errorbar(x[valid] + offsets[etype], means[valid],
                        yerr=errs[valid], fmt="none", color="black",
                        capsize=1.5, linewidth=BAR_STYLE["err_kws"]["linewidth"])
        for xi, vals in zip(x, points):
            scatter_points(ax, xi + offsets[etype], vals,
                           jitter=width * 0.3, size=3)

    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY_NAMES.get(m, m) for m in methods],
                       rotation=45, ha="right", fontsize=TICK_FONTSIZE)
    ax.tick_params(axis="y", labelsize=TICK_FONTSIZE)
    ax.grid(axis="y", alpha=0.3, linewidth=0.5)
    ax.legend(fontsize=LEGEND_FONTSIZE, title_fontsize=LEGEND_TITLE_FONTSIZE,
              bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)


def _label_and_save(fig, ax, ylabel, title, xlabel, outpath):
    ax.set_ylabel(ylabel, fontsize=AXIS_FONTSIZE)
    ax.set_title(title, **TITLE_STYLE)
    ax.set_xlabel(xlabel, fontsize=AXIS_FONTSIZE, color="grey")
    save_fig(fig, outpath)


def _plot_per_dataset(df_ds, dataset, y_col, err_col, points_col, ylabel,
                      title_metric, title_note, xlabel_note, outpath):
    methods = [m for m in METHODS_POOLED if m in df_ds["method"].values]
    if not methods:
        print(f"  skipping {outpath}: no data")
        return
    fig, ax = plt.subplots(figsize=(fig_width(max(3, len(methods) * 0.45)), 2.7))
    _grouped_bars(ax, methods, df_ds, y_col, err_col, points_col=points_col)
    _label_and_save(fig, ax,
                    ylabel=ylabel,
                    title=f"{title_metric} — {dataset}\n({title_note})",
                    xlabel=xlabel_note,
                    outpath=outpath)


def plot_gini_per_dataset(df_ds, dataset, outpath):
    _plot_per_dataset(
        df_ds, dataset,
        y_col="mean_gini", err_col="std_gini", points_col="ginis",
        ylabel="Mean Gini index\n(across states)",
        title_metric="State emission Gini index",
        # title_note="higher = signal concentrated in fewer marks = more specific state",
        # xlabel_note="mean ± std of per-state Gini coefficients (points: states)",
        outpath=outpath,
    )


def _aggregate(df, methods, y_col, std_col):
    rows = []
    for method in methods:
        for etype in EMISSION_TYPES:
            vals = df[(df["method"] == method) &
                      (df["emission_type"] == etype)][y_col].dropna().values
            if len(vals) == 0:
                continue
            rows.append({
                "method":        method,
                "emission_type": etype,
                y_col:           float(np.mean(vals)),
                std_col:         float(np.std(vals)) if len(vals) > 1 else 0.0,
                "points":        np.asarray(vals, dtype=float),
            })
    return pd.DataFrame(rows)


def _plot_summary(df, datasets, y_col, std_col, ylabel,
                  title_metric, title_note, outpath):
    methods = [m for m in METHODS_POOLED if m in df["method"].values]
    if not methods:
        print(f"  skipping {outpath}: no data")
        return
    df_agg = _aggregate(df, methods, y_col, std_col)
    if df_agg.empty:
        return
    n_ds = df[df["method"].isin(methods)]["dataset"].nunique()
    fig, ax = plt.subplots(figsize=(fig_width(max(3, len(methods) * 0.45)), 2.7))
    _grouped_bars(ax, methods, df_agg, y_col, std_col, points_col="points")
    _label_and_save(fig, ax,
                    ylabel=ylabel,
                    title=f"{title_metric} — all datasets\n({title_note}; n={n_ds})",
                    xlabel=f"mean ± std across {n_ds} datasets (points: individual datasets)",
                    outpath=outpath)


def plot_gini_summary(df, datasets, outpath):
    _plot_summary(df, datasets,
                  y_col="mean_gini", std_col="std_gini",
                  ylabel="Mean Gini index\n(across states)",
                  title_metric="State emission Gini index",
                  title_note="higher = signal concentrated in fewer marks = more specific state",
                  outpath=outpath)


def _cosine_sim(vec_a, vec_b):
    na, nb = np.linalg.norm(vec_a), np.linalg.norm(vec_b)
    if na == 0 or nb == 0:
        return np.nan
    return float(np.dot(vec_a, vec_b) / (na * nb))


def collect_out_binem_records(datasets, analysis_dirs, methods,
                                        group_a=None, group_b=None):
    """Mean cosine similarity between same-named states' binarized emission
    vectors, per method and dataset pair; returns method, ds_a, ds_b, mean_sim.

    States are matched by name on the comb-matched labels — no Hungarian
    rematch. group_a / group_b, when both given, keep only pairs with one
    dataset from each group (ChIP↔Mint-ChIP cross-assay filtering).
    """
    emissions = {}
    all_marks = set()

    for ds, adir in zip(datasets, analysis_dirs):
        for method in methods:
            base = _analysis_base(adir, method)
            path = os.path.join(base, EMISSION_SUBDIRS["bin"], "state_emissions.tsv")
            res = _load_emissions_tsv(path)

            if res is None and method == "chromhmm_default":
                res = _fallback_chromhmm_default_emissions(ds, adir)

            if res is not None:
                states, mat, marks = res
                state_ems = {}
                for i, s in enumerate(states):
                    state_ems[s] = {m: mat[i, j] for j, m in enumerate(marks)}
                emissions[(ds, method)] = state_ems
                all_marks.update(marks)

    records = []
    n = len(datasets)
    for i in range(n):
        for j in range(i + 1, n):
            ds_a, ds_b = datasets[i], datasets[j]
            if group_a is not None and group_b is not None:
                if not ((ds_a in group_a and ds_b in group_b) or
                        (ds_a in group_b and ds_b in group_a)):
                    continue
            for method in methods:
                em_a = emissions.get((ds_a, method))
                em_b = emissions.get((ds_b, method))
                if em_a is None or em_b is None:
                    continue
                common_states = set(em_a) & set(em_b)
                if not common_states:
                    continue

                # Restrict to shared marks, else the cosine comes out NaN.
                marks_a = set(next(iter(em_a.values())).keys())
                marks_b = set(next(iter(em_b.values())).keys())
                common_marks = sorted(list(marks_a & marks_b))
                if not common_marks:
                    continue

                sims = []
                for s in common_states:
                    vec_a = np.array([em_a[s][m] for m in common_marks])
                    vec_b = np.array([em_b[s][m] for m in common_marks])
                    sim = _cosine_sim(vec_a, vec_b)
                    if not np.isnan(sim):
                        sims.append(sim)
                
                if sims:
                    records.append({
                        "method":   method,
                        "ds_a":     ds_a,
                        "ds_b":     ds_b,
                        "mean_sim": float(np.mean(sims)),
                    })
    return pd.DataFrame(records)


def _fallback_chromhmm_default_emissions(ds, adir):
    """Reconstruct matched chromhmm_default emissions from the original result,
    for datasets where the analysis step was skipped.
    """
    # ds/analysis/comb -> ds/chromhmm_default_result
    res_dir = os.path.join(os.path.dirname(os.path.dirname(adir)), "chromhmm_default_result")
    if not os.path.isdir(res_dir):
        # adir may already be ds/analysis.
        res_dir = os.path.join(os.path.dirname(adir), "chromhmm_default_result")
        if not os.path.isdir(res_dir):
            return None

    cell = None
    try:
        for f in os.listdir(res_dir):
            if f.endswith("_emissions.txt"):
                cell = f.split("_15_emissions.txt")[0]
                break
    except OSError:
        return None
    if not cell:
        return None

    orig_bed = os.path.join(res_dir, f"{cell}_15_dense.bed")
    matched_bed = os.path.join(res_dir, f"{cell}_15_dense_matched.bed")
    emissions_txt = os.path.join(res_dir, f"{cell}_15_emissions.txt")

    if not (os.path.exists(orig_bed) and os.path.exists(matched_bed) and os.path.exists(emissions_txt)):
        return None

    # Infer the state mapping from the first segments of both BEDs.
    mapping = {}
    try:
        with open(orig_bed) as f1, open(matched_bed) as f2:
            l1 = f1.readline()
            while l1 and l1.startswith("track"): l1 = f1.readline()
            l2 = f2.readline()
            while l2 and l2.startswith("track"): l2 = f2.readline()
            for _ in range(1000):
                if not l1 or not l2: break
                s1, s2 = l1.split(), l2.split()
                if len(s1) > 3 and len(s2) > 3 and s1[0] == s2[0] and s1[1] == s2[1]:
                    mapping[s1[3]] = s2[3]
                l1, l2 = f1.readline(), f2.readline()
    except Exception:
        return None

    if not mapping:
        return None

    try:
        df = pd.read_csv(emissions_txt, sep="\t")
        df.set_index(df.columns[0], inplace=True)
        marks = list(df.columns)
        
        all_matched_states = sorted(set(mapping.values()))
        matched_states = []
        matched_mat = []
        for mstate in all_matched_states:
            orig_states = [int(ostate) for ostate, ms in mapping.items() if ms == mstate]
            if not orig_states: continue
            avg_em = df.loc[orig_states].mean()
            matched_states.append(mstate)
            matched_mat.append(avg_em.values)
        
        if not matched_mat:
            return None
        return matched_states, np.array(matched_mat), marks
    except Exception:
        return None


def plot_out_binem(df, methods, outfile, cross_assay=False):
    """Bar plot: per-method inter-dataset binarized emission cosine similarity."""
    if df.empty:
        print(f"  skipping {outfile}: no data", file=sys.stderr)
        return

    plot_df = df.copy()
    plot_df["Method"] = plot_df["method"].map(lambda m: DISPLAY_NAMES.get(m, m))
    method_labels = [DISPLAY_NAMES.get(m, m) for m in methods
                     if DISPLAY_NAMES.get(m, m) in plot_df["Method"].values]

    n_methods = len(method_labels)
    n_pairs = int(plot_df.groupby("method").size().max()) if not plot_df.empty else 0

    fig, ax = plt.subplots(figsize=(fig_width(max(4, n_methods * 0.7 + 1)), 2.8))
    sns.barplot(
        data=plot_df, x="Method", y="mean_sim",
        order=method_labels,
        color="#5B8DB8",
        estimator="mean", ax=ax, **{**BAR_STYLE, "errorbar": "sd"},
    )
    strip_points(ax, data=plot_df, x="Method", y="mean_sim",
                 order=method_labels, dodge=False, size=STRIP_SIZE)
    ax.set_xlabel("")
    ax.set_ylabel("Mean cosine similarity\n(matched states)", fontsize=AXIS_FONTSIZE)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3, linewidth=0.5)
    pair_note = " — ChIP↔Mint-ChIP pairs" if cross_assay else ""
    ax.set_title(
        f"Inter-dataset binarized emission similarity{pair_note}\n"
        f"({n_methods} methods, {n_pairs} dataset pairs per method)",
        **TITLE_STYLE
    )
    # 45 degrees, anchored at the bar: at 30 the long method names overlap
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
             rotation_mode="anchor", fontsize=TICK_FONTSIZE)
    ax.tick_params(axis="y", labelsize=TICK_FONTSIZE)
    save_fig(fig, outfile)


def run_emission_similarity(datasets, analysis_dirs, outdir, methods=None,
                            out_binem_outfile=None,
                            cross_assay_binem_outfile=None,
                            group_a=None, group_b=None):
    """State emission discriminability: cosine similarity and Gini index plots."""
    args = SimpleNamespace(
        datasets=datasets, analysis_dirs=analysis_dirs, outdir=outdir,
        methods=methods,
        out_binem_outfile=out_binem_outfile,
        cross_assay_binem_outfile=cross_assay_binem_outfile,
        group_a=group_a, group_b=group_b)

    if len(args.datasets) != len(args.analysis_dirs):
        raise ValueError("datasets and analysis_dirs must have equal lengths")

    methods = args.methods or [m for m in METHODS_POOLED if m != "ref"]
    os.makedirs(args.outdir, exist_ok=True)

    print("Collecting emission data ...")
    df = collect_records(args.datasets, args.analysis_dirs, methods)
    if df.empty:
        print("WARNING: no emission TSV files found.", file=sys.stderr)
        return

    for ds in args.datasets:
        df_ds = df[df["dataset"] == ds]
        plot_gini_per_dataset(df_ds, ds,
            os.path.join(args.outdir, f"emission_gini_{ds}.pdf"))

    plot_gini_summary(df, args.datasets,
        os.path.join(args.outdir, "emission_gini_summary.pdf"))

    if args.out_binem_outfile or args.cross_assay_binem_outfile:
        print("Collecting inter-dataset binarized emission data ...")
        df_inter = collect_out_binem_records(
            args.datasets, args.analysis_dirs, methods)
        if args.out_binem_outfile:
            plot_out_binem(df_inter, methods,
                                     args.out_binem_outfile,
                                     cross_assay=False)
        if args.cross_assay_binem_outfile:
            df_cross = collect_out_binem_records(
                args.datasets, args.analysis_dirs, methods,
                group_a=args.group_a, group_b=args.group_b)
            plot_out_binem(df_cross, methods,
                                     args.cross_assay_binem_outfile,
                                     cross_assay=True)
