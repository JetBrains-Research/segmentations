#!/usr/bin/env python3
"""Cross-dataset summary bar plots with mean ± std error bars and individual points.

Reads the per-dataset comparison_table.tsv and per-method jaccard.tsv files and
produces one grouped bar chart per metric across all datasets.

Drive it from analysis.ipynb via run_summary_plots(); each *_outfile / *_outdir
argument that is set selects one plot group.
"""

import glob
import os
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import seaborn as sns

import matplotlib.lines as mlines

sys.path.insert(0, os.path.dirname(__file__))
from utils import (METHOD_ORDER, DISPLAY_NAMES, BIN_COLORS, METHOD_INFO,
                   strip_points, method_color, method_linestyle, save_fig, widen_bars,
                   group_methods, group_xticks,
                   is_joint, is_replicate, JOINT_HATCH,
                   CHROMHMM_DISPLAY, HOMER_DISPLAY, MACS2_DISPLAY, OMNI_DISPLAY,
                   CHROMHMM_DEFAULT, CHROMHMM_HOMER, CHROMHMM_MACS2, CHROMHMM_OMNI,
                   KMEANS_HOMER, KMEANS_MACS2, KMEANS_OMNI,
                   JOINT_CHROMHMM, JOINT_KMEANS_HOMER, JOINT_KMEANS_MACS2, JOINT_KMEANS_OMNI,
                   display_name,
                   COMPOSITION, JACCARD, KAPPA,
                   AMI_DISPLAY, COMPOSITION_DISPLAY, JACCARD_DISPLAY, KAPPA_DISPLAY,
                   COSINE_DISPLAY,
                   BAR_STYLE, TITLE_STYLE, AXIS_FONTSIZE, TICK_FONTSIZE, LEGEND_FONTSIZE,
                   LEGEND_TITLE_FONTSIZE, LABEL_FONTSIZE, ANNOTATION_FONTSIZE,
                   FULL_WIDTH, HALF_WIDTH, fig_width,
                   STATE_FAMILY_ORDER,
                   set_style)

set_style()

from analyze import load_bed_df

# The three similarity series every distribution plot shows, in bar order, as
# (metric, legend label, bar color). The metric is the comparison_table column
# prefix and matrix file stem; the label is what the "Metric" column holds.
SIMILARITY_METRICS = [(COMPOSITION, COMPOSITION_DISPLAY, "#E8833A"),
                      (KAPPA, KAPPA_DISPLAY, "#4878CF"),
                      (JACCARD, JACCARD_DISPLAY, "#2CA02C")]
SIMILARITY_ORDER = [label for _, label, _ in SIMILARITY_METRICS]
SIMILARITY_COLORS = {label: color for _, label, color in SIMILARITY_METRICS}

# The agreement plots of the notebooks draw the AMI after the three: it is the
# one of them the state matching does not enter. The pipeline writes no AMI matrix, so the distribution plots below keep
# SIMILARITY_ORDER.
AGREEMENT_ORDER = SIMILARITY_ORDER + [AMI_DISPLAY]
AGREEMENT_COLORS = {AMI_DISPLAY: "#8E6BBF", **SIMILARITY_COLORS}


def agreement_rows(df, id_vars):
    """The agreement columns of *df* in long form, a Metric and a Value per
    row. "Composition" is the cosine of the state-composition vectors, the
    Cosine column under compare.py's spelling. Rows with no value are
    dropped."""
    df = df.rename(columns={COSINE_DISPLAY: COMPOSITION_DISPLAY})
    return (df.melt(id_vars=id_vars,
                    value_vars=[m for m in AGREEMENT_ORDER if m in df.columns],
                    var_name="Metric", value_name="Value")
            .dropna(subset=["Value"]))


def agreement_order(rows):
    """AGREEMENT_ORDER over the metrics *rows* holds."""
    return [m for m in AGREEMENT_ORDER if (rows["Metric"] == m).any()]

# Grouped by caller, so every plot that orders its methods by this list lays
# its x axis out as ChromHMM, HOMER, MACS2, OmniPeak, each caller's models
# together under one group label (utils.group_methods()).
METHODS_POOLED = group_methods([m for m in METHOD_ORDER
                                if not m.endswith("_rep1")
                                and not m.endswith("_rep2")])


# Canonical ENCODE 15-state order.
STATE_ORDER = [
    "TssA", "Tss", "TssAFlnk", "TssFlnk", "TssFlnkU", "TssFlnkD", "TxFlnk",
    "Tx", "TxWk",
    "EnhG", "EnhG1", "EnhG2",
    "Enh", "Enh1", "Enh2", "EnhLo",
    "ZNF/Rpts", "Het",
    "TssBiv", "BivFlnk", "EnhBiv", "Biv",
    "ReprPC", "ReprPCWk",
    "Quies",
    "Unknown",
]
STATE_IDX = {s: i for i, s in enumerate(STATE_ORDER)}

# Canonical state colors, from BED column 9 of the ENCODE references.
_RGB = lambda r, g, b: (r / 255, g / 255, b / 255)
STATE_COLORS = {
    "TssA":     _RGB(255,   0,   0),
    "Tss":      _RGB(255,   0,   0),
    "TssAFlnk": _RGB(255,  69,   0),
    "TssFlnk":  _RGB(255,  69,   0),
    "TssFlnkU": _RGB(255,  69,   0),
    "TssFlnkD": _RGB(255,  69,   0),
    "TxFlnk":   _RGB( 50, 205,  50),
    "Tx":       _RGB(  0, 128,   0),
    "TxWk":     _RGB( 63, 154,  80),
    "EnhG":     _RGB(170, 223,   7),
    "EnhG1":    _RGB(170, 223,   7),
    "EnhG2":    _RGB(170, 223,   7),
    "Enh":      _RGB(255, 223,   0),
    "Enh1":     _RGB(255, 223,   0),
    "Enh2":     _RGB(255, 223,   0),
    "EnhLo":    _RGB(255, 223,   0),
    "ZNF/Rpts": _RGB(104, 205, 170),
    "Het":      _RGB( 75,   0, 130),
    "TssBiv":   _RGB(205,  92,  92),
    "BivFlnk":  _RGB(233, 150, 122),
    "EnhBiv":   _RGB(189, 183, 107),
    "Biv":      _RGB(205,  92,  92),
    "ReprPC":   _RGB(137,  55, 223),
    "ReprPCWk": _RGB(137,  55, 223),
    "Quies":    _RGB(220, 220, 220),
    "Unknown":  _RGB(  0,   0,   0),
}

# Numbered unannotated states (E1..E20 / 1..20), consistent with peaks_segmentation.py
_tab20_cmap = plt.get_cmap("tab20")
for _i in range(1, 21):
    _rgb_tab20 = _tab20_cmap((_i - 1) % 20)[:3]
    STATE_COLORS[f"E{_i}"] = _rgb_tab20
    STATE_COLORS[f"{_i}"] = _rgb_tab20

# (METHOD_ORDER key, display label, hex color), grouped by caller like
# METHODS_POOLED above.
INTER_DS_METHODS = group_methods([
    ("ref",              DISPLAY_NAMES["ref"],      method_color("ref")),
    (CHROMHMM_DEFAULT, DISPLAY_NAMES[CHROMHMM_DEFAULT], method_color(CHROMHMM_DEFAULT)),
    (CHROMHMM_HOMER,   DISPLAY_NAMES[CHROMHMM_HOMER],     method_color(CHROMHMM_HOMER)),
    (KMEANS_HOMER,     DISPLAY_NAMES[KMEANS_HOMER],       method_color(KMEANS_HOMER)),
    (CHROMHMM_MACS2,   DISPLAY_NAMES[CHROMHMM_MACS2],     method_color(CHROMHMM_MACS2)),
    (KMEANS_MACS2,     DISPLAY_NAMES[KMEANS_MACS2],       method_color(KMEANS_MACS2)),
    (CHROMHMM_OMNI,    DISPLAY_NAMES[CHROMHMM_OMNI],    method_color(CHROMHMM_OMNI)),
    (KMEANS_OMNI,      DISPLAY_NAMES[KMEANS_OMNI],      method_color(KMEANS_OMNI)),
    (JOINT_CHROMHMM,   DISPLAY_NAMES[JOINT_CHROMHMM],   method_color(JOINT_CHROMHMM)),
    (JOINT_KMEANS_HOMER, DISPLAY_NAMES[JOINT_KMEANS_HOMER], method_color(JOINT_KMEANS_HOMER)),
    (JOINT_KMEANS_MACS2, DISPLAY_NAMES[JOINT_KMEANS_MACS2], method_color(JOINT_KMEANS_MACS2)),
    (JOINT_KMEANS_OMNI,  DISPLAY_NAMES[JOINT_KMEANS_OMNI],  method_color(JOINT_KMEANS_OMNI)),
], key=lambda item: item[0])
METHOD_PALETTE = {label: color for _, label, color in INTER_DS_METHODS}


def sort_states(states):
    """Sort chromatin state names in canonical ENCODE order.

    Numbered names ("1_TssA", "10_TssBiv", "E1", "E15") are not in STATE_IDX and fall to the
    end, ordered by state number rather than alphabetically.
    """
    def key(s):
        prefix = s.split("_")[0]
        if prefix.isdigit():
            num = int(prefix)
        elif prefix.startswith("E") and prefix[1:].isdigit():
            num = int(prefix[1:])
        else:
            num = 999
        return (STATE_IDX.get(s, 999), num, s)
    return sorted(states, key=key)


def _hex_color(color):
    """A hex string or a BED itemRgb triple as "#RRGGBB"; None when unset.

    Black is read as unset: it is what a state carries in a segmentation whose
    caller wrote no colour for it.
    """
    if not color:
        return None
    text = str(color).strip()
    if "," in text:
        try:
            r, g, b = (int(v) for v in text.split(","))
        except ValueError:
            return None
        text = f"#{r:02X}{g:02X}{b:02X}"
    return None if text.upper() == "#000000" else text


def _canonical_color(state):
    """STATE_COLORS entry for a state name, matched without its number."""
    name = state.split("_", 1)[1] if "_" in state else state
    if name in STATE_COLORS:
        matched = name
    else:
        # Longest prefix, so "TssAFlnk" keeps its own colour rather than
        # borrowing the one of "TssA", which is also a prefix of it.
        prefixes = [key for key in STATE_COLORS if name.startswith(key)]
        if not prefixes:
            if name.startswith("E") and name[1:].isdigit():
                num = int(name[1:])
                r, g, b = plt.get_cmap("tab20")((num - 1) % 20)[:3]
                return "#{:02x}{:02x}{:02x}".format(int(r * 255), int(g * 255), int(b * 255))
            if name.isdigit():
                num = int(name)
                r, g, b = plt.get_cmap("tab20")((num - 1) % 20)[:3]
                return "#{:02x}{:02x}{:02x}".format(int(r * 255), int(g * 255), int(b * 255))
            return None
        matched = max(prefixes, key=len)
    r, g, b = STATE_COLORS[matched]
    return "#{:02x}{:02x}{:02x}".format(int(r * 255), int(g * 255), int(b * 255))


def state_palette(states, *sources, default="#888888"):
    """{state: "#RRGGBB"} for *states*, from *sources* then the canonical colors.

    A source maps a state name to a hex colour or to a BED itemRgb triple, the
    way analyze.segmentation_stats() and match.state_colors() return them; the
    first source naming a state wins. What none of them names falls back to
    STATE_COLORS by state name, and to *default* when that misses too.
    """
    palette = {}
    for state in states:
        color = next((c for c in (_hex_color(src.get(state))
                                  for src in sources if src) if c), None)
        palette[state] = color or _canonical_color(state) or default
    return palette


def ds_method_bed(workdir, ds, cell, nstates, method_key, match_method):
    """Return Path for a single (dataset, method) {match_method}_matched BED."""
    root = Path(workdir) / ds
    sfx = match_method if match_method.endswith("matched") else f"{match_method}_matched"
    mapping = {
        CHROMHMM_DEFAULT: root / f"{CHROMHMM_DEFAULT}_result" / f"{cell}_{nstates}_dense_{sfx}.bed",
        KMEANS_OMNI:      root / "omni"  / f"omni_kmeans_states_{sfx}.bed",
        KMEANS_HOMER:     root / "homer" / f"homer_kmeans_states_{sfx}.bed",
        KMEANS_MACS2:     root / "macs2" / f"macs2_kmeans_states_{sfx}.bed",
        CHROMHMM_OMNI:    root / "omni"  / f"omni_chromhmm_states_{sfx}.bed",
        CHROMHMM_HOMER:   root / "homer" / f"homer_chromhmm_states_{sfx}.bed",
        CHROMHMM_MACS2:   root / "macs2" / f"macs2_chromhmm_states_{sfx}.bed",
        JOINT_CHROMHMM:   root / JOINT_CHROMHMM / f"rep1_{nstates}_dense_{sfx}.bed",
        JOINT_KMEANS_OMNI:  root / "joint_kmeans" / "omni"  / f"rep1_kmeans_joint_states_{sfx}.bed",
        JOINT_KMEANS_HOMER: root / "joint_kmeans" / "homer" / f"rep1_kmeans_joint_states_{sfx}.bed",
        JOINT_KMEANS_MACS2: root / "joint_kmeans" / "macs2" / f"rep1_kmeans_joint_states_{sfx}.bed",
    }
    path = mapping[method_key]
    if not path.exists():
        sweep_fallback = {
            CHROMHMM_DEFAULT: [
                root / "functional_chr1_sweep" / "chromhmm_default" / "0.0001" / "model" / f"{cell}_{nstates}_dense_{sfx}.bed",
                root / "functional_chr1_sweep" / "chromhmm_default" / "0.0001" / "model" / f"{cell}_{nstates}_dense_matched.bed",
            ],
            KMEANS_OMNI: [
                root / "functional_chr1_sweep" / "omni" / "0.05" / f"omni_kmeans_states_{sfx}.bed",
                root / "functional_chr1_sweep" / "omni" / "0.05" / "omni_kmeans_states_matched.bed",
            ],
            KMEANS_HOMER: [
                root / "functional_chr1_sweep" / "homer" / "0.001" / f"homer_kmeans_states_{sfx}.bed",
                root / "functional_chr1_sweep" / "homer" / "0.001" / "homer_kmeans_states_matched.bed",
            ],
            KMEANS_MACS2: [
                root / "functional_chr1_sweep" / "macs2" / "0.05" / f"macs2_kmeans_states_{sfx}.bed",
                root / "functional_chr1_sweep" / "macs2" / "0.05" / "macs2_kmeans_states_matched.bed",
            ],
        }
        for cand in sweep_fallback.get(method_key, []):
            if cand.exists():
                return cand
    return path


def ref_beds(markups_dir=None, ref_paths=None):
    """Sorted ENCODE reference BED paths."""
    if ref_paths:
        return sorted(ref_paths, key=lambda p: Path(p).name)
    if not markups_dir:
        return []
    markups_path = Path(markups_dir) / "15state"
    files = sorted(markups_path.glob("*.bed.gz")) + sorted(markups_path.glob("*.bed"))
    if not files:
        print(f"  WARNING: no reference BED files in {markups_path}", file=sys.stderr)
    return [str(f) for f in files]


def _load_comparison_table(methods_dir):
    """Pooled-only rows from {methods_dir}/comparison_table.tsv, or None."""
    path = os.path.join(methods_dir, "comparison_table.tsv")
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path, sep="\t")
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError) as e:
        print(f"  WARNING: could not load {path}: {e}", file=sys.stderr)
        return None
    if df.empty or "method" not in df.columns:
        return None
    # Old tables have no replicate column, backfill it as compare_methods does.
    if "replicate" not in df.columns:
        df["replicate"] = df["method"].map(
            lambda m: METHOD_INFO.get(m, (None, None, None))[2] or "")
    return df[df["replicate"].fillna("") == ""].copy()


def _collect_table_col(datasets, methods_dirs, col, include_ref=False):
    """One comparison_table column across datasets, as index=method,
    columns=dataset.

    include_ref keeps the ENCODE reference row, which is otherwise excluded
    because "ref" is not among the de-novo METHODS_POOLED.
    """
    allowed = set(METHODS_POOLED) | ({"ref"} if include_ref else set())
    records = {}
    for ds, mdir in zip(datasets, methods_dirs):
        table = _load_comparison_table(mdir)
        if table is None:
            continue
        for _, row in table.iterrows():
            method = row["method"]
            if method not in allowed:
                continue
            val = row.get(col, np.nan)
            try:
                val = float(val)
            except (TypeError, ValueError):
                val = np.nan
            records.setdefault(method, {})[ds] = val
    return pd.DataFrame(records).T


def _plot_summary(data, title, ylabel, outpath, partial_note=False, order=None):
    """Grouped bar chart: mean ± std across datasets.

    order: explicit method-key order, defaults to METHODS_POOLED.
    """
    method_order = order if order is not None else METHODS_POOLED
    methods = [m for m in method_order if m in data.index]
    if not methods:
        print(f"  skipping {outpath}: no data")
        return

    methods = [m for m in methods
               if not data.loc[m].isna().all()]
    # Grouped by caller, whatever order the caller asked for: one group of bars
    # per caller, its name written under the group by group_xticks() below.
    methods = group_methods(methods)

    display   = [DISPLAY_NAMES.get(m, m) for m in methods]
    means     = data.loc[methods].mean(axis=1, skipna=True).values
    stds      = data.loc[methods].std(axis=1, skipna=True).values
    counts    = data.loc[methods].count(axis=1).values
    ses       = stds / np.sqrt(counts)

    # A placeholder rather than a skip, so the output file always exists.
    if np.all(np.isnan(means)):
        fig, ax = plt.subplots(figsize=(2.5, 2))
        ax.text(0.5, 0.5, "No data available", ha="center", va="center",
                transform=ax.transAxes, fontsize=AXIS_FONTSIZE, color="grey")
        ax.set_axis_off()
        ax.set_title(title, **TITLE_STYLE)
        save_fig(fig, outpath, tight=False, note="(no data)")
        return

    x = np.arange(len(methods))
    fig, ax = plt.subplots(figsize=(fig_width(max(2.5, len(methods) * 0.4)), 2.1))

    df_melted = data.loc[methods].reset_index().melt(id_vars='index', var_name='dataset', value_name='value')
    df_melted = df_melted.rename(columns={'index': 'method'})
    df_melted['display_name'] = df_melted['method'].map(lambda m: DISPLAY_NAMES.get(m, m))
    palette = {DISPLAY_NAMES.get(m, m): method_color(m) for m in methods}
    display_order = [DISPLAY_NAMES.get(m, m) for m in methods]

    sns.barplot(data=df_melted, x="display_name", y="value", order=display_order,
                palette=palette, hue="display_name", dodge=False,
                ax=ax, legend=False, **BAR_STYLE)

    strip_points(ax, data=df_melted, x="display_name", y="value",
                 order=display_order, dodge=False)

    group_xticks(ax, display, fontsize=TICK_FONTSIZE)
    ax.tick_params(axis="y", labelsize=TICK_FONTSIZE)
    ax.set_title(title, **TITLE_STYLE)
    ax.set_ylabel(ylabel, fontsize=AXIS_FONTSIZE)
    ax.grid(axis="y", alpha=0.3)

    yrange = ax.get_ylim()[1] - ax.get_ylim()[0]
    # Only datasets with data for the plotted methods count, so RNA-seq/ATAC-seq
    # plots report the datasets where that information was available.
    n_ds = data.loc[methods].notna().any(axis=0).sum()
    label_top, label_lines = ax.get_ylim()[0], 1
    for i, (m, se, c) in enumerate(zip(means, ses, counts)):
        if np.isnan(m) or c == 0:
            continue
        top = m + (se if not np.isnan(se) and c > 1 else 0)
        # Keep the label clear of the individual points as well.
        vmax = data.loc[methods[i]].max(skipna=True)
        if not pd.isna(vmax):
            top = max(top, float(vmax))
        lbl = f"{m:.2f}"
        if partial_note and c < n_ds:
            # No parentheses: at print size a bar is barely wider than "0.00"
            lbl += f"\nn={c}"
            label_lines = 2
        ax.text(x[i], top + yrange * 0.01, lbl,
                ha="center", va="bottom", fontsize=LABEL_FONTSIZE)
        label_top = max(label_top, top + yrange * 0.01)
    # Room for the labels inside the axes, clear of the title: on a chart
    # about an inch tall a line of label text is ~10% of the range.
    ax.set_ylim(top=max(ax.get_ylim()[1], label_top + yrange * 0.12 * label_lines))

    ax.set_xlabel("", fontsize=AXIS_FONTSIZE, color="grey")

    save_fig(fig, outpath)




def _plot_2way_scatter(x_data, y_data, title, xlabel, ylabel, outpath, order=None):
    """Scatter plot: X vs Y (mean ± SE) across datasets, from DataFrames with
    index=method, columns=dataset.
    """
    method_order = order if order is not None else METHODS_POOLED
    methods = [m for m in method_order if m in x_data.index and m in y_data.index]
    if not methods:
        print(f"  skipping {outpath}: no data")
        return

    methods = [m for m in methods
               if not x_data.loc[m].isna().all() and not y_data.loc[m].isna().all()]

    if not methods:
        print(f"  skipping {outpath}: no data")
        return

    fig, ax = plt.subplots(figsize=(3.2, 2.5))

    for m in methods:
        color = method_color(m)
        marker = "o"
        label = DISPLAY_NAMES.get(m, m)
        msize = 4

        ds_common = x_data.columns.intersection(y_data.columns)
        x_vals = x_data.loc[m, ds_common].astype(float)
        y_vals = y_data.loc[m, ds_common].astype(float)

        mask = x_vals.notna() & y_vals.notna()
        x_vals = x_vals[mask]
        y_vals = y_vals[mask]

        if len(x_vals) == 0:
            continue

        x_mean = x_vals.mean()
        y_mean = y_vals.mean()
        count = len(x_vals)
        x_se = x_vals.std() / np.sqrt(count) if count > 1 else 0
        y_se = y_vals.std() / np.sqrt(count) if count > 1 else 0

        # Individual dataset points, drawn where they fall: both axes are
        # continuous percentages, so there is nothing to jitter apart.
        ax.scatter(x_vals, y_vals, color=color, alpha=0.15, s=5,
                   marker=marker, edgecolors='none')

        ax.errorbar(x_mean, y_mean, xerr=x_se, yerr=y_se, fmt=marker,
                    color=color, label=label, markersize=msize,
                    markeredgecolor='white', markeredgewidth=0.5,
                    elinewidth=0.8)

    ax.set_title(title, **TITLE_STYLE)
    ax.set_xlabel(xlabel, fontsize=AXIS_FONTSIZE)
    ax.set_ylabel(ylabel, fontsize=AXIS_FONTSIZE)
    ax.tick_params(labelsize=TICK_FONTSIZE)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=LEGEND_FONTSIZE, title_fontsize=LEGEND_TITLE_FONTSIZE,
              bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)

    save_fig(fig, outpath, tight=False)


def _collect_per_state_metrics(datasets, analysis_dirs, match_method):
    """Collect per-state kappa and jaccard vs reference for all datasets."""
    all_stacked = []
    for ds, adir in zip(datasets, analysis_dirs):
        comp_dirs = [
            os.path.join(ds, "comparison", match_method),
            os.path.join(adir, "comparison", match_method),
            os.path.join(adir, "comparison"),
            adir
        ]
        
        comp_dir = None
        for d in comp_dirs:
            if os.path.isdir(d):
                comp_dir = d
                break
        
        if not comp_dir:
            continue

        metrics_path = os.path.join(comp_dir, "per_state_metrics.tsv")
        if os.path.exists(metrics_path):
            try:
                df = pd.read_csv(metrics_path, sep="\t")
                if not df.empty:
                    if "method" in df.columns:
                        df["dataset"] = ds
                        all_stacked.append(df)
                        continue
                    elif "seg1" in df.columns and "seg2" in df.columns:
                        # The pairs against the reference, keyed by the other side.
                        s1, s2 = df["seg1"].astype(str), df["seg2"].astype(str)
                        ref1 = s1.str.startswith("ENCFF") | (s1 == "ref")
                        ref2 = s2.str.startswith("ENCFF") | (s2 == "ref")
                        vs_ref = df[ref1 ^ ref2].copy()
                        vs_ref["method"] = s2.where(ref1, s1)[ref1 ^ ref2]
                        vs_ref["dataset"] = ds
                        if not vs_ref.empty:
                            all_stacked.append(vs_ref.drop(columns=["seg1", "seg2"]))
                            continue
            except Exception as e:
                print(f"  WARNING: could not load {metrics_path}: {e}", file=sys.stderr)

        # Fall back to the per-state kappa/jaccard TSVs.
        for metric in [KAPPA, JACCARD]:
            try:
                tsv_files = [f for f in os.listdir(comp_dir)
                             if f.startswith(f"per_state_{metric}_vs_") and f.endswith(".tsv")]
                if tsv_files:
                    tsv_path = os.path.join(comp_dir, tsv_files[0])
                    df = pd.read_csv(tsv_path, sep="\t", index_col=0)
                    if not df.empty:
                        stacked = df.stack().reset_index()
                        stacked.columns = ["state", "method", metric]
                        stacked = stacked.dropna(subset=[metric])
                        stacked["dataset"] = ds
                        all_stacked.append(stacked)
            except Exception as e:
                print(f"  WARNING: could not load legacy {metric} TSV in {comp_dir}: {e}", file=sys.stderr)

    if not all_stacked:
        return pd.DataFrame()

    # Keep the pooled models only, should a replicate segmentation be compared
    # to the reference, so each method counts once per dataset.
    df = pd.concat(all_stacked, ignore_index=True)
    return df[~df["method"].astype(str).map(is_replicate)].reset_index(drop=True)


def _save_metric_heatmap(df, title, outfile, metric_label):
    if df.empty:
        return
    df = df.dropna(how='all', axis=0).dropna(how='all', axis=1)
    if df.empty:
        return

    is_kappa = KAPPA in metric_label.lower()
    vmax = max(float(np.nanmax(np.abs(df.values))), 0.1) if not df.isna().all().all() else 0.1
    fig, ax = plt.subplots(figsize=(fig_width(max(3, df.shape[1] * 0.4)),
                                    max(2, df.shape[0] * 0.18)))
    sns.heatmap(df, cmap="RdYlGn" if is_kappa else "YlGnBu",
                vmin=-vmax if is_kappa else 0, vmax=vmax, center=0 if is_kappa else None,
                linewidths=0.5, annot=True, fmt=".2f",
                annot_kws={"fontsize": ANNOTATION_FONTSIZE},
                cbar_kws={"label": metric_label},
                ax=ax, mask=df.isna().values)
    ax.set_title(title, **TITLE_STYLE)
    ax.tick_params(axis="x", rotation=45, labelsize=TICK_FONTSIZE)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    ax.tick_params(axis="y", rotation=0, labelsize=TICK_FONTSIZE)
    save_fig(fig, outfile, bbox_inches=None)


def _plot_per_state_metrics(datasets, analysis_dirs, outdir, match_method):
    """Per-dataset and summary per-state metrics plots."""
    df = _collect_per_state_metrics(datasets, analysis_dirs, match_method)
    if df.empty:
        return

    df["Method"] = df["method"].apply(lambda m: DISPLAY_NAMES.get(m, m))

    for metric, label in [(KAPPA, f"Cohen's {KAPPA_DISPLAY}"),
                          (JACCARD, JACCARD_DISPLAY)]:
        if metric not in df.columns or df[metric].dropna().empty:
            continue

        summary_df = df.groupby(["state", "Method"])[metric].mean().unstack()
        summary_df = summary_df.reindex(sort_states(summary_df.index))

        pooled_labels = [DISPLAY_NAMES.get(m, m) for m in METHODS_POOLED if m != "ref"]
        methods_in_plot = [m for m in pooled_labels if m in summary_df.columns]
        other_methods = [m for m in summary_df.columns if m not in pooled_labels and m != DISPLAY_NAMES.get("ref", "ref")]
        summary_df = summary_df[methods_in_plot + other_methods]

        out_path = os.path.join(outdir, f"per_state_{metric}_summary.pdf")
        _save_metric_heatmap(summary_df, f"Mean Per-state {label} vs Reference (Summary)", out_path, f"Per-state {label}")

        # Average metric per state, combined across methods.
        plot_df = df.dropna(subset=[metric])
        
        states_order = sort_states(plot_df["state"].unique())
        fig, ax = plt.subplots(figsize=(fig_width(max(4, len(states_order) * 0.4)), 2.5))
        
        sns.barplot(data=plot_df, x="state", y=metric, 
                    order=states_order, color="#4878CF",
                    ax=ax, **BAR_STYLE)
        
        strip_points(ax, data=plot_df, x="state", y=metric,
                     order=states_order,
                     size=1, alpha=0.4, jitter=0.2)
        
        ax.set_title(f"Average Per-state {label} vs Reference", **TITLE_STYLE)
        ax.set_ylabel(label, fontsize=AXIS_FONTSIZE)
        ax.set_xlabel("State", fontsize=AXIS_FONTSIZE)
        ax.set_ylim(0 if metric == JACCARD else None, 1.05)
        ax.grid(axis='y', alpha=0.3)
        ax.tick_params(axis='x', rotation=45, labelsize=TICK_FONTSIZE)
        ax.tick_params(axis='y', labelsize=TICK_FONTSIZE)
        
        save_fig(fig, os.path.join(outdir, f"per_state_{metric}_bar.pdf"))


# (comparison_table column, title, ylabel, outfile stem), one row per metric.
_REP_CONSISTENCY_PLOTS = [
    (f"{metric}_rep1_vs_rep2",
     f"Rep. consistency: {label} (raw)", label,
     f"rep_consistency_{metric}_rep1_vs_rep2")
    for metric, label in ((KAPPA, KAPPA_DISPLAY), (JACCARD, JACCARD_DISPLAY))
]


def _plot_rep_consistency(datasets, methods_dirs, outdir):
    """Replicate consistency bar plots, mean ± std across datasets."""
    os.makedirs(outdir, exist_ok=True)
    for col, title, ylabel, stem in _REP_CONSISTENCY_PLOTS:
        outpath = os.path.join(outdir, f"{stem}.pdf")
        data = _collect_table_col(datasets, methods_dirs, col)
        _plot_summary(data, title, ylabel, outpath, partial_note=True)


def _plot_rep_similarity_distribution(datasets, methods_dirs, outfile):
    """Bar plot: replicate consistency distribution per de-novo method and metric."""
    metric_configs = [(label, f"{metric}_rep1_vs_rep2", color)
                      for metric, label, color in SIMILARITY_METRICS]

    rows = []
    for metric, col, _ in metric_configs:
        data = _collect_table_col(datasets, methods_dirs, col)
        for method in data.index:
            label = _SAMPLE_TO_INFO.get(method, (method,))[0]
            for ds_name, val in data.loc[method].dropna().items():
                rows.append({"Method": label, "Metric": metric, "value": float(val), "dataset": ds_name})

    if not rows:
        print(f"  skipping {outfile}: no data", file=sys.stderr)
        return

    plot_df = pd.DataFrame(rows)
    method_labels = [_SAMPLE_TO_INFO.get(m, (m,))[0] for m in METHODS_POOLED
                     if _SAMPLE_TO_INFO.get(m, (m,))[0] in plot_df["Method"].unique()]

    palette = {metric: color for metric, _, color in metric_configs}

    n_methods = len(method_labels)
    fig, ax = plt.subplots(figsize=(fig_width(max(4, n_methods * 0.6 + 1)), 2.5))
    sns.barplot(
        data=plot_df, x="Method", y="value", hue="Metric",
        order=method_labels,
        hue_order=[m[0] for m in metric_configs],
        palette=palette,
        estimator="mean", ax=ax, **BAR_STYLE,
    )
    strip_points(ax, data=plot_df, x="Method", y="value", hue="Metric",
                 order=method_labels, hue_order=[m[0] for m in metric_configs])
    ax.set_xlabel("")
    ax.set_ylabel("Replicate similarity", fontsize=AXIS_FONTSIZE)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3, linewidth=0.5)
    n_ds = plot_df["dataset"].nunique()
    ax.set_title(
        f"Replicate consistency by method\n"
        f"({n_methods} methods, {n_ds} datasets with replicates)",
        **TITLE_STYLE
    )
    group_xticks(ax, method_labels, rotation=45, fontsize=TICK_FONTSIZE)
    ax.tick_params(axis="y", labelsize=TICK_FONTSIZE)
    ax.legend(title="Metric", fontsize=LEGEND_FONTSIZE, title_fontsize=LEGEND_TITLE_FONTSIZE,
              bbox_to_anchor=(1.01, 1), loc="upper left", borderaxespad=0)
    save_fig(fig, outfile)


def _plot_rep_consistency_per_state(datasets, methods_dirs, outdir):
    """Bar plots of per-state replicate consistency (Jaccard and Kappa)."""
    df = _collect_rep_per_state_metrics(datasets, methods_dirs)
    if df.empty:
        print("  no per-state replicate consistency data found", file=sys.stderr)
        return

    df["Method"] = df["method"].apply(lambda m: _SAMPLE_TO_INFO.get(m, (m,))[0])
    states = sort_states(df["state"].unique())
    method_labels = [_SAMPLE_TO_INFO.get(m, (m,))[0] for m in METHODS_POOLED
                     if _SAMPLE_TO_INFO.get(m, (m,))[0] in df["Method"].unique()]

    for metric, title in [(JACCARD, JACCARD_DISPLAY),
                          (KAPPA, KAPPA_DISPLAY)]:
        outpath = os.path.join(outdir, f"rep_consistency_per_state_{metric}.pdf")

        fig, ax = plt.subplots(figsize=(fig_width(max(5, len(states) * 0.4)), 2.5))

        sns.barplot(
            data=df, x="state", y=metric, hue="Method",
            order=states, hue_order=method_labels,
            palette=METHOD_PALETTE,
            estimator="mean", ax=ax, **BAR_STYLE
        )

        strip_points(ax, data=df, x="state", y=metric, hue="Method",
                     order=states, hue_order=method_labels)

        ax.set_xlabel("Chromatin State", fontsize=AXIS_FONTSIZE)
        ax.set_ylabel(f"Replicate {title}", fontsize=AXIS_FONTSIZE)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3, linewidth=0.5)
        ax.set_title(f"Replicate consistency by state: {title}", **TITLE_STYLE)
        ax.tick_params(axis="x", rotation=45, labelsize=TICK_FONTSIZE)
        ax.tick_params(axis="y", labelsize=TICK_FONTSIZE)
        ax.legend(title="Method", fontsize=LEGEND_FONTSIZE, title_fontsize=LEGEND_TITLE_FONTSIZE,
                  bbox_to_anchor=(1.01, 1), loc="upper left", borderaxespad=0)

        save_fig(fig, outpath)


def _collect_rep_per_state_metrics(datasets, methods_dirs):
    """Collect per-state metrics from per_state_metrics.tsv across all datasets."""
    rows = []
    for ds, mdir in zip(datasets, methods_dirs):
        path = os.path.join(mdir, "per_state_metrics.tsv")
        if not os.path.exists(path):
            print(f"  WARNING: {path} not found. Re-run comparison to generate it.", file=sys.stderr)
            continue

        try:
            df = pd.read_csv(path, sep="\t")
        except Exception as e:
            print(f"  WARNING: could not read {path}: {e}", file=sys.stderr)
            continue

        def get_method(l):
            l = str(l).split(":")[-1]   # "ds:method_rep1" or "method_rep1"
            if l.endswith("_rep1"): return l[:-5]
            if l.endswith("_rep2"): return l[:-5]
            return None

        for _, row in df.iterrows():
            s1, s2 = row["seg1"], row["seg2"]
            m1 = get_method(s1)
            m2 = get_method(s2)

            if m1 and m1 == m2 and ((str(s1).endswith("_rep1") and str(s2).endswith("_rep2")) or
                                    (str(s1).endswith("_rep2") and str(s2).endswith("_rep1"))):
                rows.append({
                    "dataset": ds,
                    "method": m1,
                    "state": row["state"],
                    KAPPA: row[KAPPA],
                    JACCARD: row[JACCARD]
                })
    return pd.DataFrame(rows)


# sample key → (display label, binarization key)
_SAMPLE_TO_INFO = {
    CHROMHMM_DEFAULT: (DISPLAY_NAMES[CHROMHMM_DEFAULT],  "default"),
    CHROMHMM_OMNI:    (DISPLAY_NAMES[CHROMHMM_OMNI], "omnipeak"),
    KMEANS_OMNI:      (DISPLAY_NAMES[KMEANS_OMNI],   "omnipeak"),
    CHROMHMM_HOMER:   (DISPLAY_NAMES[CHROMHMM_HOMER],    "homer"),
    KMEANS_HOMER:     (DISPLAY_NAMES[KMEANS_HOMER],      "homer"),
    CHROMHMM_MACS2:   (DISPLAY_NAMES[CHROMHMM_MACS2],    "macs2"),
    KMEANS_MACS2:     (DISPLAY_NAMES[KMEANS_MACS2],      "macs2"),
}


# Peak statistics, from {ds}/peaks/peak_stats.tsv.
_PEAK_METHOD_COLORS = {
    "OmniPeak": BIN_COLORS["omnipeak"],
    "Default":  BIN_COLORS["default"],
    "ChromHMM": BIN_COLORS["default"],
    "HOMER":    BIN_COLORS["homer"],
    "MACS2":    BIN_COLORS["macs2"],
}
_PEAK_METHOD_ORDER = ["HOMER", "MACS2", "OmniPeak"]
_MARK_ORDER = ["H3K4me3", "H3K27ac", "H3K4me1", "H3K36me3", "H3K9me3", "H3K27me3"]


def _load_peak_frames(datasets, workdir):
    frames = []
    for ds in datasets:
        path = os.path.join(workdir, ds, "peaks", "peak_stats.tsv")
        if not os.path.exists(path):
            print(f"  skipping {path}: not found")
            continue
        df = pd.read_csv(path, sep="\t")[["method", "mark", "n_peaks", "mean_length"]]
        df["dataset"] = ds
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else None


def _peak_bar(data, col, ylabel, title, outpath, p_low=None, p_high=None, marks=None):
    if marks is None:
        present = data["mark"].unique()
        marks = [m for m in _MARK_ORDER if m in present]
        marks += sorted([m for m in present if m not in _MARK_ORDER])
    else:
        marks = [m for m in marks if m in data["mark"].unique()]
    methods = [m for m in _PEAK_METHOD_ORDER if m in data["method"].unique()]
    x = np.arange(len(marks))
    fig, ax = plt.subplots(figsize=(fig_width(max(3, len(marks) * len(methods) * 0.11 + 1)), 2.3))

    sns.barplot(data=data, x="mark", y=col, hue="method",
                order=marks, hue_order=methods, palette=_PEAK_METHOD_COLORS,
                ax=ax, **BAR_STYLE)

    strip_points(ax, data=data, x="mark", y=col, hue="method",
                 order=marks, hue_order=methods, dodge=True)

    ax.set_xticks(x)
    ax.set_xticklabels(marks, fontsize=TICK_FONTSIZE)
    ax.tick_params(axis="y", labelsize=TICK_FONTSIZE)
    ax.set_ylabel(ylabel, fontsize=AXIS_FONTSIZE)
    ax.grid(axis="y", alpha=0.3, linewidth=0.5)
    ax.legend(title="Method", fontsize=LEGEND_FONTSIZE, title_fontsize=LEGEND_TITLE_FONTSIZE,
              bbox_to_anchor=(1.01, 1), loc="upper left", borderaxespad=0)
    ax.set_title(title, **TITLE_STYLE)
    save_fig(fig, outpath)


def log_peak_outliers(df, p_low=5, p_high=95, marks=None):
    """Log peak count / mean length outliers (< p_low% or > p_high%) per method and mark."""
    methods = [m for m in _PEAK_METHOD_ORDER if m in df["method"].unique()]
    if marks is None:
        present = df["mark"].unique()
        marks = [m for m in _MARK_ORDER if m in present]
        marks += sorted([m for m in present if m not in _MARK_ORDER])
    else:
        marks = [m for m in marks if m in df["mark"].unique()]

    for col, col_name, unit in [("n_peaks", "Peak counts (n_peaks)", ""),
                                ("mean_length", "Mean peak length (bp)", " bp")]:
        print(f"=== Outliers for {col_name} (< {p_low}% or > {p_high}%) ===")
        total_count = 0
        for method in methods:
            for mark in marks:
                sub = df[(df["method"] == method) & (df["mark"] == mark)]
                if sub.empty:
                    continue
                vals = sub[col].dropna().values
                if len(vals) == 0:
                    continue
                q_low, q_high = np.percentile(vals, [p_low, p_high])
                lows = sub[sub[col] < q_low]
                highs = sub[sub[col] > q_high]
                outliers_count = len(lows) + len(highs)
                if outliers_count > 0:
                    total_count += outliers_count
                    print(f"  [{method}] {mark} (5th%: {q_low:.1f}, 95th%: {q_high:.1f}, total={len(vals)}):")
                    if not lows.empty:
                        low_strs = [f"{r['dataset']} ({r[col]:.1f}{unit})" if isinstance(r[col], float)
                                    else f"{r['dataset']} ({r[col]}{unit})"
                                    for _, r in lows.iterrows()]
                        print(f"    - Low outliers (< {p_low}%): {', '.join(low_strs)}")
                    if not highs.empty:
                        high_strs = [f"{r['dataset']} ({r[col]:.1f}{unit})" if isinstance(r[col], float)
                                     else f"{r['dataset']} ({r[col]}{unit})"
                                     for _, r in highs.iterrows()]
                        print(f"    - High outliers (> {p_high}%): {', '.join(high_strs)}")
        print(f"Total {col_name} outliers excluded: {total_count}\n")


def _plot_peak_count(datasets, workdir, outpath, p_low=None, p_high=None, marks=None):
    """Grouped bar chart: n_peaks per mark and method, mean ± std across datasets."""
    if isinstance(datasets, pd.DataFrame):
        data = datasets
    else:
        data = _load_peak_frames(datasets, workdir)
    if data is None or data.empty:
        print(f"  skipping {outpath}: no data")
        return
    n = data["dataset"].nunique()
    _peak_bar(data, "n_peaks", "Number of peaks",
              f"Peak count per mark and method  (mean ± std, n={n} datasets)", outpath,
              p_low=p_low, p_high=p_high, marks=marks)


def _plot_peak_length(datasets, workdir, outpath, p_low=None, p_high=None, marks=None):
    """Grouped bar chart: peak length per mark and method, mean ± std across datasets."""
    if isinstance(datasets, pd.DataFrame):
        data = datasets
    else:
        data = _load_peak_frames(datasets, workdir)
    if data is None or data.empty:
        print(f"  skipping {outpath}: no data")
        return
    n = data["dataset"].nunique()
    _peak_bar(data, "mean_length", "Mean peak length (bp)",
              f"Mean peak length per mark and method  (mean ± std, n={n} datasets)", outpath,
              p_low=p_low, p_high=p_high, marks=marks)


def _plot_mark_coverage(datasets, workdir, outpath, cells=None, relative=True):
    """Plot binarization mark coverage for multiple datasets."""
    import analyze_peaks
    if isinstance(datasets, pd.DataFrame):
        cov_df = datasets
    else:
        frames = []
        for i, ds in enumerate(datasets):
            tsv_path = os.path.join(workdir, ds, "peaks", "mark_coverage.tsv")
            if os.path.exists(tsv_path):
                df = pd.read_csv(tsv_path, sep="\t")
                frames.append(df)
            else:
                cand_tsvs = sorted(glob.glob(os.path.join(workdir, ds, "*", "peaks", "mark_coverage.tsv")))
                if cand_tsvs:
                    for cp in cand_tsvs:
                        df = pd.read_csv(cp, sep="\t")
                        frames.append(df)
                else:
                    cell = cells.get(ds, "") if isinstance(cells, dict) else (cells[i] if cells and i < len(cells) else None)
                    df = analyze_peaks.binarization_mark_coverage(ds, cell, workdir=workdir)
                    if not df.empty:
                        frames.append(df)
        if not frames:
            print(f"  skipping {outpath}: no data")
            return
        cov_df = pd.concat(frames, ignore_index=True)
    analyze_peaks.plot_mark_coverage(cov_df, outfile=outpath, relative=relative)


def _plot_mark_combinations(datasets, workdir, outpath, cells=None):
    """Plot binarization mark combinations for multiple datasets."""
    import analyze_peaks
    if isinstance(datasets, pd.DataFrame):
        comb_df = datasets
    else:
        frames = []
        for i, ds in enumerate(datasets):
            tsv_path = os.path.join(workdir, ds, "peaks", "mark_combinations.tsv")
            if os.path.exists(tsv_path):
                df = pd.read_csv(tsv_path, sep="\t")
                frames.append(df)
            else:
                cand_tsvs = sorted(glob.glob(os.path.join(workdir, ds, "*", "peaks", "mark_combinations.tsv")))
                if cand_tsvs:
                    for cp in cand_tsvs:
                        df = pd.read_csv(cp, sep="\t")
                        frames.append(df)
                else:
                    cell = cells.get(ds, "") if isinstance(cells, dict) else (cells[i] if cells and i < len(cells) else None)
                    df = analyze_peaks.binarization_mark_combinations(ds, cell, workdir=workdir)
                    if not df.empty:
                        frames.append(df)
        if not frames:
            print(f"  skipping {outpath}: no data")
            return
        comb_df = pd.concat(frames, ignore_index=True)
    analyze_peaks.plot_mark_combinations(comb_df, outfile=outpath)


def _plot_state_coverage(datasets, cells, workdir, markups_dir, nstates, outfile, match_method, ref_paths=None):
    """Grouped bar chart: fraction of genome per state, method as hue, all
    datasets pooled.
    """

    def _coverage(paths):
        """{state: total_bp} pooled across paths."""
        totals = {}
        for p in paths:
            p = Path(p)
            if not p.exists():
                print(f"  WARNING: missing {p}", file=sys.stderr)
                continue
            df = load_bed_df(str(p))[["state", "length"]]
            for state, bp in df.groupby("state")["length"].sum().items():
                totals[state] = totals.get(state, 0) + bp
        return totals

    all_states = set()
    method_fracs = {}  # label -> [{state: fraction}, ...], one per dataset

    for key, label, _ in INTER_DS_METHODS:
        per_ds = []
        if key == "ref":
            cov = _coverage(ref_beds(markups_dir, ref_paths=ref_paths))
            if cov:
                total = sum(cov.values())
                per_ds.append({s: bp / total for s, bp in cov.items()})
        else:
            for ds, cell in zip(datasets, cells):
                p = ds_method_bed(workdir, ds, cell, nstates, key, match_method)
                cov = _coverage([p])
                if cov:
                    total = sum(cov.values())
                    per_ds.append({s: bp / total for s, bp in cov.items()})
        if not per_ds:
            continue
        for d in per_ds:
            all_states.update(d.keys())
        method_fracs[label] = per_ds

    if not method_fracs:
        print(f"  skipping {outfile}: no data", file=sys.stderr)
        return

    states = sort_states(all_states)
    labels = [lbl for _, lbl, _ in INTER_DS_METHODS if lbl in method_fracs]
    colors = {lbl: col for _, lbl, col in INTER_DS_METHODS if lbl in method_fracs}

    rows = []   # one row per (state, dataset, method)
    for label in labels:
        for d in method_fracs[label]:
            for s in states:
                rows.append({"State": s, "Method": label, "fraction": d.get(s, 0.0)})
    plot_df = pd.DataFrame(rows)

    n_methods = len(labels)
    figw = fig_width(max(5, len(states) * n_methods * 0.11))

    # Broken y-axis: the upper panel holds Quies/Het, the lower one the rest.
    BREAK_LOW  = 0.20
    BREAK_HIGH = 0.40

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, sharex=True,
        figsize=(figw, 3),
        gridspec_kw={"height_ratios": [1, 4], "hspace": 0.06},
    )

    for ax in (ax_top, ax_bot):
        sns.barplot(
            data=plot_df, x="State", y="fraction", hue="Method",
            hue_order=labels, palette=colors,
            estimator="mean", ax=ax, legend=(ax is ax_top),
            **BAR_STYLE,
        )
        strip_points(ax, data=plot_df, x="State", y="fraction", hue="Method",
                     order=states, hue_order=labels,
                     size=1, alpha=0.4, jitter=0.2)

    ax_top.set_ylim(BREAK_HIGH, 1.02)
    ax_bot.set_ylim(0, BREAK_LOW)

    # Hiding the inner spines creates the visual break.
    ax_top.spines["bottom"].set_visible(False)
    ax_bot.spines["top"].set_visible(False)
    ax_top.tick_params(axis="x", bottom=False)

    # Diagonal break marks at the left and right edges of both panels.
    d = 0.012
    kwargs = dict(transform=fig.transFigure, color="k", clip_on=False, linewidth=0.6)
    for ax, sign in [(ax_top, -1), (ax_bot, 1)]:
        x0, x1 = ax.get_position().x0, ax.get_position().x1
        y  = ax.get_position().y0 if sign == 1 else ax.get_position().y1
        for x in (x0, x1):
            fig.add_artist(plt.Line2D([x - d, x + d], [y + sign * d * 1.5, y - sign * d * 1.5], **kwargs))

    for ax in (ax_top, ax_bot):
        ax.grid(axis="y", alpha=0.3, linewidth=0.5)
        ax.tick_params(axis="y", labelsize=TICK_FONTSIZE)

    ax_bot.tick_params(axis="x", labelsize=TICK_FONTSIZE, rotation=45)
    ax_bot.set_xlabel("Chromatin state", fontsize=AXIS_FONTSIZE)
    ax_top.set_xlabel("")

    # The legend goes above the panels, in rows of four: on the right it would
    # add its width to axes that fit_bar_widths() already makes up to
    # BAR_AXES_INCHES wide, past FULL_WIDTH. The title sits above the legend.
    legend_cols = 4
    ax_top.legend(title="Method", fontsize=LEGEND_FONTSIZE, title_fontsize=LEGEND_TITLE_FONTSIZE,
                  bbox_to_anchor=(0.5, 1.04), loc="lower center", borderaxespad=0,
                  ncol=legend_cols, frameon=False, columnspacing=1.2)
    if ax_bot.get_legend():
        ax_bot.get_legend().remove()
    legend_rows = -(-n_methods // legend_cols) + 1   # + the legend title

    ax_top.set_title(
        "Genomic coverage per chromatin state — ENCODE reference vs de-novo methods\n"
        f"(datasets: {', '.join(datasets)})",
        pad=legend_rows * LEGEND_FONTSIZE * 1.75 + 6,
        **TITLE_STYLE
    )
    ax_top.set_ylabel("")
    ax_bot.set_ylabel("Fraction of genome", fontsize=AXIS_FONTSIZE)
    save_fig(fig, outfile, tight=False)


def _stacked_composition_chart(coverages, labels, title, outfile,
                               label_fontsize=TICK_FONTSIZE):
    """Stacked 100% bar chart from a {label: {state: fraction}} dict."""
    all_states = set()
    for fracs in coverages.values():
        all_states.update(fracs.keys())
    states = sort_states(all_states)
    state_colors = state_palette(states)

    figw = fig_width(max(4, len(labels) * 0.4))
    # Tall enough for the plot itself next to the legend of every state, which
    # tight_layout() would otherwise make room for by flattening the axes.
    fig, ax = plt.subplots(figsize=(figw, 3.0))
    widen_bars(ax)
    x = np.arange(len(labels))
    bottom = np.zeros(len(labels))

    # Renormalize so the fractions sum to 1.0.
    norm_coverages = {}
    for lbl in labels:
        fracs = coverages[lbl]
        total = sum(fracs.get(st, 0.0) for st in states)
        if total > 0:
            norm_coverages[lbl] = {st: fracs.get(st, 0.0) / total for st in states}
        else:
            norm_coverages[lbl] = {st: 0.0 for st in states}

    for s in states:
        vals = np.array([norm_coverages[lbl].get(s, 0.0) for lbl in labels])
        ax.bar(x, vals, bottom=bottom, label=s, color=state_colors[s],
               edgecolor='none', width=0.8)
        bottom += vals

    # A single border around the whole stacked bar.
    ax.bar(x, bottom, color='none', edgecolor=BAR_STYLE["edgecolor"],
           linewidth=BAR_STYLE["linewidth"], width=0.8, label='_nolegend_')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=label_fontsize,
                       rotation=45, ha="right")
    ax.tick_params(axis="y", labelsize=TICK_FONTSIZE)
    ax.set_ylabel("Fraction of genome", fontsize=AXIS_FONTSIZE)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3, linewidth=0.5)
    # A compact legend, a point under the others: a twenty-state one would
    # otherwise outgrow the plot.
    ax.legend(title="State", fontsize=LEGEND_FONTSIZE - 1, title_fontsize=LEGEND_TITLE_FONTSIZE - 1,
              bbox_to_anchor=(1.01, 1), loc="upper left", borderaxespad=0, ncol=1,
              labelspacing=0.15, handlelength=1.2, handleheight=0.6, handletextpad=0.4,
              borderpad=0.3)
    ax.set_title(title, **TITLE_STYLE)
    save_fig(fig, outfile)


def _plot_reference_composition(markups_dir, outfile, ref_paths=None, ref_labels=None):
    """Stacked bar chart: state fraction per ENCODE reference segmentation."""
    beds = [str(p) for p in ref_paths] if ref_paths else ref_beds(markups_dir)
    if not beds:
        print(f"  skipping {outfile}: no reference beds", file=sys.stderr)
        return

    coverages = {}
    labels = []
    for i, path in enumerate(beds):
        if ref_labels and i < len(ref_labels):
            label = ref_labels[i]
        else:
            name = Path(path).name.replace(".bed.gz", "").replace(".bed", "")
            label = "_".join(name.split("_")[1:]).replace("_", " ")
        df = load_bed_df(path)[["state", "length"]]
        totals = df.groupby("state")["length"].sum()
        total_bp = totals.sum()
        coverages[label] = (totals / total_bp).to_dict() if total_bp > 0 else {}
        labels.append(label)

    # Sort by label
    combined = sorted(zip(labels, [coverages[l] for l in labels]), key=lambda x: x[0])
    labels = [x[0] for x in combined]
    coverages = {x[0]: x[1] for x in combined}

    _stacked_composition_chart(
        coverages, labels,
        f"State composition across ENCODE reference segmentations ({len(labels)} cell types)",
        outfile, label_fontsize=TICK_FONTSIZE,
    )


def _plot_method_composition(datasets, cells, workdir, markups_dir, nstates, outfile, match_method, ref_paths=None, title=None):
    """Stacked bar chart: mean state fraction per method, averaged across datasets."""

    def _fracs_from_path(path):
        p = Path(path)
        if not p.exists():
            return {}
        df = load_bed_df(str(p))[["state", "length"]]
        totals = df.groupby("state")["length"].sum()
        total_bp = totals.sum()
        return (totals / total_bp).to_dict() if total_bp > 0 else {}

    coverages = {}
    labels_out = []
    for key, label, _ in INTER_DS_METHODS:
        if key == "ref":
            beds = ref_beds(markups_dir, ref_paths=ref_paths)
            per_ds = [_fracs_from_path(b) for b in beds]
        else:
            per_ds = [
                _fracs_from_path(ds_method_bed(workdir, ds, cell, nstates, key, match_method))
                for ds, cell in zip(datasets, cells)
            ]
        per_ds = [d for d in per_ds if d]
        if not per_ds:
            continue
        all_states = set().union(*[d.keys() for d in per_ds])
        mean_fracs = {
            s: float(np.mean([d.get(s, 0.0) for d in per_ds]))
            for s in all_states
        }
        coverages[label] = mean_fracs
        labels_out.append(label)

    _stacked_composition_chart(
        coverages, labels_out,
        title or "State composition per method — mean across datasets",
        outfile, label_fontsize=TICK_FONTSIZE,
    )


def _plot_per_dataset_method_composition(datasets, cells, workdir, nstates,
                                         method_key, method_label, outfile, match_method,
                                         ref_paths=None, markups_dir=None):
    """Stacked bar chart: state fraction per dataset for a single method.

    The bars are labelled with the cell names, not the dataset keys.
    """

    def _fracs_from_path(path):
        p = Path(path)
        if not p.exists():
            return {}
        df = load_bed_df(str(p))[["state", "length"]]
        totals = df.groupby("state")["length"].sum()
        total_bp = totals.sum()
        return (totals / total_bp).to_dict() if total_bp > 0 else {}

    coverages = {}
    labels_out = []
    if method_key in ("ref", "reference"):
        for ds, cell in zip(datasets, cells):
            bed = None
            if ref_paths:
                for rp in ref_paths:
                    rp_path = Path(rp)
                    if ds in rp_path.parts or rp == f"{ds}/{rp_path.name}" or f"/{ds}/" in str(rp) or str(rp).startswith(f"{ds}/"):
                        bed = rp
                        break
            if bed is None and workdir:
                ds_dir = Path(workdir) / ds
                if ds_dir.exists():
                    matches = sorted(ds_dir.glob("*_chromhmm.bed")) + sorted(ds_dir.glob("*_chromhmm.bed.gz"))
                    if matches:
                        bed = str(matches[0])
            if bed is None and markups_dir:
                markups_path = Path(markups_dir) / "15state"
                if markups_path.exists():
                    matches = [f for f in sorted(markups_path.glob("*.bed.gz")) + sorted(markups_path.glob("*.bed"))
                               if ds.lower() in f.name.lower() or cell.lower() in f.name.lower()]
                    if matches:
                        bed = str(matches[0])
            if bed:
                fracs = _fracs_from_path(bed)
                if fracs:
                    coverages[cell] = fracs
                    labels_out.append(cell)
    else:
        for ds, cell in zip(datasets, cells):
            try:
                bed = ds_method_bed(workdir, ds, cell, nstates, method_key, match_method)
            except KeyError:
                continue
            fracs = _fracs_from_path(bed)
            if fracs:
                coverages[cell] = fracs
                labels_out.append(cell)

    if not coverages:
        print(f"  skipping {outfile}: no data for method {method_key}", file=sys.stderr)
        return

    _stacked_composition_chart(
        coverages, labels_out,
        f"State composition — {method_label} (per dataset)",
        outfile, label_fontsize=TICK_FONTSIZE,
    )


def _plot_sweep_composition(datasets, cells, workdir, nstates,
                            method_key, method_label, thresholds, outfile,
                            match_method="matched", title=None):
    """Stacked bar chart: state fraction across parameter sweep thresholds for a single method, averaged across datasets."""
    def _fracs_from_path(path):
        p = Path(path)
        if not p.exists():
            return {}
        df = load_bed_df(str(p))[["state", "length"]]
        totals = df.groupby("state")["length"].sum()
        total_bp = totals.sum()
        return (totals / total_bp).to_dict() if total_bp > 0 else {}

    coverages = {}
    labels_out = []
    for th in thresholds:
        th_str = f"{th:g}"
        per_ds = []
        for ds, cell in zip(datasets, cells):
            root = Path(workdir) / ds / "functional_chr1_sweep"
            if method_key == CHROMHMM_DEFAULT:
                bed = root / "chromhmm_default" / f"{th:g}" / "model" / f"{cell}_{nstates}_dense_{match_method}.bed"
            else:
                caller = method_key.replace("kmeans_", "")
                bed = root / caller / f"{th:g}" / f"{caller}_kmeans_states_{match_method}.bed"
            if bed.exists():
                fracs = _fracs_from_path(bed)
                if fracs:
                    per_ds.append(fracs)
        if per_ds:
            all_states = set().union(*[d.keys() for d in per_ds])
            mean_fracs = {s: float(np.mean([d.get(s, 0.0) for d in per_ds])) for s in all_states}
            coverages[th_str] = mean_fracs
            labels_out.append(th_str)

    if not coverages:
        print(f"  skipping {outfile}: no sweep data for method {method_key}", file=sys.stderr)
        return

    _stacked_composition_chart(
        coverages, labels_out,
        title or f"State composition along parameter sweep — {method_label} (mean across datasets)",
        outfile, label_fontsize=TICK_FONTSIZE,
    )


def plot_sweep_composition(datasets, cells, workdir, nstates,
                           method_key, method_label, thresholds, outfile,
                           match_method="matched", title=None):
    return _plot_sweep_composition(
        datasets, cells, workdir, nstates,
        method_key, method_label, thresholds, outfile,
        match_method=match_method, title=title,
    )


def _plot_all_methods_sweep_composition(datasets, cells, workdir, nstates,
                                        methods_config, outfile,
                                        match_method="matched", title=None):
    """Multi-panel stacked bar chart: state fraction across sweep thresholds for each method."""
    def _fracs_from_path(path):
        p = Path(path)
        if not p.exists():
            return {}
        df = load_bed_df(str(p))[["state", "length"]]
        totals = df.groupby("state")["length"].sum()
        total_bp = totals.sum()
        return (totals / total_bp).to_dict() if total_bp > 0 else {}

    all_states = set()
    method_data = []

    for method_key, method_label, thresholds in methods_config:
        coverages = {}
        labels_out = []
        for th in thresholds:
            th_str = f"{th:g}"
            per_ds = []
            for ds, cell in zip(datasets, cells):
                root = Path(workdir) / ds / "functional_chr1_sweep"
                if method_key == CHROMHMM_DEFAULT:
                    bed = root / "chromhmm_default" / f"{th:g}" / "model" / f"{cell}_{nstates}_dense_{match_method}.bed"
                else:
                    caller = method_key.replace("kmeans_", "")
                    bed = root / caller / f"{th:g}" / f"{caller}_kmeans_states_{match_method}.bed"
                if bed.exists():
                    fracs = _fracs_from_path(bed)
                    if fracs:
                        per_ds.append(fracs)
            if per_ds:
                m_states = set().union(*[d.keys() for d in per_ds])
                all_states.update(m_states)
                mean_fracs = {s: float(np.mean([d.get(s, 0.0) for d in per_ds])) for s in m_states}
                coverages[th_str] = mean_fracs
                labels_out.append(th_str)
        if coverages:
            method_data.append((method_key, method_label, coverages, labels_out))

    if not method_data:
        print(f"  skipping {outfile}: no sweep data", file=sys.stderr)
        return

    states = sort_states(all_states)
    state_colors = state_palette(states)

    n_methods = len(method_data)
    fig, axes = plt.subplots(1, n_methods, figsize=(fig_width(1.6 * n_methods + 1.2), 2.5),
                             sharey=True, squeeze=False)

    for i, (m_key, m_label, coverages, labels) in enumerate(method_data):
        ax = axes[0, i]
        widen_bars(ax)
        x = np.arange(len(labels))
        bottom = np.zeros(len(labels))

        norm_coverages = {}
        for lbl in labels:
            fracs = coverages[lbl]
            total = sum(fracs.get(st, 0.0) for st in states)
            norm_coverages[lbl] = {st: fracs.get(st, 0.0) / total for st in states} if total > 0 else {st: 0.0 for st in states}

        for s in states:
            vals = np.array([norm_coverages[lbl].get(s, 0.0) for lbl in labels])
            ax.bar(x, vals, bottom=bottom, label=s, color=state_colors[s], edgecolor='none', width=0.8)
            bottom += vals

        ax.bar(x, bottom, color='none', edgecolor=BAR_STYLE['edgecolor'],
               linewidth=BAR_STYLE['linewidth'], width=0.8, label='_nolegend_')

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=TICK_FONTSIZE, rotation=45, ha='right')
        ax.tick_params(axis='y', labelsize=TICK_FONTSIZE)
        if i == 0:
            ax.set_ylabel('Fraction of genome', fontsize=AXIS_FONTSIZE)
        ax.set_ylim(0, 1)
        ax.grid(axis='y', alpha=0.3, linewidth=0.5)
        ax.set_title(m_label, **TITLE_STYLE)
        ax.set_xlabel('Threshold', fontsize=AXIS_FONTSIZE)

    axes[0, -1].legend(title='State', fontsize=LEGEND_FONTSIZE,
                       title_fontsize=LEGEND_TITLE_FONTSIZE,
                       bbox_to_anchor=(1.01, 1), loc='upper left', borderaxespad=0, ncol=1)

    fig.suptitle(title or 'State composition along parameter sweep (mean across datasets)', **TITLE_STYLE)
    save_fig(fig, outfile, bar_width=False)


def plot_all_methods_sweep_composition(datasets, cells, workdir, nstates,
                                       methods_config, outfile,
                                       match_method="matched", title=None):
    return _plot_all_methods_sweep_composition(
        datasets, cells, workdir, nstates,
        methods_config, outfile,
        match_method=match_method, title=title,
    )


def _plot_method_similarity_distribution(inter_ds_dir, methods, outfile,
                                         group_a=None, group_b=None):
    """Bar plot: pairwise similarity distributions per de-novo method and metric.

    Each bar is the upper triangle of a method's kappa/Jaccard matrix, one value
    per dataset pair. group_a / group_b, when given, keep only pairs with one
    dataset from each group.
    """
    # Kappa is the only one whose matrix is not called *_similarity_matrix.
    metric_configs = [
        (COMPOSITION_DISPLAY, f"{COMPOSITION}_similarity_matrix.tsv",
                              SIMILARITY_COLORS[COMPOSITION_DISPLAY]),
        (KAPPA_DISPLAY,       f"{KAPPA}_matrix.tsv",
                              SIMILARITY_COLORS[KAPPA_DISPLAY]),
        (JACCARD_DISPLAY,     f"{JACCARD}_similarity_matrix.tsv",
                              SIMILARITY_COLORS[JACCARD_DISPLAY]),
    ]

    def _ds_name(label):
        """Dataset prefix of a matrix index label like 'imr90:method'."""
        return label.split(":")[0]

    rows = []
    for method in methods:
        label = _SAMPLE_TO_INFO.get(method, (method,))[0]
        for metric, filename, _ in metric_configs:
            path = os.path.join(inter_ds_dir, method, filename)
            if not os.path.exists(path):
                print(f"  WARNING: missing {path}", file=sys.stderr)
                continue
            mat = pd.read_csv(path, sep="\t", index_col=0)
            n = len(mat)
            for i in range(n):
                for j in range(i + 1, n):
                    ds_i = _ds_name(mat.index[i])
                    ds_j = _ds_name(mat.index[j])
                    if group_a is not None and group_b is not None:
                        if not ((ds_i in group_a and ds_j in group_b) or
                                (ds_i in group_b and ds_j in group_a)):
                            continue
                    rows.append({"Method": label, "Metric": metric, "value": float(mat.iloc[i, j]),
                                 "ds_i": ds_i, "ds_j": ds_j})

    if not rows:
        print(f"  skipping {outfile}: no data", file=sys.stderr)
        return

    plot_df = pd.DataFrame(rows)
    method_labels = group_methods(
        [_SAMPLE_TO_INFO.get(m, (m,))[0] for m in methods
         if _SAMPLE_TO_INFO.get(m, (m,))[0] in plot_df["Method"].unique()])
    palette = SIMILARITY_COLORS

    n_methods = len(method_labels)
    fig, ax = plt.subplots(figsize=(fig_width(max(5, n_methods * 0.7 + 1.5)), 2.5))
    sns.barplot(
        data=plot_df, x="Method", y="value", hue="Metric",
        order=method_labels,
        hue_order=SIMILARITY_ORDER,
        palette=palette,
        estimator="mean", ax=ax, **BAR_STYLE,
    )
    strip_points(ax, data=plot_df, x="Method", y="value", hue="Metric",
                 order=method_labels,
                 hue_order=SIMILARITY_ORDER)
    ax.set_xlabel("")
    ax.set_ylabel("Pairwise similarity", fontsize=AXIS_FONTSIZE)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3, linewidth=0.5)
    n_ds = pd.concat([plot_df["ds_i"], plot_df["ds_j"]]).nunique()
    n_pairs = plot_df[plot_df["Metric"] == COMPOSITION_DISPLAY]["Method"].count() // max(n_methods, 1)
    pair_desc = " — ChIP↔Mint-ChIP pairs only" if (group_a and group_b) else ""
    ax.set_title(
        f"Inter-dataset similarity by method{pair_desc}\n"
        f"({n_methods} methods, n={n_ds} datasets, {n_pairs} pairs each)",
        **TITLE_STYLE
    )
    group_xticks(ax, method_labels, rotation=45, fontsize=TICK_FONTSIZE)
    ax.tick_params(axis="y", labelsize=TICK_FONTSIZE)
    ax.legend(title="Metric", fontsize=LEGEND_FONTSIZE, title_fontsize=LEGEND_TITLE_FONTSIZE,
              bbox_to_anchor=(1.01, 1), loc="upper left", borderaxespad=0)
    save_fig(fig, outfile)


def _plot_reference_distribution(comp_path, kappa_path, jaccard_path, outfile):
    """Bar plot of pairwise similarity among ENCODE reference segmentations."""
    metrics = list(zip(SIMILARITY_ORDER, [comp_path, kappa_path, jaccard_path]))
    rows = []
    for metric, path in metrics:
        mat = pd.read_csv(path, sep="\t", index_col=0)
        n = len(mat)
        for i in range(n):
            for j in range(i + 1, n):
                rows.append({"Metric": metric, "value": float(mat.iloc[i, j])})
    plot_df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(2.5, 2.5))
    sns.barplot(data=plot_df, x="Metric", y="value", hue="Metric",
                order=SIMILARITY_ORDER, palette=SIMILARITY_COLORS,
                estimator="mean", ax=ax, legend=False, **BAR_STYLE)
    strip_points(ax, data=plot_df, x="Metric", y="value",
                 order=SIMILARITY_ORDER, dodge=False)
    ax.set_xlabel("")
    ax.set_ylabel("Pairwise similarity", fontsize=AXIS_FONTSIZE)
    ax.tick_params(axis="x", labelsize=TICK_FONTSIZE)
    ax.tick_params(axis="y", labelsize=TICK_FONTSIZE)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3, linewidth=0.5)
    n_refs_pairs = plot_df[plot_df["Metric"] == COMPOSITION_DISPLAY]["value"].count()
    title = (
        f"Inter-reference similarity distribution\n"
        f"({int((-1 + (1 + 8 * n_refs_pairs) ** 0.5) / 2 + 1)} ENCODE references, {n_refs_pairs} pairs each metric)"
    )
    ax.set_title(title, **TITLE_STYLE)
    save_fig(fig, outfile)


def plot_reference_n_segments(datasets, methods_dirs, labels, outfile, title):
    """Bar chart: number of segments of each dataset's own ENCODE reference,
    one grey bar per dataset (the "ref" row of its comparison_table).
    """
    vals, labs = [], []
    for ds, mdir, lab in zip(datasets, methods_dirs, labels):
        table = _load_comparison_table(mdir)
        if table is None:
            continue
        row = table[table["method"] == "ref"]
        if row.empty or "n_segments" not in row.columns:
            continue
        try:
            vals.append(float(row["n_segments"].iloc[0]) / 1000.0)
            labs.append(lab)
        except (TypeError, ValueError):
            continue
        if not vals:
            print(f"  skipping {outfile}: no reference data")
            return
    fig, ax = plt.subplots(figsize=(fig_width(max(2.5, len(labs) * 0.6)), 2.1))
    x = np.arange(len(labs))
    ax.bar(x, vals, color=BIN_COLORS["reference"], edgecolor=BAR_STYLE["edgecolor"], linewidth=BAR_STYLE["linewidth"])
    ax.set_xticks(x)
    ax.set_xticklabels(labs, rotation=45, ha="right", fontsize=TICK_FONTSIZE)
    ax.tick_params(axis="y", labelsize=TICK_FONTSIZE)
    ax.set_ylabel("Segments (×10³)", fontsize=AXIS_FONTSIZE)
    ax.set_title(title, **TITLE_STYLE)
    ax.grid(axis="y", alpha=0.3)
    yr = ax.get_ylim()[1] - ax.get_ylim()[0]
    for i, v in enumerate(vals):
        ax.text(i, v + yr * 0.01, f"{v:.0f}", ha="center", va="bottom", fontsize=LABEL_FONTSIZE)
    save_fig(fig, outfile)


def _plot_per_dataset_all_methods_composition(datasets, cells, workdir, nstates,
                                              methods, outdir, match_method):
    """Stacked bar chart: state fraction per method for each dataset."""

    def _fracs_from_path(path):
        p = Path(path)
        if not p.exists():
            return {}
        df = load_bed_df(str(p))[["state", "length"]]
        totals = df.groupby("state")["length"].sum()
        total_bp = totals.sum()
        return (totals / total_bp).to_dict() if total_bp > 0 else {}

    for ds, cell in zip(datasets, cells):
        coverages = {}
        labels_out = []
        for key, label, _ in methods:
            if key == "ref":
                continue
            try:
                bed = ds_method_bed(workdir, ds, cell, nstates, key, match_method)
                fracs = _fracs_from_path(bed)
                if fracs:
                    coverages[label] = fracs
                    labels_out.append(label)
            except KeyError:
                continue

        if not coverages:
            continue

        outfile = os.path.join(outdir, f"ds_composition_{ds}.pdf")
        _stacked_composition_chart(
            coverages, labels_out,
            f"State composition — {ds}",
            outfile, label_fontsize=TICK_FONTSIZE,
        )


def run_summary_plots(datasets=None, methods_dirs=None, analysis_dirs=None,
                      outdir=None, workdir=None, markups_dir=None, cells=None,
                      methods=None, marks=None, nstates=15, match_method='jaccard',
                      ref_paths=None, ref_labels=None,
                      state_coverage_outfile=None,
                      peak_count_outfile=None, peak_length_outfile=None,
                      peak_stats_outfile=None, mark_coverage_outfile=None,
                      mark_coverage_absolute_outfile=None,
                      mark_coverage_relative_outfile=None,
                      mark_combinations_outfile=None,
                      binarization_mark_coverage_outfile=None,
                      binarization_mark_coverage_absolute_outfile=None,
                      binarization_mark_coverage_relative_outfile=None,
                      binarization_mark_combinations_outfile=None,
                      ref_composition_outfile=None,
                      ref_comp_matrix=None,
                      ref_kappa_matrix=None, ref_jaccard_matrix=None,
                      ref_dist_outfile=None,
                      method_composition_outfile=None,
                      method_composition_title=None,
                      method_ds_composition_outdir=None,
                      all_methods_composition_outdir=None,
                      rep_consistency_outdir=None,
                      method_sim_dist_indir=None, method_sim_dist_methods=None,
                      method_sim_dist_outfile=None,
                      method_sim_dist_group_a=None, method_sim_dist_group_b=None,
                      method_sim_dist_filtered_outfile=None):
    """Cross-dataset summary bar plots and similarity distributions.

    Each *_outfile / *_outdir argument that is set selects one plot group.
    """
    args = SimpleNamespace(
        datasets=datasets or [], methods_dirs=methods_dirs or [],
        analysis_dirs=analysis_dirs or [], outdir=outdir, workdir=workdir,
        markups_dir=markups_dir, cells=cells or [], methods=methods or [],
        nstates=nstates, marks=marks, match_method=match_method,
        ref_paths=ref_paths, ref_labels=ref_labels,
        state_coverage_outfile=state_coverage_outfile,
        peak_count_outfile=peak_count_outfile, peak_length_outfile=peak_length_outfile,
        peak_stats_outfile=peak_stats_outfile,
        mark_coverage_outfile=mark_coverage_outfile,
        mark_coverage_absolute_outfile=mark_coverage_absolute_outfile,
        mark_coverage_relative_outfile=mark_coverage_relative_outfile,
        mark_combinations_outfile=mark_combinations_outfile,
        binarization_mark_coverage_outfile=binarization_mark_coverage_outfile,
        binarization_mark_coverage_absolute_outfile=binarization_mark_coverage_absolute_outfile,
        binarization_mark_coverage_relative_outfile=binarization_mark_coverage_relative_outfile,
        binarization_mark_combinations_outfile=binarization_mark_combinations_outfile,
        ref_composition_outfile=ref_composition_outfile,
        ref_comp_matrix=ref_comp_matrix,
        ref_kappa_matrix=ref_kappa_matrix, ref_jaccard_matrix=ref_jaccard_matrix,
        ref_dist_outfile=ref_dist_outfile,
        method_composition_outfile=method_composition_outfile,
        method_composition_title=method_composition_title,
        method_ds_composition_outdir=method_ds_composition_outdir,
        all_methods_composition_outdir=all_methods_composition_outdir,
        rep_consistency_outdir=rep_consistency_outdir,
        method_sim_dist_indir=method_sim_dist_indir,
        method_sim_dist_methods=method_sim_dist_methods or [],
        method_sim_dist_outfile=method_sim_dist_outfile,
        method_sim_dist_group_a=method_sim_dist_group_a,
        method_sim_dist_group_b=method_sim_dist_group_b,
        method_sim_dist_filtered_outfile=method_sim_dist_filtered_outfile)

    # --methods narrows the module-level method lists for this call only.
    global INTER_DS_METHODS, METHOD_PALETTE, METHODS_POOLED
    saved = INTER_DS_METHODS, METHOD_PALETTE, METHODS_POOLED
    try:
        _run_summary_plots(args)
    finally:
        INTER_DS_METHODS, METHOD_PALETTE, METHODS_POOLED = saved


def _run_summary_plots(args):
    """The plot groups run_summary_plots selected, from its arguments."""
    if args.methods:
        # Narrow the global method lists/palettes to the requested subset.
        global INTER_DS_METHODS, METHOD_PALETTE, METHODS_POOLED
        methods_map = {m[0] if isinstance(m, (list, tuple)) else m: m
                       for m in INTER_DS_METHODS}
        new_methods = []
        # The state-level plots (coverage, composition) always show the ENCODE
        # reference; the bar/table plots key it off "ref" instead, so a stray
        # entry here is harmless to them.
        req_keys = [m[0] if isinstance(m, (list, tuple)) else m for m in args.methods]
        if "ref" not in req_keys and "ref" in methods_map:
            new_methods.append(methods_map["ref"])
        for k in args.methods:
            k_key = k[0] if isinstance(k, (list, tuple)) else k
            if k_key in methods_map:
                m = methods_map[k_key]
                if isinstance(m, (list, tuple)):
                    new_methods.append(m)
                else:
                    new_methods.append((m, m.replace("_", " ").title(), "#808080"))
            elif isinstance(k, (list, tuple)):
                new_methods.append(k)
            else:
                new_methods.append((k, k.replace("_", " ").title(), "#808080"))
        INTER_DS_METHODS = new_methods
        METHOD_PALETTE = {label: color for _, label, color in INTER_DS_METHODS}
        METHODS_POOLED = [m[0] for m in INTER_DS_METHODS]

    if args.outdir:
        if not (len(args.datasets) == len(args.methods_dirs) == len(args.analysis_dirs)):
            raise ValueError("--datasets, --methods-dirs and --analysis-dirs must have equal lengths")
        os.makedirs(args.outdir, exist_ok=True)
        ds, mdirs, adirs = args.datasets, args.methods_dirs, args.analysis_dirs

        data = _collect_table_col(ds, mdirs, "entropy", include_ref=True)
        _plot_summary(data, "Transition matrix entropy",
                      "Entropy (bits)",
                      os.path.join(args.outdir, "summary_entropy.pdf"),
                      order=list(dict.fromkeys(["ref"] + METHODS_POOLED)))


        data = _collect_table_col(ds, mdirs, "enrich_Tx_ExpressedGeneBodies", include_ref=True)
        _plot_summary(data, "Tx enrichment at expressed gene bodies", "Fold enrichment",
                      os.path.join(args.outdir, "summary_enrich_tx.pdf"),
                      partial_note=True, order=list(dict.fromkeys(["ref"] + METHODS_POOLED)))

        data = _collect_table_col(ds, mdirs, "sensitivity_Tx_ExpressedGeneBodies", include_ref=True) * 100.0
        _plot_summary(data, "Tx bp overlap at expressed gene bodies", "% overlap",
                      os.path.join(args.outdir, "summary_sensitivity_tx.pdf"),
                      partial_note=True, order=list(dict.fromkeys(["ref"] + METHODS_POOLED)))

        data = _collect_table_col(ds, mdirs, "coverage_Tx_ExpressedGeneBodies", include_ref=True) * 100.0
        _plot_summary(data, "Tx bp overlap by expressed genes", "% overlap",
                      os.path.join(args.outdir, "summary_coverage_tx.pdf"),
                      partial_note=True, order=list(dict.fromkeys(["ref"] + METHODS_POOLED)))

        tx_sens = _collect_table_col(ds, mdirs, "sensitivity_Tx_ExpressedGeneBodies", include_ref=True) * 100.0
        tx_cov = _collect_table_col(ds, mdirs, "coverage_Tx_ExpressedGeneBodies", include_ref=True) * 100.0
        _plot_2way_scatter(tx_sens, tx_cov,
                           "Tx state validation (Expressed Gene Bodies)",
                           "Expressed gene bodies bp overlap (Sensitivity, %)",
                           "Tx state bp overlap (Precision, %)",
                           os.path.join(args.outdir, "summary_2way_tx.pdf"),
                           order=list(dict.fromkeys(["ref"] + METHODS_POOLED)))

        # Expressed TSS validation (±2kb window by default).
        for suffix in ("",):
            # enrichment was only plotted for 2kb originally, but we can do both if present.
            data = _collect_table_col(ds, mdirs, "enrich_Tss_ExpressedTSS2kb", include_ref=True)
            if not data.empty:
                _plot_summary(data, "Tss enrichment at Expressed TSS", "Fold enrichment",
                              os.path.join(args.outdir, f"summary_enrich_tss_exptss{suffix}.pdf"),
                              order=list(dict.fromkeys(["ref"] + METHODS_POOLED)))

            data = _collect_table_col(ds, mdirs, "sensitivity_Tss_ExpressedTSS2kb", include_ref=True) * 100.0
            _plot_summary(data, "Tss bp overlap at Expressed TSS", "% overlap",
                          os.path.join(args.outdir, f"summary_sensitivity_tss_exptss{suffix}.pdf"),
                          partial_note=True, order=list(dict.fromkeys(["ref"] + METHODS_POOLED)))

            data = _collect_table_col(ds, mdirs, "coverage_Tss_ExpressedTSS2kb", include_ref=True) * 100.0
            _plot_summary(data, "Tss bp overlap by Expressed TSS", "% overlap",
                          os.path.join(args.outdir, f"summary_coverage_tss_exptss{suffix}.pdf"),
                          partial_note=True, order=list(dict.fromkeys(["ref"] + METHODS_POOLED)))

            exptss_sens = _collect_table_col(ds, mdirs, "sensitivity_Tss_ExpressedTSS2kb", include_ref=True) * 100.0
            exptss_cov = _collect_table_col(ds, mdirs, "coverage_Tss_ExpressedTSS2kb", include_ref=True) * 100.0
            _plot_2way_scatter(exptss_sens, exptss_cov,
                               "Tss state validation (Expressed TSS)",
                               "Expressed TSS bp overlap (Sensitivity, %)",
                               "Tss state bp overlap (Precision, %)",
                               os.path.join(args.outdir, f"summary_2way_tss_exptss{suffix}.pdf"),
                               order=list(dict.fromkeys(["ref"] + METHODS_POOLED)))

        data = _collect_table_col(ds, mdirs, "enrich_Active_NonExpGeneBodies", include_ref=True)
        _plot_summary(data, "Active states enrichment at Non-expressed Gene Bodies", "Fold enrichment",
                      os.path.join(args.outdir, "summary_enrich_active_nonexp.pdf"),
                      partial_note=True, order=list(dict.fromkeys(["ref"] + METHODS_POOLED)))

        data = _collect_table_col(ds, mdirs, "enrich_Quies_NonExpGeneBodies", include_ref=True)
        _plot_summary(data, "Quiescent states enrichment at Non-expressed Gene Bodies", "Fold enrichment",
                      os.path.join(args.outdir, "summary_enrich_quies_nonexp.pdf"),
                      partial_note=True, order=list(dict.fromkeys(["ref"] + METHODS_POOLED)))

        # ATAC-seq validation.
        data = _collect_table_col(ds, mdirs, "enrich_Active_ATAC", include_ref=True)
        _plot_summary(data, "Active chromatin enrichment at ATAC-seq peaks", "Fold enrichment",
                      os.path.join(args.outdir, "summary_enrich_active_atac.pdf"),
                      partial_note=True, order=list(dict.fromkeys(["ref"] + METHODS_POOLED)))

        data = _collect_table_col(ds, mdirs, "sensitivity_Active_ATAC", include_ref=True) * 100.0
        _plot_summary(data, "Active states bp overlap at ATAC-seq peaks", "% overlap",
                      os.path.join(args.outdir, "summary_sensitivity_active_atac.pdf"),
                      partial_note=True, order=list(dict.fromkeys(["ref"] + METHODS_POOLED)))

        data = _collect_table_col(ds, mdirs, "coverage_Active_ATAC", include_ref=True) * 100.0
        _plot_summary(data, "Active states bp overlap by ATAC-seq peaks", "% overlap",
                      os.path.join(args.outdir, "summary_coverage_active_atac.pdf"),
                      partial_note=True, order=list(dict.fromkeys(["ref"] + METHODS_POOLED)))

        atac_sens = _collect_table_col(ds, mdirs, "sensitivity_Active_ATAC", include_ref=True) * 100.0
        atac_cov = _collect_table_col(ds, mdirs, "coverage_Active_ATAC", include_ref=True) * 100.0
        _plot_2way_scatter(atac_sens, atac_cov,
                           "Active chromatin validation (ATAC-seq)",
                           "ATAC-seq peaks bp overlap (Sensitivity, %)",
                           "Active states bp overlap (Precision, %)",
                           os.path.join(args.outdir, "summary_2way_active_atac.pdf"),
                           order=list(dict.fromkeys(["ref"] + METHODS_POOLED)))

        data = _collect_table_col(ds, mdirs, "sensitivity_Tss_ATAC", include_ref=True) * 100.0
        _plot_summary(data, "Tss bp overlap at ATAC-seq peaks", "% overlap",
                      os.path.join(args.outdir, "summary_sensitivity_tss_atac.pdf"),
                      partial_note=True, order=list(dict.fromkeys(["ref"] + METHODS_POOLED)))

        data = _collect_table_col(ds, mdirs, "sensitivity_Enh_ATAC", include_ref=True) * 100.0
        _plot_summary(data, "Enh bp overlap at ATAC-seq peaks", "% overlap",
                      os.path.join(args.outdir, "summary_sensitivity_enh_atac.pdf"),
                      partial_note=True, order=list(dict.fromkeys(["ref"] + METHODS_POOLED)))

        data = _collect_table_col(ds, mdirs, "enrich_Quies_ATAC", include_ref=True)
        _plot_summary(data, "Quiescent states enrichment at ATAC-seq peaks", "Fold enrichment",
                      os.path.join(args.outdir, "summary_enrich_quies_atac.pdf"),
                      partial_note=True, order=list(dict.fromkeys(["ref"] + METHODS_POOLED)))

        # Tx segment lengths.
        data = _collect_table_col(ds, mdirs, "median_Tx_length", include_ref=True)
        _plot_summary(data, "Median Tx (transcription) segment length", "bp",
                      os.path.join(args.outdir, "summary_median_tx_length.pdf"),
                      order=list(dict.fromkeys(["ref"] + METHODS_POOLED)))

        data = _collect_table_col(ds, mdirs, "mean_Tx_length", include_ref=True)
        _plot_summary(data, "Mean Tx (transcription) segment length", "bp",
                      os.path.join(args.outdir, "summary_mean_tx_length.pdf"),
                      order=list(dict.fromkeys(["ref"] + METHODS_POOLED)))

        data = _collect_table_col(ds, mdirs, "n_segments", include_ref=True) / 1000.0
        _plot_summary(data, "Total number of segments", "Segments (×10³)",
                      os.path.join(args.outdir, "summary_n_segments.pdf"),
                      order=list(dict.fromkeys(["ref"] + METHODS_POOLED)))

        # Similarity vs ENCODE reference.
        _plot_summary(_collect_table_col(ds, mdirs, f"{KAPPA}_vs_ref", include_ref=True),
                      f"Agreement vs ENCODE reference ({KAPPA_DISPLAY})", f"Cohen's {KAPPA_DISPLAY}",
                      os.path.join(args.outdir, "summary_kappa_vs_ref.pdf"),
                      order=list(dict.fromkeys(["ref"] + METHODS_POOLED)))

        _plot_summary(_collect_table_col(ds, mdirs, f"{COMPOSITION}_vs_ref", include_ref=True),
                      f"Agreement vs ENCODE reference ({COSINE_DISPLAY})",
                      f"{COSINE_DISPLAY} similarity",
                      os.path.join(args.outdir, "summary_cosine_vs_ref.pdf"),
                      order=list(dict.fromkeys(["ref"] + METHODS_POOLED)))


        _plot_per_state_metrics(ds, adirs, args.outdir, match_method=args.match_method)

        _plot_mark_coverage(ds, args.workdir or ".", os.path.join(args.outdir, "binarization_mark_coverage_absolute.pdf"), cells=args.cells, relative=False)
        _plot_mark_coverage(ds, args.workdir or ".", os.path.join(args.outdir, "binarization_mark_coverage_relative.pdf"), cells=args.cells, relative=True)
        _plot_mark_combinations(ds, args.workdir or ".", os.path.join(args.outdir, "binarization_mark_combinations.pdf"), cells=args.cells)

    if args.state_coverage_outfile:
        if not (args.workdir and (args.markups_dir or args.ref_paths) and args.cells):
            raise ValueError("--workdir, --markups-dir/--ref-paths and --cells are required for coverage plots")
        if len(args.datasets) != len(args.cells):
            raise ValueError("--datasets and --cells must have equal lengths")

        os.makedirs(os.path.dirname(os.path.abspath(args.state_coverage_outfile)), exist_ok=True)
        _plot_state_coverage(args.datasets, args.cells, args.workdir, args.markups_dir,
                             args.nstates, args.state_coverage_outfile, args.match_method,
                             ref_paths=args.ref_paths)

    if args.peak_count_outfile:
        if not args.workdir:
            raise ValueError("--workdir is required for --peak-count-outfile")
        os.makedirs(os.path.dirname(os.path.abspath(args.peak_count_outfile)), exist_ok=True)
        _plot_peak_count(args.datasets, args.workdir, args.peak_count_outfile, marks=args.marks)

    if args.peak_length_outfile:
        if not args.workdir:
            raise ValueError("--workdir is required for --peak-length-outfile")
        os.makedirs(os.path.dirname(os.path.abspath(args.peak_length_outfile)), exist_ok=True)
        _plot_peak_length(args.datasets, args.workdir, args.peak_length_outfile, marks=args.marks)

    mark_cov_out = args.mark_coverage_outfile or args.binarization_mark_coverage_outfile
    if mark_cov_out:
        os.makedirs(os.path.dirname(os.path.abspath(mark_cov_out)), exist_ok=True)
        _plot_mark_coverage(args.datasets, args.workdir or ".", mark_cov_out, cells=args.cells, relative=True)

    mark_cov_abs_out = args.mark_coverage_absolute_outfile or args.binarization_mark_coverage_absolute_outfile
    if mark_cov_abs_out:
        os.makedirs(os.path.dirname(os.path.abspath(mark_cov_abs_out)), exist_ok=True)
        _plot_mark_coverage(args.datasets, args.workdir or ".", mark_cov_abs_out, cells=args.cells, relative=False)

    mark_cov_rel_out = args.mark_coverage_relative_outfile or args.binarization_mark_coverage_relative_outfile
    if mark_cov_rel_out:
        os.makedirs(os.path.dirname(os.path.abspath(mark_cov_rel_out)), exist_ok=True)
        _plot_mark_coverage(args.datasets, args.workdir or ".", mark_cov_rel_out, cells=args.cells, relative=True)

    mark_comb_out = args.mark_combinations_outfile or args.binarization_mark_combinations_outfile
    if mark_comb_out:
        os.makedirs(os.path.dirname(os.path.abspath(mark_comb_out)), exist_ok=True)
        _plot_mark_combinations(args.datasets, args.workdir or ".", mark_comb_out, cells=args.cells)

    # Deprecated: split into the two plots above.
    if args.peak_stats_outfile:
        print("  WARNING: --peak-stats-outfile is deprecated, splitting into n_peaks and peak_length", 
              file=sys.stderr)
        if not args.workdir:
            raise ValueError("--workdir is required for --peak-stats-outfile")
        
        outdir = os.path.dirname(os.path.abspath(args.peak_stats_outfile))
        os.makedirs(outdir, exist_ok=True)
        _plot_peak_count(args.datasets, args.workdir, os.path.join(outdir, "n_peaks.pdf"), marks=args.marks)
        _plot_peak_length(args.datasets, args.workdir, os.path.join(outdir, "peak_length.pdf"), marks=args.marks)

    if args.ref_composition_outfile:
        if not (args.markups_dir or args.ref_paths):
            raise ValueError("--markups-dir or --ref-paths is required for --ref-composition-outfile")
        os.makedirs(os.path.dirname(os.path.abspath(args.ref_composition_outfile)), exist_ok=True)
        _plot_reference_composition(args.markups_dir, args.ref_composition_outfile, 
                                     ref_paths=args.ref_paths, ref_labels=args.ref_labels)

    if args.ref_dist_outfile:
        if not (args.ref_comp_matrix and args.ref_kappa_matrix and args.ref_jaccard_matrix):
            raise ValueError("--ref-comp-matrix, --ref-kappa-matrix and --ref-jaccard-matrix are required "
                     "for --ref-dist-outfile")
        os.makedirs(os.path.dirname(os.path.abspath(args.ref_dist_outfile)), exist_ok=True)
        _plot_reference_distribution(args.ref_comp_matrix,
                                     args.ref_kappa_matrix,
                                     args.ref_jaccard_matrix, args.ref_dist_outfile)

    if args.method_sim_dist_outfile:
        if not (args.method_sim_dist_indir and args.method_sim_dist_methods):
            raise ValueError("--method-sim-dist-indir and --method-sim-dist-methods are required "
                     "for --method-sim-dist-outfile")
        os.makedirs(os.path.dirname(os.path.abspath(args.method_sim_dist_outfile)), exist_ok=True)
        _plot_method_similarity_distribution(
            args.method_sim_dist_indir, args.method_sim_dist_methods,
            args.method_sim_dist_outfile,
        )

    if args.method_sim_dist_filtered_outfile:
        if not (args.method_sim_dist_indir and args.method_sim_dist_methods):
            raise ValueError("--method-sim-dist-indir and --method-sim-dist-methods are required "
                     "for --method-sim-dist-filtered-outfile")
        if not (args.method_sim_dist_group_a and args.method_sim_dist_group_b):
            print("  WARNING: skipping filtered similarity distribution: "
                  "both --method-sim-dist-group-a and --method-sim-dist-group-b "
                  "must be non-empty", file=sys.stderr)
        else:
            os.makedirs(os.path.dirname(os.path.abspath(args.method_sim_dist_filtered_outfile)), exist_ok=True)
            _plot_method_similarity_distribution(
                args.method_sim_dist_indir, args.method_sim_dist_methods,
                args.method_sim_dist_filtered_outfile,
                group_a=set(args.method_sim_dist_group_a),
                group_b=set(args.method_sim_dist_group_b),
            )

    if args.rep_consistency_outdir:
        if len(args.datasets) != len(args.methods_dirs):
            raise ValueError("--datasets and --methods-dirs must have equal lengths")
        _plot_rep_consistency(args.datasets, args.methods_dirs, args.rep_consistency_outdir)
        _plot_rep_similarity_distribution(
            args.datasets, args.methods_dirs,
            os.path.join(args.rep_consistency_outdir, "rep_consistency_distribution.pdf"),
        )
        _plot_rep_consistency_per_state(args.datasets, args.methods_dirs, args.rep_consistency_outdir)

    if args.method_composition_outfile:
        if not (args.markups_dir or args.ref_paths):
            raise ValueError("--markups-dir or --ref-paths is required for --method-composition-outfile")
        os.makedirs(os.path.dirname(os.path.abspath(args.method_composition_outfile)), exist_ok=True)
        _plot_method_composition(args.datasets, args.cells, args.workdir, args.markups_dir,
                                 args.nstates, args.method_composition_outfile, args.match_method,
                                 ref_paths=args.ref_paths, title=getattr(args, 'method_composition_title', None))

    if args.method_ds_composition_outdir:
        if not (args.workdir and args.cells and args.datasets):
            raise ValueError("--workdir, --datasets and --cells are required for "
                     "--method-ds-composition-outdir")
        if len(args.datasets) != len(args.cells):
            raise ValueError("--datasets and --cells must have equal lengths")
        os.makedirs(args.method_ds_composition_outdir, exist_ok=True)
        _supp_methods = [
            ("reference",      DISPLAY_NAMES.get("reference", "ENCODE Reference")),
            (CHROMHMM_DEFAULT, DISPLAY_NAMES[CHROMHMM_DEFAULT]),
            (CHROMHMM_OMNI,    DISPLAY_NAMES[CHROMHMM_OMNI]),
            (KMEANS_OMNI,      DISPLAY_NAMES[KMEANS_OMNI]),
            (CHROMHMM_HOMER,   DISPLAY_NAMES[CHROMHMM_HOMER]),
            (KMEANS_HOMER,     DISPLAY_NAMES[KMEANS_HOMER]),
            (CHROMHMM_MACS2,   DISPLAY_NAMES[CHROMHMM_MACS2]),
            (KMEANS_MACS2,     DISPLAY_NAMES[KMEANS_MACS2]),
        ]
        if args.methods:
            req_keys = set(m[0] if isinstance(m, (list, tuple)) else m for m in args.methods)
            if args.ref_paths or args.markups_dir:
                req_keys.add("reference")
            _supp_methods = [m for m in _supp_methods if m[0] in req_keys]
        for method_key, method_label in _supp_methods:
            outfile = os.path.join(args.method_ds_composition_outdir,
                                   f"method_ds_composition_{method_key}.pdf")
            _plot_per_dataset_method_composition(
                args.datasets, args.cells, args.workdir, args.nstates,
                method_key, method_label, outfile, args.match_method,
                ref_paths=args.ref_paths, markups_dir=args.markups_dir,
            )

    if args.all_methods_composition_outdir:
        if not (args.workdir and args.cells and args.datasets):
            raise ValueError("--workdir, --datasets and --cells are required for "
                             "--all-methods-composition-outdir")
        os.makedirs(args.all_methods_composition_outdir, exist_ok=True)
        _plot_per_dataset_all_methods_composition(
            args.datasets, args.cells, args.workdir, args.nstates,
            INTER_DS_METHODS, args.all_methods_composition_outdir, args.match_method
        )


# ---------------------------------------------------------------------------
# State-switch enrichment plots (Nature Figure 5c)
# ---------------------------------------------------------------------------

STATE_SWITCH_GRID_CONFIG = [
    [("Individual", CHROMHMM_DISPLAY, CHROMHMM_DEFAULT),
     ("Individual", HOMER_DISPLAY, KMEANS_HOMER),
     ("Individual", MACS2_DISPLAY, KMEANS_MACS2),
     ("Individual", OMNI_DISPLAY, KMEANS_OMNI)],
    [("Joint", CHROMHMM_DISPLAY, JOINT_CHROMHMM),
     ("Joint", HOMER_DISPLAY, JOINT_KMEANS_HOMER),
     ("Joint", MACS2_DISPLAY, JOINT_KMEANS_MACS2),
     ("Joint", OMNI_DISPLAY, JOINT_KMEANS_OMNI)],
]


# The panels of the multi-panel state-switch figures are a quarter of
# FULL_WIDTH wide, with the colorbar under them rather than beside, so a cell
# of a family x family heatmap is about 0.2 in: "-0.25" fits it at 5.5 pt.
STATE_SWITCH_GRID_ANNOT_FONTSIZE = 5.5
STATE_SWITCH_CBAR_LABEL = r"State-switch enrichment  $\log_{10}(P_{\mathrm{between}} / P_{\mathrm{within}})$"


def _state_switch_panels_layout(fig, sm, left, xlabel="Destination state family"):
    """Margins of a multi-panel state-switch figure, fixed in inches, one
    *xlabel* for all the panels and the horizontal colorbar under it.

    *left* inches hold the row labels; the colorbar sits under the rotated
    destination labels, so the panels get the whole page width.
    """
    fig_w, fig_h = fig.get_size_inches()
    plt.subplots_adjust(top=1 - 0.4 / fig_h, bottom=1.3 / fig_h, left=left / fig_w,
                        right=1 - 0.05 / fig_w, hspace=0.2, wspace=0.08)
    centre = (left / fig_w + 1 - 0.05 / fig_w) / 2
    fig.text(centre, 0.45 / fig_h, xlabel, ha="center", va="bottom", fontsize=AXIS_FONTSIZE)
    cbar_ax = fig.add_axes([centre - 1.2 / fig_w, 0.27 / fig_h, 2.4 / fig_w, 0.08 / fig_h])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
    cbar.set_label(STATE_SWITCH_CBAR_LABEL, fontsize=AXIS_FONTSIZE)
    cbar.ax.tick_params(labelsize=TICK_FONTSIZE)
    return cbar


def plot_state_switch_heatmap(enrichment_df, title=None, path=None,
                              vmin=-1.0, vmax=1.0, cmap="RdBu_r",
                              annot=True, fmt=".2f", figsize=(HALF_WIDTH, 3.0),
                              xlabel="Destination state family",
                              ylabel="Source state family"):
    """Plot a single state-switch enrichment heatmap."""
    fig, ax = plt.subplots(figsize=figsize)
    df = enrichment_df.copy()

    sns.heatmap(
        df,
        vmin=vmin,
        vmax=vmax,
        center=0,
        cmap=cmap,
        annot=annot,
        fmt=fmt,
        annot_kws={"fontsize": ANNOTATION_FONTSIZE},
        cbar_kws={"label": r"$\log_{10}(P_{\mathrm{between}} / P_{\mathrm{within}})$"},
        linewidths=0.5,
        ax=ax
    )
    if title:
        ax.set_title(title, **TITLE_STYLE)
    ax.set_xlabel(xlabel, fontsize=AXIS_FONTSIZE)
    ax.set_ylabel(ylabel, fontsize=AXIS_FONTSIZE)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=TICK_FONTSIZE)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=TICK_FONTSIZE)
    plt.tight_layout()
    if path:
        save_fig(fig, path)
    return fig, ax


def plot_state_switch_grid(enrichment_by_config, path=None,
                           title="Chromatin state-switch enrichment across biological conditions",
                           vmin=-1.0, vmax=1.0, cmap="RdBu_r", annot=True, fmt=".2f",
                           figsize=(FULL_WIDTH, 4.9)):
    """Plot the main 2x4 state-switch enrichment grid.

    Arrange:
    - Rows of panels: Individual and Joint training.
    - Columns of panels: ChromHMM, HOMER, MACS2, OmniPeak.
    - Inside each panel: source state family x destination state family.

    Parameters
    ----------
    enrichment_by_config : dict
        Mapping from method key (e.g. 'chromhmm_default', 'joint_kmeans_homer', etc.)
        or (regime, caller) tuple -> pd.DataFrame or 2D array of enrichment values.
    path : str, optional
        File path to save the figure.
    title : str
        Super-title for the figure.
    vmin, vmax : float
        Color scale limits (symmetric around 0).
    cmap : str
        Colormap name.
    annot : bool
        Whether to annotate cells with values.
    fmt : str
        String formatting for annotations.
    figsize : tuple
        Figure size in inches.
    """
    n_rows = 2
    n_cols = 4

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, sharex=True, sharey=True)

    norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)
    sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)

    for r, row_cfg in enumerate(STATE_SWITCH_GRID_CONFIG):
        regime_label = "Individual training" if r == 0 else "Joint training"
        for c, (regime, caller, method_key) in enumerate(row_cfg):
            ax = axes[r, c]

            df = None
            if isinstance(enrichment_by_config, dict):
                if method_key in enrichment_by_config:
                    df = enrichment_by_config[method_key]
                elif (regime, caller) in enrichment_by_config:
                    df = enrichment_by_config[(regime, caller)]
                elif (r, c) in enrichment_by_config:
                    df = enrichment_by_config[(r, c)]

            if df is not None and hasattr(df, "shape") and df.shape[0] > 0:
                sns.heatmap(
                    df,
                    vmin=vmin,
                    vmax=vmax,
                    center=0,
                    cmap=cmap,
                    annot=annot,
                    fmt=fmt,
                    annot_kws={"fontsize": STATE_SWITCH_GRID_ANNOT_FONTSIZE},
                    cbar=False,
                    linewidths=0.5,
                    linecolor="#ececec",
                    ax=ax
                )
                ax.set_title(f"{caller} ({regime.lower()})", fontsize=AXIS_FONTSIZE, fontweight="bold", pad=3)
            else:
                ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
                ax.set_title(f"{caller} ({regime.lower()})", fontsize=AXIS_FONTSIZE, fontweight="bold", pad=3)

            if c == 0:
                ax.set_ylabel(f"{regime_label}\nSource state family", fontsize=AXIS_FONTSIZE)
            else:
                ax.set_ylabel("")

            # One destination label under all the panels, by the colorbar
            ax.set_xlabel("")
            if r == n_rows - 1:
                ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=TICK_FONTSIZE)

            ax.tick_params(axis="y", labelsize=TICK_FONTSIZE)

    # Two-line row labels and the longest family name on the left
    _state_switch_panels_layout(fig, sm, left=1.3)
    if title:
        fig.suptitle(title, y=1 - 0.03 / fig.get_figheight(), va="top", **TITLE_STYLE)

    if path:
        save_fig(fig, path, tight=False, bar_width=False)

    return fig, axes


def plot_state_switch_datasets(enrichments_by_dataset, method_label="ChromHMM default",
                               path=None, title=None,
                               vmin=-1.0, vmax=1.0, cmap="RdBu_r", annot=True, fmt=".2f",
                               figsize=None, panel_size=1.9):
    """Plot state-switch enrichment heatmaps for a specific method across datasets side by side.

    One row of *panel_size* inch square panels, not capped at FULL_WIDTH: at
    the page width the annotated values of the panels run into each other.

    Parameters
    ----------
    enrichments_by_dataset : dict
        Mapping from dataset name/label (e.g. 'ENCODE', 'SAGAconf', '1000 epigenomes', 'Aggregated') -> pd.DataFrame.
    method_label : str
        Method display name for the title.
    path : str, optional
        File path to save the figure.
    title : str, optional
        Super-title for the figure.
    vmin, vmax : float
        Color scale limits.
    cmap : str
        Colormap name.
    annot : bool
        Whether to annotate cells with values.
    fmt : str
        Annotation formatting string.
    figsize : tuple, optional
        Figure size in inches, overrides *panel_size*.
    """
    n_datasets = len(enrichments_by_dataset)
    if figsize is None:
        # The row labels and the colorbar under the panels, as laid out by
        # _state_switch_panels_layout(), plus the gaps between the panels
        figsize = (1.23 + panel_size * (n_datasets + 0.08 * (n_datasets - 1)),
                   panel_size + 1.7)

    fig, axes = plt.subplots(1, n_datasets, figsize=figsize, sharey=True)
    if n_datasets == 1:
        axes = [axes]

    norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)
    sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)

    for i, (ds_name, df) in enumerate(enrichments_by_dataset.items()):
        ax = axes[i]
        if df is not None and hasattr(df, "shape") and df.shape[0] > 0:
            sns.heatmap(
                df,
                vmin=vmin,
                vmax=vmax,
                center=0,
                cmap=cmap,
                annot=annot,
                fmt=fmt,
                annot_kws={"fontsize": STATE_SWITCH_GRID_ANNOT_FONTSIZE},
                cbar=False,
                linewidths=0.5,
                linecolor="#ececec",
                ax=ax
            )
        else:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)

        ax.set_title(ds_name, fontsize=AXIS_FONTSIZE, fontweight="bold", pad=3)
        # One destination label under all the panels, by the colorbar
        ax.set_xlabel("")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=TICK_FONTSIZE)

        if i == 0:
            ax.set_ylabel("Source state family", fontsize=AXIS_FONTSIZE)
        else:
            ax.set_ylabel("")

        ax.tick_params(axis="y", labelsize=TICK_FONTSIZE)

    _state_switch_panels_layout(fig, sm, left=1.18)
    if title is None:
        title = f"{method_label} chromatin state-switch enrichment across datasets"
    fig.suptitle(title, y=1 - 0.03 / fig.get_figheight(), va="top", **TITLE_STYLE)

    if path:
        save_fig(fig, path, tight=False, bar_width=False)

    return fig, axes


AGREEMENT_DATASET_SYMBOLS = {
    "encode": ("o", "ENCODE"),
    "sagaconf": ("s", "SAGAconf"),
    "epi1000": ("^", "1000 epigenomes"),
}


def _agreement_dataset_symbols(dataset_symbols=None):
    """{dataset: (marker, display name)}; plain names get the default marker."""
    if dataset_symbols is None:
        return dict(AGREEMENT_DATASET_SYMBOLS)
    default_markers = {k: v[0] for k, v in AGREEMENT_DATASET_SYMBOLS.items()}
    return {k: v if isinstance(v, tuple) and len(v) == 2 else (default_markers.get(k, "o"), str(v))
            for k, v in dataset_symbols.items()}


def _agreement_metric_display_name(metric):
    return r"Cohen's $\kappa$" if str(metric).lower() == "kappa" else str(metric)


def _setup_agreement_dumbbell_axes(ax, methods):
    """Thin separator lines between the method columns and the x range."""
    for i_m in range(1, len(methods)):
        ax.axvline(i_m - 0.5, color="#cccccc", linewidth=0.6, zorder=0)
    ax.set_xlim(-0.5, len(methods) - 0.5)


def _finish_agreement_dumbbell(fig, ax, methods, dataset_symbols, metric, title,
                               ylim=(0.0, 0.90), extra_comparison_handles=()):
    """Method tick labels, y axis, the dataset and comparison legends on the
    right, title and margins of the replicate vs cross-sample dumbbell plots."""
    xs = np.arange(len(methods))
    ax.set_xticks(xs)
    ax.set_xticklabels([display_name(m) for m in methods], rotation=45, ha="right", fontsize=TICK_FONTSIZE)

    metric_display_name = _agreement_metric_display_name(metric)
    ax.set_ylabel(f"{metric_display_name} agreement index", fontsize=AXIS_FONTSIZE)
    ax.set_ylim(*ylim)
    ax.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE)

    # Legend 1: Datasets (symbols)
    dataset_handles = [
        mlines.Line2D([], [], color="none", marker=marker, markersize=4.5,
                      markerfacecolor="#666666", markeredgecolor="black", markeredgewidth=0.5,
                      label=label)
        for ds, (marker, label) in dataset_symbols.items()
    ]

    # Legend 2: Agreement Comparison (solid vs open)
    comparison_handles = [
        mlines.Line2D([], [], color="black", marker="o", markersize=4, markerfacecolor="black",
                      linestyle="none", label="Replicates (within-condition)"),
        mlines.Line2D([], [], color="black", marker="o", markersize=4, markerfacecolor="white",
                      markeredgewidth=1.0, linestyle="none", label="Cross-sample (between-condition)")
    ] + list(extra_comparison_handles)

    # Fixed margins in inches, so extra figure width goes to the plot area
    fig_w = fig.get_size_inches()[0]
    plt.subplots_adjust(top=0.90, bottom=0.25, left=0.6 / fig_w, right=1 - 1.75 / fig_w)

    leg1 = ax.legend(handles=dataset_handles, title="Datasets", fontsize=LEGEND_FONTSIZE,
                     title_fontsize=LEGEND_TITLE_FONTSIZE, loc="upper left", bbox_to_anchor=(1.02, 1.0),
                     frameon=True, edgecolor="#cccccc")
    leg2 = _legend_below(ax, leg1, handles=comparison_handles, title="Comparison", fontsize=LEGEND_FONTSIZE,
                         title_fontsize=LEGEND_TITLE_FONTSIZE, frameon=True, edgecolor="#cccccc")
    _fit_right_legends(fig, leg1, leg2)

    if title is None:
        title = f"Replicate vs. cross-sample agreement ({metric_display_name})"
    ax.set_title(title, **TITLE_STYLE)


def _legend_below(ax, upper, x=1.02, **kwargs):
    """A second legend of *ax*, right under its legend *upper*.

    At print size a legend takes a good share of the axes height, so a fixed
    anchor in axes fraction would overlap the two; place the axes first.
    """
    ax.add_artist(upper)
    extent = upper.get_window_extent(ax.figure.canvas.get_renderer())
    y0 = ax.transAxes.inverted().transform((extent.x0, extent.y0))[1]
    return ax.legend(loc="upper left", bbox_to_anchor=(x, y0 - 0.02), **kwargs)


def _fit_right_legends(fig, *legends):
    """Narrow the axes of *fig* so the *legends* to their right end inside
    the figure: a figure at its print width must not grow when saved."""
    renderer = fig.canvas.get_renderer()
    width = max(leg.get_window_extent(renderer).width for leg in legends) / fig.dpi
    fig.subplots_adjust(right=1 - (width + 0.25) / fig.get_figwidth())


def plot_replicates_vs_cross_sample_dumbbell(comparisons, metric="Kappa", path=None, methods=None,
                                             title=None, figsize=(FULL_WIDTH, 2.6),
                                             dataset_symbols=None, **kwargs):
    """Connected paired point-range (dumbbell) plot of within-condition replicate agreement vs between-condition cross-sample agreement.

    For each method on the x-axis, displays the 3 datasets side-by-side using distinct marker symbols
    (circle for ENCODE, square for SAGAconf, triangle for 1000 epigenomes). Replicate agreement (within-condition)
    is shown as filled markers and cross-sample agreement (between-condition) as open markers, connected by a
    vertical stem colored by method.

    Parameters
    ----------
    comparisons : pd.DataFrame
        DataFrame with columns ['Dataset', 'Method', 'Comparison', 'Metric', 'Value'].
    metric : str
        Metric to display (e.g. 'Kappa', 'AMI', 'Jaccard', 'Composition'). Defaults to 'Kappa'.
    path : str, optional
        Path to save the output PDF figure.
    methods : list, optional
        List of method keys to include. Defaults to the 8 standard methods (Individual and Joint).
    title : str, optional
        Title for the figure.
    figsize : tuple, optional
        Figure size in inches. Defaults to (FULL_WIDTH, 2.6), the print size.
    dataset_symbols : dict, optional
        Mapping from dataset key to (marker, display_name).
    """
    if dataset_symbols is None:
        dataset_symbols = kwargs.get("dataset_markers", kwargs.get("dataset_names", None))
    dataset_symbols = _agreement_dataset_symbols(dataset_symbols)

    if methods is None:
        methods = STATE_RETENTION_METHODS

    # Filter comparisons for the chosen metric and comparisons
    sub = comparisons[
        (comparisons["Metric"].astype(str).str.lower() == str(metric).lower())
        & comparisons["Comparison"].isin(["replicates", "cross_sample"])
        & comparisons["Method"].isin(methods)
    ]

    if sub.empty:
        print(f"  no comparison data for metric {metric}")
        return None, None

    means = sub.groupby(["Dataset", "Method", "Comparison"], observed=False)["Value"].mean().unstack(level="Comparison")

    fig, ax = plt.subplots(figsize=figsize)

    xs = np.arange(len(methods))
    ds_keys = list(dataset_symbols.keys())
    n_ds = len(ds_keys)
    width = 0.44
    offsets = np.linspace(-width / 2, width / 2, n_ds) if n_ds > 1 else [0.0]

    _setup_agreement_dumbbell_axes(ax, methods)

    for i_m, m in enumerate(methods):
        c = method_color(m)
        for i_ds, ds in enumerate(ds_keys):
            marker, ds_name = dataset_symbols[ds]
            x = xs[i_m] + offsets[i_ds]

            if (ds, m) in means.index:
                y_repl = means.loc[(ds, m), "replicates"] if "replicates" in means.columns else np.nan
                y_cross = means.loc[(ds, m), "cross_sample"] if "cross_sample" in means.columns else np.nan

                if pd.notna(y_repl) and pd.notna(y_cross):
                    # Vertical stem connecting cross-sample floor to replicate ceiling
                    ax.plot([x, x], [y_cross, y_repl], color=c, linestyle="-", linewidth=1.0, alpha=0.85, zorder=2)
                    # Replicates (solid)
                    ax.scatter(x, y_repl, marker=marker, s=16, facecolor=c, edgecolor="black", linewidth=0.5, zorder=4)
                    # Cross-sample (open)
                    ax.scatter(x, y_cross, marker=marker, s=16, facecolor="white", edgecolor=c, linewidth=1.0, zorder=4)
                elif pd.notna(y_repl):
                    ax.scatter(x, y_repl, marker=marker, s=16, facecolor=c, edgecolor="black", linewidth=0.5, zorder=4)

    _finish_agreement_dumbbell(fig, ax, methods, dataset_symbols, metric, title)

    if path:
        save_fig(fig, path, tight=False, bar_width=False)

    return fig, ax


# Alias for backward compatibility
plot_replicates_vs_cross_sample_scatter = plot_replicates_vs_cross_sample_dumbbell


AGREEMENT_SPREAD_LEVEL = 0.95


def replicates_vs_cross_sample_spread(comparisons, metric="Kappa", methods=None,
                                      level=AGREEMENT_SPREAD_LEVEL):
    """Per (Dataset, Method) mean and central `level` range of the metric over
    the replicate pairs and over the cross-sample pairs.

    Columns Dataset, Method, then for X in (Replicates, Cross): X (mean),
    X_lo, X_hi (the (1 - level) / 2 and (1 + level) / 2 percentiles of the
    per-pair values) and X_n (pairs).
    """
    if methods is None:
        methods = STATE_RETENTION_METHODS
    sub = comparisons[
        (comparisons["Metric"].astype(str).str.lower() == str(metric).lower())
        & comparisons["Comparison"].isin(["replicates", "cross_sample"])
        & comparisons["Method"].isin(methods)
        & comparisons["Value"].notna()
    ]
    q_lo, q_hi = (1 - level) / 2, (1 + level) / 2
    rows = []
    for (ds, m), g in sub.groupby(["Dataset", "Method"], observed=True, sort=False):
        row = {"Dataset": ds, "Method": m}
        for comp, col in (("replicates", "Replicates"), ("cross_sample", "Cross")):
            v = g.loc[g["Comparison"] == comp, "Value"].to_numpy(dtype=float)
            if len(v):
                row.update({col: v.mean(), f"{col}_lo": np.quantile(v, q_lo),
                            f"{col}_hi": np.quantile(v, q_hi), f"{col}_n": len(v)})
            else:
                row.update({col: np.nan, f"{col}_lo": np.nan, f"{col}_hi": np.nan,
                            f"{col}_n": 0})
        rows.append(row)
    columns = ["Dataset", "Method"] + [f"{c}{s}" for c in ("Replicates", "Cross")
                                       for s in ("", "_lo", "_hi", "_n")]
    return pd.DataFrame(rows, columns=columns)



def plot_replicates_vs_cross_sample_dumbbell_var(comparisons, metric="Kappa", path=None, methods=None,
                                                 title=None, figsize=(FULL_WIDTH, 2.6), dataset_symbols=None,
                                                 level=AGREEMENT_SPREAD_LEVEL):
    """plot_replicates_vs_cross_sample_dumbbell() without the connecting stems:
    for each method and dataset the replicate (filled) and cross-sample (open)
    mean agreement sit side by side, each with an error bar over the central
    `level` share of its per-pair values (replicates_vs_cross_sample_spread(),
    the spread shown by plot_replicates_vs_cross_sample_crosshair()).
    Returns (fig, ax, spread).
    """
    dataset_symbols = _agreement_dataset_symbols(dataset_symbols)
    if methods is None:
        methods = STATE_RETENTION_METHODS
    spread = replicates_vs_cross_sample_spread(comparisons, metric=metric,
                                               methods=methods, level=level)
    if spread.empty:
        print(f"  no comparison data for metric {metric}")
        return None, None, spread

    fig, ax = plt.subplots(figsize=figsize)

    xs = np.arange(len(methods))
    ds_keys = list(dataset_symbols.keys())
    n_ds = len(ds_keys)
    width = 0.56
    offsets = np.linspace(-width / 2, width / 2, n_ds) if n_ds > 1 else np.array([0.0])
    # Replicates and cross-sample of a dataset side by side, inside its slot
    step = width / max(n_ds - 1, 1)
    pair_dx = step * 0.22

    _setup_agreement_dumbbell_axes(ax, methods)
    # Light grey stripes under every other dataset slot to tell the datasets apart
    for x_m in xs:
        for i_ds in range(1, n_ds, 2):
            x0 = x_m + offsets[i_ds]
            ax.axvspan(x0 - step / 2, x0 + step / 2, color="lightgrey", alpha=0.3,
                       linewidth=0, zorder=0)

    idx = spread.set_index(["Dataset", "Method"])
    for i_m, m in enumerate(methods):
        c = method_color(m)
        for i_ds, ds in enumerate(ds_keys):
            if (ds, m) not in idx.index:
                continue
            r = idx.loc[(ds, m)]
            marker = dataset_symbols[ds][0]
            for col, dx, face, edge, lw in (("Replicates", -pair_dx, c, "black", 0.5),
                                            ("Cross", pair_dx, "white", c, 0.9)):
                y, lo, hi = r[col], r[f"{col}_lo"], r[f"{col}_hi"]
                if not np.isfinite(y):
                    continue
                x = xs[i_m] + offsets[i_ds] + dx
                if np.isfinite(lo) and np.isfinite(hi):
                    ax.errorbar(x, y, yerr=[[max(y - lo, 0)], [max(hi - y, 0)]], fmt="none",
                                ecolor=c, elinewidth=0.7, capsize=1.0, capthick=0.6,
                                alpha=0.9, zorder=3)
                ax.scatter(x, y, marker=marker, s=12, facecolor=face, edgecolor=edge,
                           linewidth=lw, zorder=4)

    # Room for the error bars; kappa per pair can drop below 0
    vals = spread[[f"{c}{s}" for c in ("Replicates", "Cross") for s in ("", "_lo", "_hi")]]
    vals = vals.to_numpy(dtype=float).ravel()
    vals = vals[np.isfinite(vals)]
    lo = min(0.0, vals.min() - 0.02) if len(vals) else 0.0
    hi = min(max(0.90, vals.max() + 0.02), 1.0) if len(vals) else 0.90

    pct = f"{100 * level:g}%"
    interval_handle = mlines.Line2D([], [], color="black", linewidth=0.7, marker="_", markersize=3,
                                    label=f"Central {pct} of pairs")
    _finish_agreement_dumbbell(fig, ax, methods, dataset_symbols, metric, title,
                               ylim=(lo, hi), extra_comparison_handles=[interval_handle])

    if path:
        save_fig(fig, path, tight=False, bar_width=False)
    return fig, ax, spread

def plot_replicates_vs_cross_sample_crosshair(comparisons, metric="Kappa", path=None,
                                              methods=None, title=None, datasets=None,
                                              level=AGREEMENT_SPREAD_LEVEL, note=None,
                                              panel_size=1.6):
    """Replicate (within-condition) vs cross-sample (between-condition)
    agreement with crosshair spreads, in the layout of
    plot_state_retention_scatter().

    One panel per dataset on shared axes, the legend on the right; every
    method is a point at the mean (replicate, cross-sample) agreement, the
    crosshair spans the central `level` share of the per-pair values on each
    axis (the spread of the agreement, not an interval of its mean). On the
    diagonal samples of different conditions agree as well as replicates.
    """
    if methods is None:
        methods = STATE_RETENTION_METHODS
    if datasets is None:
        datasets = {"encode": "ENCODE", "sagaconf": "SAGAconf", "epi1000": "1000 epigenomes"}
    spread = replicates_vs_cross_sample_spread(comparisons, metric=metric,
                                               methods=methods, level=level)
    datasets = {ds: name for ds, name in datasets.items() if (spread["Dataset"] == ds).any()}
    if not datasets:
        print(f"  no replicate / cross-sample data for metric {metric}")
        return None, None, spread
    methods = [m for m in methods if (spread["Method"] == m).any()]

    is_kappa = str(metric).lower() == "kappa"
    metric_display_name = r"Cohen's $\kappa$" if is_kappa else str(metric)

    # Shared square limits over every point and crosshair
    vals = spread[[f"{c}{s}" for c in ("Replicates", "Cross")
                   for s in ("", "_lo", "_hi")]].to_numpy(dtype=float).ravel()
    vals = vals[np.isfinite(vals)]
    if len(vals):
        lo, hi = vals.min(), vals.max()
        pad = max(0.04 * (hi - lo), 0.01)
        lo, hi = max(lo - pad, -1.0 if lo < 0 else 0.0), min(hi + pad, 1.0)
    else:
        lo, hi = 0.0, 1.0

    # The legend column is wide enough for the longest model name; the
    # footer under the panels is added by _footer_layout().
    legend_width = 1.25
    n_panels = len(datasets)
    fig, axes = plt.subplots(
        1, n_panels + 1,
        figsize=(fig_width(0.95 * panel_size * (n_panels + legend_width) + 0.3),
                 panel_size + 0.45),
        gridspec_kw={"width_ratios": [1] * n_panels + [legend_width]})
    axes = np.atleast_1d(axes).ravel()

    for ax, (ds, ds_name) in zip(axes, datasets.items()):
        df_ds = spread[spread["Dataset"] == ds].set_index("Method")
        for m in methods:
            if m not in df_ds.index:
                continue
            r = df_ds.loc[m]
            x, y = r["Replicates"], r["Cross"]
            if not (np.isfinite(x) and np.isfinite(y)):
                continue
            xerr = [[max(x - r["Replicates_lo"], 0)], [max(r["Replicates_hi"] - x, 0)]]
            yerr = [[max(y - r["Cross_lo"], 0)], [max(r["Cross_hi"] - y, 0)]]
            c = method_color(m)
            marker, face = _state_retention_marker(m)
            ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="none", ecolor=c,
                        elinewidth=0.7, capsize=0, alpha=0.9, zorder=3)
            ax.scatter(x, y, marker=marker, s=12, facecolor=face, edgecolor=c,
                       linewidth=0.8, zorder=4)
        ax.plot([lo, hi], [lo, hi], color="#999999", linestyle="--", linewidth=0.6, zorder=1)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(ds_name, fontsize=AXIS_FONTSIZE, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.tick_params(axis="both", labelsize=TICK_FONTSIZE)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    for ax in axes[1:n_panels]:
        ax.tick_params(axis="y", labelleft=False)

    axes[0].set_ylabel(f"Cross-sample {metric_display_name}\n(between-condition)",
                       fontsize=AXIS_FONTSIZE)

    leg_ax = axes[n_panels]
    leg_ax.axis("off")
    handles = _state_retention_method_handles(methods) + [
        mlines.Line2D([], [], color="#999999", linestyle="--", linewidth=0.6,
                      label="Cross-sample = replicates")]
    leg_ax.legend(handles=handles, title="Model", loc="center left", fontsize=LEGEND_FONTSIZE,
                  title_fontsize=LEGEND_TITLE_FONTSIZE, frameon=True, edgecolor="#cccccc")

    if note is None:
        def span(col, ds):
            n = spread.loc[spread["Dataset"] == ds, f"{col}_n"]
            n = n[n > 0]
            if n.empty:
                return "0"
            return f"{n.min()}" if n.min() == n.max() else f"{n.min()}-{n.max()}"
        pct = f"{100 * level:g}%"
        note = (f"Point = mean over the pairs; crosshair = central {pct} of the per-pair values "
                f"({100 * (1 - level) / 2:g}-{100 * (1 + level) / 2:g} percentiles). "
                "Pairs per model, replicates / cross-sample: "
                # Non-breaking spaces keep a dataset's counts on one line of
                # the wrapped footnote
                + "; ".join(f"{name} {span('Replicates', ds)} / {span('Cross', ds)}"
                            for ds, name in datasets.items()))
    if title is None:
        title = f"Replicate vs. cross-sample agreement ({metric_display_name})"
    fig.suptitle(title, y=0.99, va="top", **TITLE_STYLE)
    _footer_layout(fig, f"Replicate {metric_display_name} (within-condition)", note)

    if path:
        save_fig(fig, path, tight=False, bar_width=False)
    return fig, axes, spread


STATE_RETENTION_METHODS = [
    CHROMHMM_DEFAULT, JOINT_CHROMHMM,
    KMEANS_HOMER, JOINT_KMEANS_HOMER,
    KMEANS_MACS2, JOINT_KMEANS_MACS2,
    KMEANS_OMNI, JOINT_KMEANS_OMNI,
]

STATE_RETENTION_INTERVAL_NOTES = {
    "bootstrap": "95% percentile intervals, bootstrap over biological conditions; "
                 "within and between from the same resamples",
    "jackknife": "95% t intervals, leave-one-condition-out jackknife; "
                 "within and between from the same resamples",
    "aggregated": "Mean over datasets; 95% normal intervals from the per-dataset "
                  "paired resampling standard errors",
}


def _state_retention_marker(method):
    """(marker, facecolor) of a method: filled circle individual, open square joint."""
    c = method_color(method)
    return ("s", "white") if is_joint(method) else ("o", c)


def _state_retention_method_handles(methods):
    handles = []
    for m in methods:
        marker, face = _state_retention_marker(m)
        handles.append(mlines.Line2D([], [], color=method_color(m), marker=marker,
                                     markerfacecolor=face, markeredgecolor=method_color(m),
                                     markeredgewidth=0.8, markersize=4, linewidth=0.7,
                                     label=display_name(m)))
    return handles


def _wrap_note(note, width, fontsize=ANNOTATION_FONTSIZE):
    """(*note* wrapped to lines *width* inches long, its height in inches).

    A footnote of a print-size figure is longer than the figure is wide; an
    average glyph is about half the font size wide.
    """
    if not note:
        return "", 0.0
    text = textwrap.fill(note, max(20, int(width * 72 / (0.55 * fontsize))))
    return text, (text.count("\n") + 1) * fontsize * 1.3 / 72


def _footer_layout(fig, xlabel, note, handles=(), top=0.15, w_pad=0.6, h_pad=1.5, ncol=None):
    """Lay out the panels of *fig* over a footer: the figure-wide *xlabel*,
    then the legend *handles*, if any, in *ncol* columns (one row by
    default), then the wrapped *note*.

    The figure grows by the height of the footer, and every margin is fixed
    in inches, so the footer and title keep their print size whatever the
    panels; tight_layout() leaves the suptitle and supxlabel out, hence the
    explicit rect.
    """
    fig_w, panels_h = fig.get_size_inches()
    text, note_h = _wrap_note(note, fig_w)
    leg, legend_h = None, 0.0
    if handles:
        leg = fig.legend(handles=handles, loc="lower center", ncol=ncol or len(handles),
                         fontsize=LEGEND_FONTSIZE, frameon=False, borderaxespad=0,
                         columnspacing=1.5)
        legend_h = leg.get_window_extent(fig.canvas.get_renderer()).height / fig.dpi
    label_h = AXIS_FONTSIZE * 1.6 / 72
    fig_h = panels_h + note_h + legend_h + label_h + 0.04
    fig.set_figheight(fig_h)
    y = 0.02
    if text:
        fig.text(0.5, y / fig_h, text, ha="center", va="bottom",
                 fontsize=ANNOTATION_FONTSIZE, color="#555555")
        y += note_h
    if leg is not None:
        leg.set_bbox_to_anchor((0.5, y / fig_h), transform=fig.transFigure)
        y += legend_h + 0.02
    fig.supxlabel(xlabel, fontsize=AXIS_FONTSIZE, y=y / fig_h, va="bottom")
    fig.tight_layout(rect=(0, (y + label_h) / fig_h, 1, 1 - top / fig_h),
                     w_pad=w_pad, h_pad=h_pad)


def _state_retention_note(summary, note):
    if note is not None:
        return note
    scheme = summary["Scheme"].iloc[0] if "Scheme" in summary.columns and len(summary) else None
    return STATE_RETENTION_INTERVAL_NOTES.get(scheme, "")


def plot_state_retention_scatter(summary, path=None, title=None, methods=None,
                                 families=None, note=None, panel_size=1.6, one_row=False):
    """Within- vs between-condition state retention with paired 2D intervals.

    One panel per state family, the model legend in the slot after the last
    one - a single row up to three families, two rows of panel_size squares
    beyond, as seven panels in a row would be under an inch each at
    FULL_WIDTH - and the key to the two sides of the diagonal in a row under
    the panels. *one_row* puts every family in a single row of panel_size
    squares instead, the model legend joining the key under them; that
    figure is not capped at FULL_WIDTH, so it is wider than the page and its
    text shrinks below the print sizes when it is scaled to fit. Every
    method is a point at
    (P_within(A|A), P_between(A|A)) with crosshair intervals from
    analyze.summarize_state_retention() (or its cross-dataset aggregate).
    On the diagonal a state is kept between conditions as often as between
    replicates (no condition specificity); the further below it, the more
    condition specific the state is relative to its reproducibility, and the
    further right, the more reproducible.
    """
    if methods is None:
        methods = STATE_RETENTION_METHODS
    methods = [m for m in methods if (summary["Method"] == m).any()]
    if families is None:
        families = [f for f in STATE_FAMILY_ORDER
                    if f != "Unknown" and (summary["Family"] == f).any()]

    # Square panels, the slot after the last one holds the model legend; the
    # footer under the panels is added by _footer_layout()
    n_slots = len(families) + (0 if one_row else 1)
    n_cols = n_slots if one_row or n_slots <= 4 else -(-n_slots // 2)
    n_rows = -(-n_slots // n_cols)
    width = panel_size * n_cols + 0.35
    fig, axes = plt.subplots(
        n_rows, n_cols, squeeze=False,
        figsize=(width if one_row else fig_width(width), (panel_size + 0.35) * n_rows))
    axes = axes.ravel()

    for ax, f in zip(axes, families):
        df_f = summary[summary["Family"] == f].set_index("Method")
        vals = []
        for m in methods:
            if m not in df_f.index:
                continue
            r = df_f.loc[m]
            x, y = r["Within"], r["Between"]
            if not (np.isfinite(x) and np.isfinite(y)):
                continue
            xerr = [[max(x - r["Within_lo"], 0)], [max(r["Within_hi"] - x, 0)]] \
                if np.isfinite(r["Within_lo"]) else None
            yerr = [[max(y - r["Between_lo"], 0)], [max(r["Between_hi"] - y, 0)]] \
                if np.isfinite(r["Between_lo"]) else None
            c = method_color(m)
            marker, face = _state_retention_marker(m)
            ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="none", ecolor=c,
                        elinewidth=0.7, capsize=0, alpha=0.9, zorder=3)
            ax.scatter(x, y, marker=marker, s=12, facecolor=face, edgecolor=c,
                       linewidth=0.8, zorder=4)
            vals += [x, y]
            vals += [v for v in (r["Within_lo"], r["Within_hi"],
                                 r["Between_lo"], r["Between_hi"]) if np.isfinite(v)]
        if vals:
            lo, hi = min(vals), max(vals)
            pad = max(0.04 * (hi - lo), 0.01)
            lo, hi = max(lo - pad, 0.0), min(hi + pad, 1.0)
        else:
            lo, hi = 0.0, 1.0
        # Shade the region above the diagonal (between > within)
        ax.fill_between([lo, hi], [lo, hi], hi, color="lightgrey", alpha=0.3,
                        linewidth=0, zorder=0)
        ax.plot([lo, hi], [lo, hi], color="#999999", linestyle="--", linewidth=0.6, zorder=1)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f, fontsize=AXIS_FONTSIZE, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.tick_params(axis="both", labelsize=TICK_FONTSIZE)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))

    for ax in axes[::n_cols]:
        ax.set_ylabel("Between-condition\nretention", fontsize=AXIS_FONTSIZE)

    for ax in axes[len(families):]:
        ax.axis("off")
    if not one_row:
        axes[len(families)].legend(handles=_state_retention_method_handles(methods), title="Model",
                                   loc="center left", fontsize=LEGEND_FONTSIZE,
                                   title_fontsize=LEGEND_TITLE_FONTSIZE, frameon=True,
                                   edgecolor="#cccccc")
    # Sides of the diagonal: shaded above, plain below
    diagonal_handles = [
        Patch(facecolor="lightgrey", alpha=0.3, edgecolor="none",
              label="Above: between-condition higher"),
        mlines.Line2D([], [], color="#999999", linestyle="--", linewidth=0.6,
                      label="Between = within"),
        Patch(facecolor="white", edgecolor="#cccccc", linewidth=0.5,
              label="Below: within-condition higher")]

    if title is None:
        title = "Within- vs. between-condition chromatin state retention"
    fig.suptitle(title, y=0.99, va="top", **TITLE_STYLE)
    # note="" leaves the footnote out
    if one_row:
        # The models, then the diagonal key, under the panels
        handles = _state_retention_method_handles(methods) + diagonal_handles
        _footer_layout(fig, "Within-condition retention", _state_retention_note(summary, note),
                       handles=handles, ncol=-(-len(handles) // 2))
    else:
        _footer_layout(fig, "Within-condition retention", _state_retention_note(summary, note),
                       handles=diagonal_handles)

    if path:
        save_fig(fig, path, tight=False, bar_width=False)
    return fig, axes
