#!/usr/bin/env python3
# Per-segmentation analysis: report, segment lengths, emissions, enrichment.
# Also provides shared IO and plotting helpers imported by other scripts.

import csv
import glob
import gzip
import os
import re
import sys
import time
from bisect import bisect_left
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import seaborn as sns

sys.path.insert(0, os.path.dirname(__file__))
import utils
from utils import (save_fig, fig_width, TITLE_STYLE, AXIS_FONTSIZE,
                   TICK_FONTSIZE, LEGEND_FONTSIZE, LEGEND_TITLE_FONTSIZE,
                   LABEL_FONTSIZE, ANNOTATION_FONTSIZE, HALF_WIDTH)

utils.set_style()


def expand_globs(paths):
    out = []
    for p in paths:
        if any(c in p for c in "*?[]"):
            out.extend(sorted(glob.glob(p)))
        else:
            out.append(p)
    return out


def open_text(path):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)


def _get_skiprows(path):
    """Count 'track' or 'browser' lines at the beginning of a BED file."""
    skip = 0
    try:
        with open_text(path) as f:
            for line in f:
                if line.startswith(("track", "browser")):
                    skip += 1
                else:
                    break
    except Exception:
        pass
    return skip


def load_bed(path):
    """Load a BED file as a list of (chrom, start, end, name) tuples."""
    df = pd.read_csv(
        path,
        sep="\t",
        comment="#",
        header=None,
        skiprows=_get_skiprows(path),
        engine="c",
        on_bad_lines="skip",
        low_memory=False
    )
    subset = [c for c in [0, 1, 2] if c in df.columns]
    if subset:
        df = df.dropna(subset=subset)
    df = df.iloc[:, :4]
    for col in range(4):
        if col not in df.columns:
            df[col] = "." if col == 3 else 0
    df[0] = df[0].astype(str)
    df[1] = pd.to_numeric(df[1], errors="coerce").fillna(0).astype(int)
    df[2] = pd.to_numeric(df[2], errors="coerce").fillna(0).astype(int)
    df[3] = df[3].fillna(".").astype(str)
    return df[[0, 1, 2, 3]].to_records(index=False).tolist()


def _load_seg_full(path):
    """Load a BED file as (chrom, start, end, name, color) 5-tuples."""
    df = pd.read_csv(
        path,
        sep="\t",
        comment="#",
        header=None,
        skiprows=_get_skiprows(path),
        engine="c",
        on_bad_lines="skip",
        low_memory=False
    )
    subset = [c for c in [0, 1, 2] if c in df.columns]
    if subset:
        df = df.dropna(subset=subset)
    # ChromHMM dense bed has at least 9 columns.
    for col in [0, 1, 2, 3, 8]:
        if col not in df.columns:
            if col == 0: df[col] = "chrUnk"
            elif col in (1, 2): df[col] = 0
            elif col == 3: df[col] = "."
            elif col == 8: df[col] = "0,0,0"
    df[0] = df[0].astype(str)
    df[1] = pd.to_numeric(df[1], errors="coerce").fillna(0).astype(int)
    df[2] = pd.to_numeric(df[2], errors="coerce").fillna(0).astype(int)
    df[3] = df[3].fillna(".").astype(str)
    df[8] = df[8].fillna("0,0,0").astype(str)
    return df[[0, 1, 2, 3, 8]].to_records(index=False).tolist()


def load_bed_df(path, sample=None):
    """Load a ChromHMM BED file into a chrom/start/end/state/length/rgb DataFrame."""
    df = pd.read_csv(
        path,
        sep="\t",
        comment="#",
        header=None,
        skiprows=_get_skiprows(path),
        engine="c",
        on_bad_lines="skip",
        low_memory=False
    )
    for col in [0, 1, 2, 3]:
        if col not in df.columns:
            df[col] = "." if col in (0, 3) else 0
    df = df.dropna(subset=[0, 1, 2, 3])

    res = pd.DataFrame()
    res["chrom"] = df[0].astype(str)
    res["start"] = pd.to_numeric(df[1], errors="coerce").fillna(0).astype(np.int64)
    res["end"] = pd.to_numeric(df[2], errors="coerce").fillna(0).astype(np.int64)
    res["state"] = df[3].astype(str)
    res["length"] = (res["end"] - res["start"]).astype(np.int64)

    rgb_col = 8
    if rgb_col not in df.columns:
        res["rgb"] = "128,128,128"
    else:
        res["rgb"] = df[8].fillna("128,128,128").astype(str)

    if sample is not None:
        res["sample"] = sample
    return res


def load_binary(path):
    chrom = "chrUnknown"
    marks = []
    try:
        with open_text(path) as f:
            line1 = f.readline()
            if not line1:
                return chrom, marks, np.array([], dtype=np.int8)
            head = line1.rstrip("\n").split("\t")
            chrom = head[1] if len(head) > 1 else "chrUnknown"

            line2 = f.readline()
            if not line2:
                return chrom, marks, np.array([], dtype=np.int8)
            marks = line2.rstrip("\n").split("\t")

            try:
                df = pd.read_csv(f, sep="\t", header=None, dtype=np.int8)
                return chrom, marks, df.values
            except pd.errors.EmptyDataError:
                return chrom, marks, np.array([], dtype=np.int8)
    except (EOFError, gzip.BadGzipFile) as e:
        print(f"Warning: Corrupted gzip file {path}: {e}. Data might be incomplete.", file=sys.stderr)
    return chrom, marks, np.array([], dtype=np.int8)


def rgb_str_to_hex(rgb):
    """Convert BED itemRgb '255,128,0' to matplotlib hex '#FF8000'."""
    try:
        r, g, b = (int(x) for x in rgb.split(","))
        return f"#{r:02X}{g:02X}{b:02X}"
    except Exception:
        return "#888888"


def _natural_sort_key(s):
    """Sort key for natural ordering: 'E1' < 'E2' < 'E10', 'Tss' < 'Tx'."""
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', s)]


_FAMILIES = {
    "Tss": utils.is_promoter_core,
    "Enh": utils.is_distal_enhancer,
    "Tx": utils.is_tx,
    "Active": utils.is_active_open,
    "Quies": utils.is_background,
}


def load_gtf_gene_ids(gtf_path):
    """Every gene ID of a GENCODE GTF, with and without its version, and every
    gene name: what load_gene_coords() can match an RNA-seq gene against."""
    ids = set()
    with open_text(gtf_path) as f:
        for line in f:
            if line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 9 or cols[2] != "gene":
                continue
            for attr in cols[8].split(";"):
                attr = attr.strip()
                if attr.startswith("gene_id") or attr.startswith("gene_name"):
                    value = attr.split('"')[1] if '"' in attr else attr.split()[-1]
                    ids.add(value)
                    ids.add(value.split(".")[0])
    return ids


def load_gene_tpms(rnaseq_path, top_n=12000, known_ids=None):
    """Parse ENCODE RNA-seq quantification TSV; return {gene ID: TPM} and top expressed gene ID set.

    known_ids (load_gtf_gene_ids()) restricts the ranking to genes the GTF has:
    spike-ins (gSpikein_ERCC-*) and IDs retired from the annotation would
    otherwise take places among the top_n without ever getting a TSS.
    """
    raw_tpms = {}
    with open(rnaseq_path) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            try:
                tpm = float(row["TPM"])
                gene_id = row["gene_id"].strip()
                raw_tpms[gene_id] = tpm
            except (ValueError, KeyError):
                continue

    # Rank genes descending by TPM
    sorted_genes = sorted(
        [(gid, tpm) for gid, tpm in raw_tpms.items()
         if tpm > 0 and (known_ids is None or gid in known_ids
                         or gid.split(".")[0] in known_ids)],
        key=lambda x: x[1],
        reverse=True
    )
    if top_n is not None:
        selected_genes = sorted_genes[:top_n]
    else:
        selected_genes = sorted_genes

    top_expressed_ids = set()
    for gid, _ in selected_genes:
        top_expressed_ids.add(gid)
        if "." in gid:
            top_expressed_ids.add(gid.split(".")[0])

    tpms = {}
    for gid, tpm in raw_tpms.items():
        tpms[gid] = tpm
        if "." in gid:
            base_gid = gid.split(".")[0]
            if base_gid not in tpms or tpm > tpms[base_gid]:
                tpms[base_gid] = tpm

    return tpms, top_expressed_ids


def load_gene_coords(gtf_path, gene_tpms, top_expressed_ids=None, exp_thresh=1.0, nonexp_thresh=0.1):
    """Parse GENCODE GTF for expressed and non-expressed gene bodies and TSS regions."""
    exp_bodies, exp_tss = [], []
    nonexp_bodies, nonexp_tss = [], []
    try:
        with open_text(gtf_path) as f:
            for line in f:
                if line.startswith("#"):
                    continue
                cols = line.rstrip("\n").split("\t")
                if len(cols) < 9 or cols[2] != "gene":
                    continue
                attrs = cols[8]
                gene_id = None
                gene_name = None
                for attr in attrs.split(";"):
                    attr = attr.strip()
                    if attr.startswith("gene_id"):
                        gene_id = attr.split('"')[1] if '"' in attr else attr.split()[-1]
                    elif attr.startswith("gene_name"):
                        gene_name = attr.split('"')[1] if '"' in attr else attr.split()[-1]

                tpm = 0.0
                if gene_id in gene_tpms:
                    tpm = gene_tpms[gene_id]
                elif gene_name in gene_tpms:
                    tpm = gene_tpms[gene_name]
                elif gene_id and "." in gene_id and gene_id.split(".")[0] in gene_tpms:
                    tpm = gene_tpms[gene_id.split(".")[0]]

                label = gene_name or gene_id
                chrom = cols[0]
                start = int(cols[3]) - 1
                end = int(cols[4])
                strand = cols[6]
                tss = start if strand == "+" else end - 1

                if top_expressed_ids is not None:
                    is_exp = (
                        (gene_id and gene_id in top_expressed_ids) or
                        (gene_id and "." in gene_id and gene_id.split(".")[0] in top_expressed_ids) or
                        (gene_name and gene_name in top_expressed_ids)
                    )
                else:
                    is_exp = (tpm >= exp_thresh)

                if is_exp:
                    exp_bodies.append((chrom, start, end, label))
                    exp_tss.append((chrom, tss, tss + 1, label))
                elif tpm <= nonexp_thresh:
                    nonexp_bodies.append((chrom, start, end, label))
                    nonexp_tss.append((chrom, tss, tss + 1, label))
    except (EOFError, gzip.BadGzipFile) as e:
        print(f"Warning: Corrupted gzip file {gtf_path}: {e}. Data might be incomplete.", file=sys.stderr)
    return exp_bodies, exp_tss, nonexp_bodies, nonexp_tss


def make_expressed_annotations(rnaseq_path, gtf_path, top_expressed=12000, nonexp_thresh=0.1):
    """Build expressed and non-expressed gene body/TSS BED annotations."""
    gene_tpms, top_exp_ids = load_gene_tpms(rnaseq_path, top_n=top_expressed,
                                            known_ids=load_gtf_gene_ids(gtf_path))
    exp_b, exp_t, nonexp_b, nonexp_t = load_gene_coords(
        gtf_path, gene_tpms, top_expressed_ids=top_exp_ids, nonexp_thresh=nonexp_thresh
    )

    exp_t2k = utils.extend_bed(exp_t, utils.TSS_WINDOW)
    nonexp_t2k = utils.extend_bed(nonexp_t, utils.TSS_WINDOW)

    print(f"  RNA-seq: top {top_expressed} expressed genes selected", file=sys.stderr)
    print(f"  GTF: {len(exp_b)} exp bodies, {len(nonexp_b)} non-exp bodies", file=sys.stderr)

    result = []
    if exp_b: result.append(("ExpressedGeneBodies", exp_b))
    if exp_t: result.append(("ExpressedTSS", exp_t))
    if exp_t2k: result.append(("ExpressedTSS2kb", exp_t2k))
    if nonexp_b: result.append(("NonExpressedGeneBodies", nonexp_b))
    if nonexp_t: result.append(("NonExpressedTSS", nonexp_t))
    if nonexp_t2k: result.append(("NonExpressedTSS2kb", nonexp_t2k))
    return result


def segments_to_codes(segs, bin_size, code_of):
    """{chrom: int32 array with one state code per bin, -1 where no segment}.

    A segment covers bins s // bin_size .. e // bin_size - 1; code_of maps a
    state name to its code, or to -1 to leave the segment out.
    """
    by_chrom = defaultdict(list)
    for row in segs:
        chrom, s, e, state = row[:4]
        code = code_of(state)
        if code >= 0 and e // bin_size > s // bin_size:
            by_chrom[chrom].append((s // bin_size, e // bin_size, code))
    out = {}
    for chrom, rows in by_chrom.items():
        a = np.array(rows, dtype=np.int64)
        lengths = a[:, 1] - a[:, 0]
        offsets = np.repeat(a[:, 0] - (np.cumsum(lengths) - lengths), lengths)
        codes = np.full(int(a[:, 1].max()), -1, dtype=np.int32)
        codes[np.arange(int(lengths.sum())) + offsets] = np.repeat(a[:, 2], lengths)
        out[chrom] = codes
    return out


def build_transition_matrix(segs, bin_size, mapping=None):
    """Build empirical transition count matrix at bin resolution."""
    names = {row[3] for row in segs}
    mapped = {s: mapping.get(s, s) if mapping else s for s in names}
    all_states = sorted(set(mapped.values()), key=_natural_sort_key)
    state_idx = {s: i for i, s in enumerate(all_states)}
    code = {s: state_idx[m] for s, m in mapped.items()}
    n = len(all_states)
    counts = np.zeros(n * n, dtype=np.float64)
    state_bp = np.zeros(n, dtype=np.float64)

    for codes in segments_to_codes(segs, bin_size, lambda s: code.get(s, -1)).values():
        state_bp += np.bincount(codes[codes >= 0], minlength=n) * bin_size
        prev, cur = codes[:-1], codes[1:]
        both = (prev >= 0) & (cur >= 0)
        counts += np.bincount(prev[both] * n + cur[both], minlength=n * n)

    return all_states, counts.reshape(n, n), state_bp


def transition_entropy(states, counts, state_bp):
    """Return (total_entropy, per_state_entropy, transition_probs, stationary_dist)."""
    n = len(states)
    row_sums = counts.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    A = counts / row_sums
    H = np.zeros(n)
    for i in range(n):
        for j in range(n):
            if A[i, j] > 0:
                H[i] -= A[i, j] * np.log2(A[i, j])
    total_bp = state_bp.sum()
    pi = state_bp / total_bp if total_bp > 0 else np.ones(n) / n
    return np.dot(pi, H), H, A, pi


def state_composition(segs):
    """Genome share and segment lengths of every state of one segmentation.

    [{State, Fraction, MeanLength, MedianLength}, ...] over the named segments
    of *segs*, a load_bed() result; *Fraction* is of the covered genome, not of
    its full length, so it sums to 1 whatever the segmentation leaves out.
    """
    lengths_by_state = defaultdict(list)
    for row in segs:
        name = row[3]
        if not name or name == ".":
            continue
        lengths_by_state[name].append(row[2] - row[1])
    total = sum(sum(ls) for ls in lengths_by_state.values())
    return [{"State": state,
             "Fraction": sum(ls) / total if total > 0 else 0,
             "MeanLength": np.mean(ls),
             "MedianLength": np.median(ls)}
            for state, ls in lengths_by_state.items()]


def segmentation_stats(segs, bin_size):
    """Composition, transition entropy and state colors of one segmentation.

    *segs* is a load_bed() result. Returns

      {"n_segments": int,
       "composition": [{State, Fraction, MeanLength, MedianLength}, ...],
       "entropy":     bits,
       "colors":      {state: "#RRGGBB"}}

    Lighter than run_analyze()'s on-disk report, which the notebooks tabulate
    over hundreds of segmentations.
    """
    composition = state_composition(segs)

    segs4 = [(r[0], r[1], r[2], r[3]) for r in segs]
    states, counts, state_bp = build_transition_matrix(segs4, bin_size)
    entropy = transition_entropy(states, counts, state_bp)[0] if states else 0

    colors = {row[3]: rgb_str_to_hex(row[4] if len(row) > 4 else "0,0,0") for row in segs}
    return {"n_segments": len(segs), "composition": composition,
            "entropy": entropy, "colors": colors}


def save_transition_entropy(segs, bin_size, outdir):
    """Compute and save transition entropy + matrix for a single segmentation."""
    edir = os.path.join(outdir, "entropy")
    os.makedirs(edir, exist_ok=True)

    states, counts, state_bp = build_transition_matrix(segs, bin_size)
    if not states:
        return
    total_H, H, A, pi = transition_entropy(states, counts, state_bp)

    detail = os.path.join(edir, "transition_entropy.tsv")
    with open(detail, "w") as f:
        f.write("state\tstationary_prob\tentropy\tself_transition_prob\n")
        for i, s in enumerate(states):
            f.write(f"{s}\t{pi[i]:.6f}\t{H[i]:.4f}\t{A[i, i]:.6f}\n")

    pd.DataFrame(A, index=states, columns=states).to_csv(
        os.path.join(edir, "transition_matrix.tsv"),
        sep="\t", float_format="%.6f")

    label = os.path.basename(outdir)
    # A cell stays wide enough for its 2-decimal annotation at print size
    fig, ax = plt.subplots(figsize=(fig_width(max(3, len(states) * 0.3)),
                                    max(2.5, len(states) * 0.25)))
    sns.heatmap(A, xticklabels=states, yticklabels=states,
                cmap="Blues", vmin=0, vmax=1, ax=ax,
                linewidths=0.3, annot=True, fmt=".2f",
                annot_kws={"fontsize": ANNOTATION_FONTSIZE})
    ax.set_title(f"Transition matrix — {label}\n"
                 f"(total entropy = {total_H:.4f})", **TITLE_STYLE)
    ax.set_xlabel("To state", fontsize=AXIS_FONTSIZE)
    ax.set_ylabel("From state", fontsize=AXIS_FONTSIZE)
    ax.tick_params(axis="x", labelsize=TICK_FONTSIZE)
    ax.tick_params(axis="y", labelsize=TICK_FONTSIZE)
    save_fig(fig, os.path.join(edir, "transition_matrix.pdf"),
             bbox_inches=None)


def merge_intervals(intervals):
    if not intervals:
        return []
    intervals.sort()
    merged = [list(intervals[0])]
    for curr in intervals[1:]:
        prev = merged[-1]
        if curr[0] <= prev[1]:
            prev[1] = max(prev[1], curr[1])
        else:
            merged.append(list(curr))
    return merged


def _consistency_depth_bins(starts, ends, states, samples, n_samples, n_states,
                            bin_size, window):
    """Per-(state, depth) bin counts of one chromosome, as an (n_states, M + 1) array.

    *states* is the state index of each segment and *samples* its segmentation.
    Positions are shifted by a per-state offset so one sort sweeps every state.
    """
    span = int(ends.max()) + window + 1
    if window > 0:
        # Merge each segmentation's expanded segments, so it counts once per bin
        offset = (states * n_samples + samples) * span
        s = np.maximum(starts - window, 0) + offset
        e = ends + window + offset
        order = np.argsort(s, kind="stable")
        s, e = s[order], np.maximum.accumulate(e[order])
        first = np.flatnonzero(np.r_[True, s[1:] > e[:-1]])
        last = np.r_[first[1:] - 1, len(s) - 1]
        states = states[order][first]
        starts = s[first] - offset[order][first]
        ends = e[last] - offset[order][first]

    # Ends sort before starts at the same position, as in (pos, delta) order
    offset = states * span
    keys = np.concatenate([(starts + offset) * 2 + 1, (ends + offset) * 2])
    order = np.argsort(keys, kind="stable")
    keys = keys[order] // 2
    depth = np.cumsum(np.where(order < len(starts), 1, -1))[:-1]
    bins = np.diff(keys) // bin_size
    state = np.concatenate([states, states])[order][:-1]
    covered = depth > 0
    flat = state[covered] * (n_samples + 1) + depth[covered]
    counts = np.bincount(flat, weights=bins[covered],
                         minlength=n_states * (n_samples + 1))
    return counts.reshape(n_states, n_samples + 1)


def compute_state_consistency(segs_list, bin_size=200, window=0, show_progress=False):
    """Compute depth of state coverage (cumulative <= N) across multiple segmentations.

    A bin counts as covered by state Y when some state Y lies within *window*
    distance of it. Returns {state: {depth: cumulative bins}}, depth 1..len(segs_list).
    """
    M = len(segs_list)
    columns = [list(zip(*segs))[:4] for segs in segs_list if segs]
    if not columns:
        return {}
    samples = np.repeat(np.arange(M), [len(segs) for segs in segs_list])
    chroms, starts, ends, states = (
        np.concatenate([np.asarray(c[k], dtype=dtype) for c in columns])
        for k, dtype in enumerate((object, np.int64, np.int64, object)))
    del columns
    chrom_codes, chrom_names = pd.factorize(chroms, sort=True)
    state_codes, state_names = pd.factorize(states)
    del chroms, states

    started = time.perf_counter()
    if show_progress:
        print(f"  consistency (w={window}) over {len(chrom_names)} chromosomes"
              " ... ", end="", flush=True)
    counts = np.zeros((len(state_names), M + 1))
    by_chrom = np.argsort(chrom_codes, kind="stable")
    bounds = np.searchsorted(chrom_codes[by_chrom], np.arange(len(chrom_names) + 1))
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        idx = by_chrom[lo:hi]
        counts += _consistency_depth_bins(
            starts[idx], ends[idx], state_codes[idx], samples[idx], M,
            len(state_names), bin_size, window)
    if show_progress:
        print(f"{time.perf_counter() - started:.1f}s", flush=True)

    # Cumulative counts: supported by <= N segmentations
    cumulative = np.cumsum(np.rint(counts[:, 1:]).astype(np.int64), axis=1)
    return {state: {d: int(cumulative[i, d - 1]) for d in range(1, M + 1)}
            for i, state in enumerate(state_names)}


def plot_state_consistency(state_depth_counts, title, out_path, colors=None):
    """Cumulative plot: % of state coverage supported by <= N segmentations."""
    if not state_depth_counts:
        return

    M = max(max(d.keys()) for d in state_depth_counts.values())
    states = sorted(state_depth_counts.keys(), key=_natural_sort_key)

    fig = plt.figure(figsize=(4.2, 2.6))
    for state in states:
        depths = state_depth_counts[state]
        total_bins = depths[M]
        if total_bins == 0:
            continue

        x = np.arange(1, M + 1)
        y = [depths[n] / total_bins * 100 for n in x]

        color = colors.get(state) if colors else None
        if isinstance(color, str) and "," in color:
            color = rgb_str_to_hex(color)

        # White or quiescent states would be invisible
        if isinstance(color, str):
            c_upper = color.upper()
            if c_upper in ["#FFFFFF", "#FFF", "WHITE"] or "QUIES" in state.upper():
                color = "black"

        plt.plot(x, y, label=state, marker='.', markersize=1.5, color=color, alpha=0.8)

    plt.title(f"State consistency ({title})", **TITLE_STYLE)
    plt.xlabel("Supported by <= N segmentations", fontsize=AXIS_FONTSIZE)
    plt.ylabel("% of state coverage", fontsize=AXIS_FONTSIZE)
    plt.xticks(fontsize=TICK_FONTSIZE)
    plt.yticks(fontsize=TICK_FONTSIZE)
    # Packed lines: a legend of all the states then stays about as tall as the axes
    plt.legend(bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=LEGEND_FONTSIZE,
               labelspacing=0.3)
    plt.grid(True, alpha=0.3)
    save_fig(fig, out_path)


def compute_genome_size(state_depth_counts):
    """Estimate physical genome size G (in bins) across M segmentations.

    Calculates G = (1 / M) * sum_s sum_{n=1}^M (depths_s[M] - depths_s[n-1]),
    which is the exact average total number of bins per segmentation across all states.
    """
    if not state_depth_counts:
        return 0
    M = max(max(d.keys()) for d in state_depth_counts.values())
    if M == 0:
        return 0
    total_sample_bins = sum(
        depths[M] - depths.get(n - 1, 0)
        for depths in state_depth_counts.values()
        for n in range(1, M + 1)
    )
    return total_sample_bins / M


def compute_consistency_curve(state_depth_counts, exclude_quiescent=False, genome_size=None,
                             fractions=None):
    """Overall fraction of genome supported by >= N segmentations (or discrete fractions).

    Aggregates across all states (or excluding quiescent states) without split by states,
    normalized by the physical genome size G:
    For N in 1..M (or discrete percentages), fraction(N) = sum_s(depths_s[M] - depths_s[N-1]) / G.
    """
    if not state_depth_counts:
        return []
    M = max(max(d.keys()) for d in state_depth_counts.values())
    if genome_size is not None:
        G = genome_size
    else:
        G = compute_genome_size(state_depth_counts)
    if G == 0:
        return []
    if exclude_quiescent:
        state_depth_counts = {
            s: d for s, d in state_depth_counts.items()
            if not utils.is_quiescent(s)
        }
        if not state_depth_counts:
            return []
    curve = []
    if fractions is not None:
        for frac in fractions:
            pct = frac * 100.0 if frac <= 1.0 else frac
            label = f"{int(round(pct))}%"
            if pct == 0:
                n = 1
            elif pct == 100:
                n = M
            else:
                n = max(1, min(M, int(round(pct / 100.0 * M))))
            shared = sum(depths[M] - depths.get(n - 1, 0) for depths in state_depth_counts.values())
            curve.append((label, shared, shared / G))
    else:
        for n in range(1, M + 1):
            shared = sum(depths[M] - depths.get(n - 1, 0) for depths in state_depth_counts.values())
            curve.append((n, shared, shared / G))
    return curve


def compute_quiescent_consistency_curve(state_depth_counts, genome_size=None, fractions=None):
    """Fraction of Quiescent state among the shared genome coverage supported by >= N segmentations (or discrete fractions).

    For N in 1..M (or discrete percentages):
        shared_all = sum_{all s}(depths_s[M] - depths_s[N-1])
        shared_quies = sum_{quiescent s}(depths_s[M] - depths_s[N-1])
        fraction = shared_quies / shared_all if shared_all > 0 else 0.0
    """
    if not state_depth_counts:
        return []
    M = max(max(d.keys()) for d in state_depth_counts.values())
    if M == 0:
        return []
    curve = []
    if fractions is not None:
        for frac in fractions:
            pct = frac * 100.0 if frac <= 1.0 else frac
            label = f"{int(round(pct))}%"
            if pct == 0:
                n = 1
            elif pct == 100:
                n = M
            else:
                n = max(1, min(M, int(round(pct / 100.0 * M))))
            shared_all = sum(depths[M] - depths.get(n - 1, 0) for depths in state_depth_counts.values())
            shared_quies = sum(depths[M] - depths.get(n - 1, 0) for s, depths in state_depth_counts.items() if utils.is_quiescent(s))
            q_frac = shared_quies / shared_all if shared_all > 0 else 0.0
            curve.append((label, shared_quies, q_frac))
    else:
        for n in range(1, M + 1):
            shared_all = sum(depths[M] - depths.get(n - 1, 0) for depths in state_depth_counts.values())
            shared_quies = sum(depths[M] - depths.get(n - 1, 0) for s, depths in state_depth_counts.items() if utils.is_quiescent(s))
            q_frac = shared_quies / shared_all if shared_all > 0 else 0.0
            curve.append((n, shared_quies, q_frac))
    return curve


def plot_method_consistency(state_depth_counts, title, out_path, color=None, linestyle=None,
                            exclude_quiescent=False, quiescent_fraction=False, yscale="linear",
                            genome_size=None, fractions=None, xlabel=None, ylabel=None,
                            figsize=(HALF_WIDTH, 2.2)):
    """Plot consistency curve without split by states: fraction of genome supported by >= N epigenomes."""
    if not state_depth_counts:
        return
    if quiescent_fraction:
        curve = compute_quiescent_consistency_curve(state_depth_counts, genome_size=genome_size, fractions=fractions)
    else:
        curve = compute_consistency_curve(state_depth_counts, exclude_quiescent=exclude_quiescent,
                                        genome_size=genome_size, fractions=fractions)
    if not curve:
        return
    x = [n for n, _, _ in curve]
    y = [frac for _, _, frac in curve]

    if color is None:
        norm_k = utils.normalize_method(title) or title
        color = utils.method_color(norm_k)
    if linestyle is None:
        norm_k = utils.normalize_method(title) or title
        linestyle = utils.method_linestyle(norm_k)

    fig = plt.figure(figsize=figsize)
    is_discrete = len(x) > 0 and isinstance(x[0], str)
    plot_x = range(len(x)) if is_discrete else x
    plt.plot(plot_x, y, label=title, marker='.', markersize=3 if is_discrete else 1.5, color=color, linestyle=linestyle, alpha=0.9)
    if yscale == "log1p":
        plt.yscale("function", functions=(np.log1p, np.expm1))
    elif isinstance(yscale, (tuple, list)) and len(yscale) == 2:
        plt.yscale("function", functions=yscale)
    elif yscale and yscale != "linear":
        plt.yscale(yscale)
    plt.title(f"Method consistency ({title})", **TITLE_STYLE)
    default_xlabel = "Supported by >= % segmentations" if is_discrete else "Supported by >= N segmentations"
    plt.xlabel(xlabel or default_xlabel, fontsize=AXIS_FONTSIZE)
    default_ylabel = "Fraction of Quiescent state" if quiescent_fraction else "Fraction of genome"
    plt.ylabel(ylabel or default_ylabel, fontsize=AXIS_FONTSIZE)
    max_y = max(y) if y else 1.0
    if yscale not in ("log", "symlog"):
        plt.ylim(0, max(1.05, max_y * 1.05))
    if is_discrete:
        plt.xlim(0, len(x) - 1)
        plt.xticks(range(len(x)), x, fontsize=TICK_FONTSIZE)
    else:
        plt.xlim(1, max(x))
        plt.xticks(fontsize=TICK_FONTSIZE)
    plt.yticks(fontsize=TICK_FONTSIZE)
    plt.grid(True, alpha=0.3)
    save_fig(fig, out_path)


def plot_methods_consistency(methods_data, title, out_path, styles=None, exclude_quiescent=False,
                            quiescent_fraction=False, yscale="linear", genome_size=None,
                            fractions=None, xlabel=None, ylabel=None, figsize=(4.5, 2.3)):
    """Plot consistency curves for multiple methods on a single figure with project-wide styling.

    *methods_data*:
        - dict of {label: state_depth_counts}
        - or list of tuples: (label, state_depth_counts, [method_key])
        - or list of dicts: [{'title': ..., 'counts': ..., 'slug': ...}, ...]
        - or pd.DataFrame with ['N' or 'Percent', 'Fraction', 'Model'] columns
    *title*: figure title
    *out_path*: output file path
    *styles*: optional dict mapping label or method key to dict(color=..., linestyle=...)
    *exclude_quiescent*: whether to ignore quiescent states when computing curves from counts
    *quiescent_fraction*: whether to compute fraction of Quiescent state among shared coverage
    *yscale*: y-axis scale ('linear', 'log1p', 'log', 'symlog', or tuple of functions)
    *genome_size*: optional genome size G for normalization when computing from counts
    *fractions*: optional tuple of fractional thresholds for discrete x-axis
    *xlabel*: optional custom x-axis label
    *ylabel*: optional custom y-axis label
    *figsize*: figure size tuple in inches at print size (default: (4.5, 2.3),
        the legend outside on the right included)
    """
    if methods_data is None:
        return
    if isinstance(methods_data, (dict, list, tuple)) and len(methods_data) == 0:
        return
    if isinstance(methods_data, pd.DataFrame) and methods_data.empty:
        return

    curves = []
    if isinstance(methods_data, pd.DataFrame):
        x_col = "Percent" if "Percent" in methods_data.columns else ("N" if "N" in methods_data.columns else methods_data.columns[0])
        for model_name, group in methods_data.groupby("Model", sort=False):
            x = group[x_col].values
            y = group["Fraction"].values
            slug = group["Slug"].iloc[0] if "Slug" in group.columns else None
            curves.append((model_name, x, y, slug or model_name))
    elif isinstance(methods_data, dict):
        for label, counts in methods_data.items():
            if isinstance(counts, dict):
                if quiescent_fraction:
                    curve = compute_quiescent_consistency_curve(counts, genome_size=genome_size, fractions=fractions)
                else:
                    curve = compute_consistency_curve(counts, exclude_quiescent=exclude_quiescent, genome_size=genome_size, fractions=fractions)
            else:
                curve = counts
            if curve:
                x = [n for n, _, _ in curve]
                y = [frac for _, _, frac in curve]
                curves.append((label, x, y, label))
    elif isinstance(methods_data, (list, tuple)):
        for item in methods_data:
            if isinstance(item, dict):
                label = item.get("title") or item.get("label") or item.get("slug")
                counts = item.get("counts") or item.get("consistency")
                method_key = item.get("method") or item.get("slug") or label
            elif isinstance(item, (list, tuple)):
                label = item[0]
                counts = item[1]
                method_key = item[2] if len(item) > 2 else label
            else:
                continue
            if isinstance(counts, dict):
                if quiescent_fraction:
                    curve = compute_quiescent_consistency_curve(counts, genome_size=genome_size, fractions=fractions)
                else:
                    curve = compute_consistency_curve(counts, exclude_quiescent=exclude_quiescent, genome_size=genome_size, fractions=fractions)
            else:
                curve = counts
            if curve:
                x = [n for n, _, _ in curve]
                y = [frac for _, _, frac in curve]
                curves.append((label, x, y, method_key))

    if not curves:
        return

    fig = plt.figure(figsize=figsize)
    is_discrete = len(curves[0][1]) > 0 and isinstance(curves[0][1][0], str)
    if is_discrete:
        x_labels = list(dict.fromkeys(curves[0][1]))

    max_x = max((max(x) for _, x, _, _ in curves if len(x) > 0), default=1) if not is_discrete else len(x_labels) - 1
    max_y = max((max(y) for _, _, y, _ in curves if len(y) > 0), default=1.0)

    for label, x, y, m_key in curves:
        style = {}
        if styles:
            if label in styles:
                style = dict(styles[label])
            elif m_key in styles:
                style = dict(styles[m_key])
        if "color" not in style:
            norm_k = utils.normalize_method(m_key) or utils.normalize_method(label) or m_key
            style["color"] = utils.method_color(norm_k)
        if "linestyle" not in style:
            norm_k = utils.normalize_method(m_key) or utils.normalize_method(label) or m_key
            style["linestyle"] = utils.method_linestyle(norm_k)

        plot_x = range(len(x)) if is_discrete else x
        plt.plot(plot_x, y, label=label, marker='.', markersize=3 if is_discrete else 1.5, linewidth=1.0, alpha=0.9, **style)

    if yscale == "log1p":
        plt.yscale("function", functions=(np.log1p, np.expm1))
    elif isinstance(yscale, (tuple, list)) and len(yscale) == 2:
        plt.yscale("function", functions=yscale)
    elif yscale and yscale != "linear":
        plt.yscale(yscale)

    plt.title(title, **TITLE_STYLE)
    default_xlabel = "Supported by >= % segmentations" if is_discrete else "Supported by >= N segmentations"
    plt.xlabel(xlabel or default_xlabel, fontsize=AXIS_FONTSIZE)
    default_ylabel = "Fraction of Quiescent state" if quiescent_fraction else "Fraction of genome"
    plt.ylabel(ylabel or default_ylabel, fontsize=AXIS_FONTSIZE)
    if yscale not in ("log", "symlog"):
        plt.ylim(0, max(1.05, max_y * 1.05))
    if is_discrete:
        plt.xlim(0, len(x_labels) - 1)
        plt.xticks(range(len(x_labels)), x_labels, fontsize=TICK_FONTSIZE)
    else:
        plt.xlim(1, max_x)
        plt.xticks(fontsize=TICK_FONTSIZE)
    plt.yticks(fontsize=TICK_FONTSIZE)
    plt.legend(bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=LEGEND_FONTSIZE)
    plt.grid(True, alpha=0.3)
    save_fig(fig, out_path)


def compute_stacked_consistency(state_depth_counts,
                                fractions=(0.0, 0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.98, 1.0),
                                genome_size=None):
    """Compute state fractions table for support thresholds (0%, 2%, 5%, 10%, 25%, 50%, 75%, 90%, 95%, 98%, 100%).

    Returns a pd.DataFrame indexed by percentages (e.g. '0%', '2%', ..., '100%') with
    columns as sorted state names and values as fraction of physical genome size G
    supported by >= N(pct) segmentations.
    """
    if not state_depth_counts:
        return pd.DataFrame()
    M = max(max(d.keys()) for d in state_depth_counts.values())
    if genome_size is not None:
        G = genome_size
    else:
        G = compute_genome_size(state_depth_counts)
    if G == 0:
        return pd.DataFrame()

    states = sorted(state_depth_counts.keys(), key=_natural_sort_key)
    rows = []
    labels = []
    for frac in fractions:
        pct = frac * 100.0 if frac <= 1.0 else frac
        label = f"{int(round(pct))}%"
        labels.append(label)
        if pct == 0:
            n = 1
        elif pct == 100:
            n = M
        else:
            n = max(1, min(M, int(round(pct / 100.0 * M))))

        row = {}
        for state in states:
            depths = state_depth_counts[state]
            shared = depths.get(M, 0) - depths.get(n - 1, 0)
            row[state] = shared / G
        rows.append(row)

    return pd.DataFrame(rows, index=labels, columns=states)


def plot_stacked_consistency(state_depth_counts, title, out_path, colors=None,
                             fractions=(0.0, 0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.98, 1.0),
                             genome_size=None, xlabel=None, ylabel=None):
    """Stacked bar plot of state fractions shared by at least 0%, 2%, 5%, 10%, 25%, 50%, 75%, 90%, 95%, 98%, 100% segmentations."""
    if not state_depth_counts:
        return
    df = compute_stacked_consistency(state_depth_counts, fractions=fractions, genome_size=genome_size)
    if df.empty:
        return

    color_list = None
    if isinstance(colors, (list, tuple)):
        color_list = list(colors)
    else:
        import summary_plots
        sources = [colors] if isinstance(colors, dict) else []
        palette = summary_plots.state_palette(df.columns, *sources)
        color_list = [palette[s] for s in df.columns]

    utils.stacked_bar_plot(
        df,
        colors=color_list,
        figsize=(4.5, 3.0),
        width=0.6,
        rotation=0,
        title=f"Method consistency ({title})",
        xlabel=xlabel or "Supported by >= % segmentations",
        ylabel=ylabel or "Fraction of genome",
        legend_title="State",
        path=out_path
    )


def save_report(segs, outdir):
    """Save report.tsv with state-level statistics."""
    lengths = defaultdict(list)
    for row in segs:
        _, s, e, name = row[:4]
        lengths[name].append(e - s)
    states = sorted(lengths, key=_natural_sort_key)

    path = os.path.join(outdir, "report.tsv")
    with open(path, "w") as f:
        f.write("state\tn_segments\ttotal_bp\tmean_length\tmedian_length\n")
        for st in states:
            ll = lengths[st]
            f.write(f"{st}\t{len(ll)}\t{sum(ll)}\t{np.mean(ll):.1f}\t{np.median(ll):.1f}\n")
    print(f"  Report: {len(states)} states -> {path}", file=sys.stderr)


def plot_segment_lengths(segs, outdir):
    lengths = defaultdict(list)
    for row in segs:
        _, s, e, name = row[:4]
        lengths[name].append(e - s)
    states = sorted(lengths, key=_natural_sort_key)
    means = [np.mean(lengths[s]) for s in states]
    df = pd.DataFrame({"state": states, "mean_length": means})
    # One precomputed mean per state: no points.
    utils.bar_plot(df, x="state", y="mean_length", order=states, color="skyblue",
                   points=False, title="Average segment length per state",
                   xlabel="State", ylabel="Length (bp)",
                   path=os.path.join(outdir, "segment_length.pdf"))


MARKS_ORDER = ["H3K4me3", "H3K27ac", "H3K4me1", "H3K36me3", "H3K9me3", "H3K27me3"]


def _reorder_marks(marks, mat):
    """Reorder columns of *mat* to match MARKS_ORDER. Unknown marks are appended."""
    known = [m for m in MARKS_ORDER if m in marks]
    unknown = [m for m in marks if m not in MARKS_ORDER]
    new_order = known + unknown
    idx = [marks.index(m) for m in new_order]
    return new_order, mat[:, idx]


def compute_emissions(segs, inputs, bin_size):
    """State emission matrix; returns (states, marks, matrix)."""
    by_chrom, marks = {}, None
    for p in sorted(inputs):
        chrom, m, data = load_binary(p)
        if marks is None:
            marks = m
        by_chrom[chrom] = data
    return state_emissions(segs, by_chrom, marks, bin_size)


def state_emissions(segs, by_chrom, marks, bin_size):
    """State emission matrix over an already loaded binarization.

    by_chrom : {chrom: (n_bins, n_marks) array} of the binarized signal, in
    *bin_size* bins — whatever produced it, a BinarizeBed run read by
    load_binary() or peaks binarized in memory.
    """
    sums = defaultdict(lambda: np.zeros(len(marks), dtype=np.float64))
    counts = defaultdict(int)
    for row in segs:
        chrom, s, e, name = row[:4]
        data = by_chrom.get(chrom)
        if data is None:
            continue
        b0 = s // bin_size
        b1 = min((e + bin_size - 1) // bin_size, data.shape[0])
        if b1 > b0:
            sums[name] += data[b0:b1].sum(axis=0)
            counts[name] += (b1 - b0)

    states = sorted(sums, key=_natural_sort_key)
    mat = np.array([sums[s] / max(counts[s], 1) for s in states])
    marks, mat = _reorder_marks(marks, mat)
    return states, marks, mat


def save_emissions_table(states, marks, mat, outdir, subdir="bin_emissions"):
    """Save {subdir}/state_emissions.tsv: rows=states, cols=marks."""
    edir = os.path.join(outdir, subdir)
    os.makedirs(edir, exist_ok=True)
    path = os.path.join(edir, "state_emissions.tsv")
    with open(path, "w") as f:
        f.write("state\t" + "\t".join(marks) + "\n")
        for i, st in enumerate(states):
            vals = "\t".join(f"{v:.4f}" for v in mat[i])
            f.write(f"{st}\t{vals}\n")


def plot_emissions(states, marks, mat, outdir, subdir="bin_emissions"):
    """Plot {subdir}/state_emissions.pdf heatmap."""
    edir = os.path.join(outdir, subdir)
    os.makedirs(edir, exist_ok=True)
    
    # A cell wide enough for its 2-decimal annotation, plus the state labels
    # and the colorbar
    fig, ax = plt.subplots(figsize=(fig_width(0.3 * len(marks) + 1.6),
                                    max(2.5, 0.2 * len(states))))
    
    sns.heatmap(mat, annot=True, fmt=".2f", cmap="Blues", 
                xticklabels=marks, yticklabels=states, 
                vmin=0, vmax=1, ax=ax,
                annot_kws={"fontsize": ANNOTATION_FONTSIZE},
                cbar_kws={"label": "Emission probability"})
    
    ax.set_title("State emissions", **TITLE_STYLE)
    plt.xticks(rotation=90, fontsize=TICK_FONTSIZE)
    plt.yticks(rotation=0, fontsize=TICK_FONTSIZE)
    
    save_fig(fig, os.path.join(edir, "state_emissions.pdf"))


ANNOTATIONS_ORDER = [
    "Genome %", "CpGIsland", "RefSeqExon", "RefSeqGene",
    "RefSeqTES", "RefSeqTSS", "RefSeqTSS2kb",
]

_PLOT_ANNOTATION_PREFIX = "atac_"


def _reorder_annotations(labels):
    def _base(lbl):
        return lbl.replace(".hg38", "")
    known = [l for ao in ANNOTATIONS_ORDER
             for l in labels if _base(l) == ao]
    unknown = [l for l in labels if _base(l) not in ANNOTATIONS_ORDER]
    return known + unknown


def _rename_plot_label(label):
    if label.startswith(_PLOT_ANNOTATION_PREFIX):
        return "OpenChromatin ATAC"
    return label


def compute_enrichment(segs, annotation_items):
    """Fold enrichment of each state vs each annotation (ChromHMM-style),
    including base-pair overlaps and >=50% locus/segment overlap framework.
    """
    by_chrom = defaultdict(list)
    state_total = defaultdict(int)
    state_seg_counts = defaultdict(int)
    for row in segs:
        chrom, s, e, name = row[:4]
        by_chrom[chrom].append((s, e, name))
        state_total[name] += e - s
        state_seg_counts[name] += 1
    for chrom in by_chrom:
        by_chrom[chrom].sort()
    starts = {c: [s for s, _, _ in v] for c, v in by_chrom.items()}

    total_bp = sum(state_total.values())
    states = sorted(state_total, key=_natural_sort_key)

    rows = []
    for label, bed_data in annotation_items:
        if isinstance(bed_data, str):
            try:
                ann_segs = load_bed(bed_data)
            except Exception as err:
                print(f"skipping annotation {bed_data}: {err}", file=sys.stderr)
                continue
        else:
            ann_segs = bed_data

        # Merge overlapping annotation segments to avoid > 100% coverage.
        ann_by_chrom = defaultdict(list)
        for row in ann_segs:
            ann_by_chrom[row[0]].append([row[1], row[2]])

        merged_ann_segs = []
        ann_chrom_intervals = {}
        ann_chrom_starts = {}
        for chrom in sorted(ann_by_chrom):
            m_ints = merge_intervals(ann_by_chrom[chrom])
            ann_chrom_intervals[chrom] = m_ints
            ann_chrom_starts[chrom] = [s for s, _ in m_ints]
            for s, e in m_ints:
                merged_ann_segs.append((chrom, s, e))
        ann_segs = merged_ann_segs

        ann_bp = sum(row[2] - row[1] for row in ann_segs)
        ann_frac = ann_bp / total_bp if total_bp > 0 else 0

        # Base-pair overlap and locus-level >=50% coverage of annotation items.
        state_hit = defaultdict(int)
        ann_total_loci = len(ann_segs)
        locus_hit_50 = defaultdict(int)
        family_locus_hit_50 = defaultdict(int)

        for row in ann_segs:
            chrom, s, e = row[:3]
            l_a = e - s
            if l_a <= 0 or chrom not in by_chrom:
                continue
            arr = by_chrom[chrom]
            i = max(0, bisect_left(starts[chrom], s) - 1)
            locus_state_ov = defaultdict(int)
            while i < len(arr) and arr[i][0] < e:
                ss, se, st = arr[i]
                ov = min(se, e) - max(ss, s)
                if ov > 0:
                    state_hit[st] += ov
                    locus_state_ov[st] += ov
                i += 1

            for st, ov in locus_state_ov.items():
                if ov >= 0.5 * l_a:
                    locus_hit_50[st] += 1

            for fname, check_fn in _FAMILIES.items():
                f_ov = sum(ov for st, ov in locus_state_ov.items() if check_fn(st))
                if f_ov >= 0.5 * l_a:
                    family_locus_hit_50[fname] += 1

        # Segment-level >=50% coverage of state segments by annotation.
        state_seg_hit_50 = defaultdict(int)
        for row in segs:
            chrom, s, e, st = row[:4]
            l_s = e - s
            if l_s <= 0 or chrom not in ann_chrom_intervals:
                continue
            arr_ann = ann_chrom_intervals[chrom]
            arr_starts = ann_chrom_starts[chrom]
            i = max(0, bisect_left(arr_starts, s) - 1)
            ov_s = 0
            while i < len(arr_ann) and arr_ann[i][0] < e:
                as_, ae_ = arr_ann[i]
                ov = min(ae_, e) - max(as_, s)
                if ov > 0:
                    ov_s += ov
                i += 1
            if ov_s >= 0.5 * l_s:
                state_seg_hit_50[st] += 1

        for st in states:
            overlap = state_hit.get(st, 0)
            state_frac = overlap / state_total[st] if state_total[st] > 0 else 0
            fold = state_frac / ann_frac if ann_frac > 0 else 0
            union = state_total[st] + ann_bp - overlap
            jaccard = overlap / union if union > 0 else 0

            sensitivity = overlap / ann_bp if ann_bp > 0 else 0
            sens_50 = locus_hit_50[st] / ann_total_loci if ann_total_loci > 0 else 0
            cov_50 = state_seg_hit_50[st] / state_seg_counts[st] if state_seg_counts[st] > 0 else 0

            rows.append({"state": st, "label": label,
                         "fold_enrichment": fold, "jaccard": jaccard, "coverage": state_frac,
                         "sensitivity": sensitivity,
                         "sensitivity_50": sens_50, "coverage_50": cov_50})

        # Add family rows.
        for fname, check_fn in _FAMILIES.items():
            family_states = [st for st in states if check_fn(st)]
            if not family_states:
                continue

            f_state_total = sum(state_total[st] for st in family_states)
            f_overlap = sum(state_hit.get(st, 0) for st in family_states)
            f_state_frac = f_overlap / f_state_total if f_state_total > 0 else 0
            f_fold = f_state_frac / ann_frac if ann_frac > 0 else 0
            f_union = f_state_total + ann_bp - f_overlap
            f_jaccard = f_overlap / f_union if f_union > 0 else 0
            f_sensitivity = f_overlap / ann_bp if ann_bp > 0 else 0

            f_sens_50 = family_locus_hit_50[fname] / ann_total_loci if ann_total_loci > 0 else 0
            f_seg_total = sum(state_seg_counts[st] for st in family_states)
            f_seg_hit = sum(state_seg_hit_50[st] for st in family_states)
            f_cov_50 = f_seg_hit / f_seg_total if f_seg_total > 0 else 0

            rows.append({"state": f"POOL:{fname}", "label": label,
                         "fold_enrichment": f_fold, "jaccard": f_jaccard, "coverage": f_state_frac,
                         "sensitivity": f_sensitivity,
                         "sensitivity_50": f_sens_50, "coverage_50": f_cov_50})

    if not rows:
        return pd.DataFrame(columns=["state", "label", "fold_enrichment"])
    return pd.DataFrame(rows)


def save_enrichment_table(enrich_df, outdir):
    edir = os.path.join(outdir, "enrichment")
    os.makedirs(edir, exist_ok=True)
    enrich_df.to_csv(os.path.join(edir, "enrichment.tsv"),
                     sep="\t", index=False, float_format="%.4f")
    # Jaccard/coverage-only tables load faster in compare_methods.py.
    if "jaccard" in enrich_df.columns:
        (enrich_df[["state", "label", "jaccard"]]
         .to_csv(os.path.join(edir, "jaccard.tsv"),
                 sep="\t", index=False, float_format="%.6f"))
    if "coverage" in enrich_df.columns:
        (enrich_df[["state", "label", "coverage"]]
         .to_csv(os.path.join(edir, "coverage.tsv"),
                 sep="\t", index=False, float_format="%.6f"))
    if "sensitivity" in enrich_df.columns:
        (enrich_df[["state", "label", "sensitivity"]]
         .to_csv(os.path.join(edir, "sensitivity.tsv"),
                 sep="\t", index=False, float_format="%.6f"))
    if "sensitivity_50" in enrich_df.columns:
        (enrich_df[["state", "label", "sensitivity_50"]]
         .to_csv(os.path.join(edir, "sensitivity_50.tsv"),
                 sep="\t", index=False, float_format="%.6f"))
    if "coverage_50" in enrich_df.columns:
        (enrich_df[["state", "label", "coverage_50"]]
         .to_csv(os.path.join(edir, "coverage_50.tsv"),
                 sep="\t", index=False, float_format="%.6f"))


def _column_minmax_scale(mat):
    scaled = mat.copy()
    for c in scaled.columns:
        col_range = scaled[c].max() - scaled[c].min()
        if col_range < 1e-10:
            scaled[c] = 1.0 / len(scaled[c])
        else:
            scaled[c] = (scaled[c] - scaled[c].min()) / col_range
    return scaled


def plot_enrichment(enrich_df, segs, outdir):
    """Plot enrichment.pdf: odds ratio heatmap, per-column min-max scaled."""
    if enrich_df.empty:
        return
    edir = os.path.join(outdir, "enrichment")
    os.makedirs(edir, exist_ok=True)

    sorted_idx = sorted(enrich_df["state"].unique(), key=_natural_sort_key)
    sorted_cols = _reorder_annotations(sorted(enrich_df["label"].unique()))

    fold_mat = enrich_df.pivot(index="state", columns="label", values="fold_enrichment")
    fold_mat = fold_mat.loc[sorted_idx, sorted_cols]
    fold_mat.columns = [_rename_plot_label(c) for c in fold_mat.columns]

    state_bp = defaultdict(int)
    for row in segs:
        _, s, e, name = row[:4]
        state_bp[name] += e - s
    total_bp = sum(state_bp.values())
    genome_pct = pd.Series(
        {st: 100.0 * state_bp.get(st, 0) / total_bp for st in sorted_idx},
        name="Genome %")
    fold_mat.insert(0, "Genome %", genome_pct)

    scaled = _column_minmax_scale(fold_mat)

    # A cell wide enough for its 2-decimal annotation, plus the state labels
    # and the colorbar
    fig, ax = plt.subplots(figsize=(fig_width(0.3 * len(scaled.columns) + 1.6),
                                    max(2.5, 0.2 * len(scaled))))
    
    sns.heatmap(scaled, annot=True, fmt=".2f", cmap="Blues", 
                vmin=0, vmax=1, ax=ax,
                annot_kws={"fontsize": ANNOTATION_FONTSIZE},
                cbar_kws={"label": "Min-max scaled enrichment"})
    
    ax.set_title("Functional enrichment", **TITLE_STYLE)
    plt.xticks(rotation=90, fontsize=TICK_FONTSIZE)
    plt.yticks(rotation=0, fontsize=TICK_FONTSIZE)
    
    save_fig(fig, os.path.join(edir, "enrichment.pdf"))


def run_analyze(seg, bin_size, outdir, inputs=None, annotations=None,
                rnaseq=None, gtf=None, top_expressed=12000, bw_emissions=None, emissions_only=False):
    """Per-segmentation analysis: writes report, emission and enrichment
    tables and plots under *outdir*; called from analysis.ipynb.
    """
    os.makedirs(outdir, exist_ok=True)
    segs = load_bed(seg)

    if not emissions_only:
        save_report(segs, outdir)
        plot_segment_lengths(segs, outdir)
        save_transition_entropy(segs, bin_size, outdir)

    inputs = expand_globs(inputs or [])
    if inputs:
        states, marks, emission_mat = compute_emissions(segs, inputs, bin_size)
        save_emissions_table(states, marks, emission_mat, outdir)
        plot_emissions(states, marks, emission_mat, outdir)
        # Alongside the BED for fast lookup by compare.py.
        npz_path = os.path.splitext(seg)[0] + ".bin_emissions.npz"
        np.savez_compressed(npz_path,
                            states=np.array(states),
                            marks=np.array(marks),
                            mat=emission_mat)

    if bw_emissions and os.path.exists(bw_emissions):
        data = np.load(bw_emissions, allow_pickle=False)
        bw_states = list(data["states"])
        bw_marks  = list(data["marks"])
        bw_mat    = data["mat"]
        # Same axis ordering as compute_emissions.
        state_order = sorted(range(len(bw_states)),
                             key=lambda i: _natural_sort_key(bw_states[i]))
        bw_states = [bw_states[i] for i in state_order]
        bw_mat    = bw_mat[state_order]
        bw_marks, bw_mat = _reorder_marks(bw_marks, bw_mat)
        save_emissions_table(bw_states, bw_marks, bw_mat, outdir,
                             subdir="bw_emissions")
        plot_emissions(bw_states, bw_marks, bw_mat, outdir,
                       subdir="bw_emissions")

    annotation_items = []
    for p in expand_globs(annotations or []):
        if os.path.exists(p):
            label = os.path.basename(p).replace(".bed.gz", "").replace(".bed", "")
            annotation_items.append((label, p))

    if rnaseq and gtf:
        if os.path.exists(rnaseq) and os.path.exists(gtf):
            annotation_items.extend(make_expressed_annotations(rnaseq, gtf, top_expressed=top_expressed))
        else:
            if not os.path.exists(rnaseq):
                print(f"Warning: RNA-seq file {rnaseq} not found, skipping expressed annotations.", file=sys.stderr)
            if not os.path.exists(gtf):
                print(f"Warning: GTF file {gtf} not found, skipping expressed annotations.", file=sys.stderr)

    if annotation_items:
        enrich_df = compute_enrichment(segs, annotation_items)
        save_enrichment_table(enrich_df, outdir)
        plot_enrichment(enrich_df, segs, outdir)


# ---------------------------------------------------------------------------
# State-switch analysis (Nature Figure 5c)
# ---------------------------------------------------------------------------

def compute_pair_state_overlap_matrix(ref_segs, work_segs, states=None, families=None,
                                      map_to_family=False, ref_index=None):
    """Compute state overlap count matrix C_ij(A, B) between two segmentations.

    C_ij(A, B) is the number of base pairs assigned state A in annotation i (ref_segs)
    and state B in annotation j (work_segs).

    If map_to_family is True, maps states to their functional state families.
    Returns a pd.DataFrame with index as source states/families (annotation i)
    and columns as destination states/families (annotation j).
    """
    _rules_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "rules"))
    if _rules_dir not in sys.path:
        sys.path.insert(0, _rules_dir)
    import match

    if isinstance(ref_segs, (str, os.PathLike)):
        ref_segs = load_bed(ref_segs)
    if isinstance(work_segs, (str, os.PathLike)):
        work_segs = load_bed(work_segs)

    # pair_overlap returns {(wname, rname): bp} where wname is state in work_segs (j)
    # and rname is state in ref_segs (i).
    ov_dict = match.pair_overlap(ref_segs, work_segs, ref_index=ref_index)

    if map_to_family:
        order = list(families) if families is not None else list(utils.STATE_FAMILY_ORDER)
        counts = defaultdict(int)
        for (wname, rname), bp in ov_dict.items():
            rfam = utils.state_to_family(rname)
            wfam = utils.state_to_family(wname)
            counts[(rfam, wfam)] += bp
        df = pd.DataFrame(
            [[counts.get((r, w), 0) for w in order] for r in order],
            index=order, columns=order
        )
        return df
    else:
        if states is None:
            states_set = set()
            for wname, rname in ov_dict:
                states_set.add(rname)
                states_set.add(wname)
            order = sorted(states_set)
        else:
            order = list(states)
        counts = defaultdict(int)
        for (wname, rname), bp in ov_dict.items():
            counts[(rname, wname)] += bp
        df = pd.DataFrame(
            [[counts.get((r, w), 0) for w in order] for r in order],
            index=order, columns=order
        )
        return df


def fold_state_overlap_to_families(matrix_or_dict, family_order=None):
    """Aggregate a state-by-state matrix or {(state_j, state_i): bp} dict into state families."""
    order = list(family_order) if family_order is not None else list(utils.STATE_FAMILY_ORDER)
    if isinstance(matrix_or_dict, pd.DataFrame):
        df = matrix_or_dict.copy()
        row_fams = [utils.state_to_family(s) for s in df.index]
        col_fams = [utils.state_to_family(s) for s in df.columns]
        df.index = row_fams
        df.columns = col_fams
        df_fam = df.groupby(level=0).sum().T.groupby(level=0).sum().T
        return df_fam.reindex(index=order, columns=order, fill_value=0)
    elif isinstance(matrix_or_dict, dict):
        counts = defaultdict(int)
        for key, bp in matrix_or_dict.items():
            if isinstance(key, tuple) and len(key) == 2:
                # In pair_overlap dictionary, key is (state_in_j, state_in_i)
                # We map state_in_i -> source family, state_in_j -> destination family
                s_j, s_i = key
                f_i, f_j = utils.state_to_family(s_i), utils.state_to_family(s_j)
                counts[(f_i, f_j)] += bp
        return pd.DataFrame(
            [[counts.get((r, c), 0) for c in order] for r in order],
            index=order, columns=order
        )
    else:
        raise TypeError("matrix_or_dict must be a pd.DataFrame or dict")


def symmetrize_state_overlap_matrix(C):
    """Symmetrize pair state overlap matrix: S_ij = C_ij + C_ij^T."""
    if isinstance(C, pd.DataFrame):
        return C + C.T
    elif isinstance(C, np.ndarray):
        return C + C.T
    elif isinstance(C, dict):
        s = defaultdict(int)
        for (a, b), val in C.items():
            s[(a, b)] += val
            s[(b, a)] += val
        return s
    else:
        raise TypeError("Input must be a pd.DataFrame, np.ndarray, or dict")


def aggregate_state_switch_matrices(matrices, mode="pooled", sample_groups=None):
    """Aggregate symmetrized pair matrices into within- or between-condition matrix M.

    Parameters
    ----------
    matrices : list or dict
        Collection of symmetrized matrices (pd.DataFrame or np.ndarray).
        If sample_groups is provided for 'balanced' mode, matrices can be:
        - a dict mapping (sample_i, sample_j) -> S_ij
        - or a list of tuples ((sample_i, sample_j), S_ij)
    mode : str, 'pooled' or 'balanced'
        'pooled': direct sum over all pair matrices (M = sum S_ij).
        'balanced': equal weight per biological condition (or condition pair),
                    averaging within each condition / condition pair before aggregating.
    sample_groups : dict, optional
        Mapping from sample_id -> group_id (e.g. {"E001": "ESC", ...}).

    Returns
    -------
    pd.DataFrame or np.ndarray: aggregated matrix M.
    """
    if not matrices:
        raise ValueError("matrices cannot be empty")

    if mode == "pooled":
        if isinstance(matrices, dict):
            mat_list = list(matrices.values())
        elif isinstance(matrices[0], tuple) and len(matrices[0]) == 2:
            mat_list = [m for _, m in matrices]
        else:
            mat_list = list(matrices)

        total = mat_list[0].copy()
        for m in mat_list[1:]:
            total = total + m
        return total

    elif mode == "balanced":
        if isinstance(matrices, dict):
            pair_items = list(matrices.items())
        elif isinstance(matrices[0], tuple) and len(matrices[0]) == 2:
            pair_items = list(matrices)
        else:
            mat_list = list(matrices)
            total = mat_list[0].copy()
            for m in mat_list[1:]:
                total = total + m
            return total / len(mat_list)

        if sample_groups is None:
            mat_list = [m for _, m in pair_items]
            total = mat_list[0].copy()
            for m in mat_list[1:]:
                total = total + m
            return total / len(mat_list)

        grouped_mats = defaultdict(list)
        for (id1, id2), mat in pair_items:
            g1 = sample_groups.get(id1, id1)
            g2 = sample_groups.get(id2, id2)
            cond_key = tuple(sorted([str(g1), str(g2)]))
            grouped_mats[cond_key].append(mat)

        cond_means = []
        for cond_key, m_list in grouped_mats.items():
            grp_sum = m_list[0].copy()
            for m in m_list[1:]:
                grp_sum = grp_sum + m
            cond_means.append(grp_sum / len(m_list))

        total = cond_means[0].copy()
        for m in cond_means[1:]:
            total = total + m
        return total / len(cond_means)

    else:
        raise ValueError(f"Unknown mode: {mode}, expected 'pooled' or 'balanced'")


def compute_state_switch_probabilities(M):
    """Convert matrix M into row-normalized transition probabilities P(B | A).

    For each source state A:
        P(B | A) = M(A, B) / sum_C M(A, C)

    The diagonal is kept in the denominator.
    """
    if isinstance(M, pd.DataFrame):
        row_sums = M.sum(axis=1)
        P = M.div(row_sums.replace(0, np.nan), axis=0).fillna(0.0)
        return P
    elif isinstance(M, np.ndarray):
        row_sums = M.sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            P = np.where(row_sums > 0, M / row_sums, 0.0)
        return P
    else:
        raise TypeError("Input M must be a pd.DataFrame or np.ndarray")


def compute_state_switch_enrichment(within_matrix, between_matrix, pseudocount=0.0):
    """Calculate state-switch enrichment E(A, B) = log10(P_between(B|A) / P_within(B|A)).

    Parameters
    ----------
    within_matrix : pd.DataFrame or np.ndarray
        Counts M_within or probabilities P_within.
    between_matrix : pd.DataFrame or np.ndarray
        Counts M_between or probabilities P_between.
    pseudocount : float, optional
        Small constant added to probabilities before taking ratio/log (default 0.0).

    Returns
    -------
    pd.DataFrame or np.ndarray
        Matrix of log10 relative enrichments E(A, B).
    """
    P_within = compute_state_switch_probabilities(within_matrix)
    P_between = compute_state_switch_probabilities(between_matrix)

    if isinstance(P_within, pd.DataFrame) and isinstance(P_between, pd.DataFrame):
        common_idx = [i for i in P_within.index if i in P_between.index]
        common_cols = [c for c in P_within.columns if c in P_between.columns]
        pw = P_within.loc[common_idx, common_cols].values
        pb = P_between.loc[common_idx, common_cols].values

        if pseudocount > 0:
            ratio = (pb + pseudocount) / (pw + pseudocount)
            with np.errstate(divide="ignore", invalid="ignore"):
                E_vals = np.log10(ratio)
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(pw > 0, pb / pw, np.nan)
                E_vals = np.where(ratio > 0, np.log10(ratio), np.nan)

        return pd.DataFrame(E_vals, index=common_idx, columns=common_cols)
    else:
        pw = np.asarray(P_within, dtype=float)
        pb = np.asarray(P_between, dtype=float)
        if pseudocount > 0:
            ratio = (pb + pseudocount) / (pw + pseudocount)
            with np.errstate(divide="ignore", invalid="ignore"):
                E_vals = np.log10(ratio)
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(pw > 0, pb / pw, np.nan)
                E_vals = np.where(ratio > 0, np.log10(ratio), np.nan)
        return E_vals


# -----------------------------------------------------------------------------
# State retention with paired uncertainty: within- vs between-condition
# P(A|A), resampled over biological conditions
# -----------------------------------------------------------------------------

STATE_SWITCH_PAIR_COLUMNS = ["Method", "Kind", "Id1", "Id2", "Cond1", "Cond2",
                             "From", "To", "Bp"]


def state_switch_pair_table(method, w_matrices, b_matrices, sample_groups=None):
    """Long table of the per-pair symmetrized family overlap matrices of a method.

    One row per (pair, source family, destination family), with the biological
    condition of both samples (*sample_groups*, a sample without a group is its
    own condition, as in aggregate_state_switch_matrices()). It is what the
    summary resamples the conditions over (state_retention_resampling()).
    """
    sample_groups = sample_groups or {}
    rows = []
    for kind, mats in (("within", w_matrices), ("between", b_matrices)):
        for (id1, id2), S in mats.items():
            S = pd.DataFrame(S)
            long = S.stack().reset_index()
            long.columns = ["From", "To", "Bp"]
            long.insert(0, "Cond2", str(sample_groups.get(id2, id2)))
            long.insert(0, "Cond1", str(sample_groups.get(id1, id1)))
            long.insert(0, "Id2", str(id2))
            long.insert(0, "Id1", str(id1))
            long.insert(0, "Kind", kind)
            long.insert(0, "Method", method)
            rows.append(long)
    if not rows:
        return pd.DataFrame(columns=STATE_SWITCH_PAIR_COLUMNS)
    return pd.concat(rows, ignore_index=True)[STATE_SWITCH_PAIR_COLUMNS]


def condition_resampling_weights(conditions, scheme="bootstrap", n_boot=1000, seed=0):
    """Multiplicity of every condition in every resample, (replicates x conditions).

    "bootstrap" draws the conditions with replacement, *n_boot* times;
    "jackknife" leaves one condition out at a time. Drawn once per dataset and
    shared by all methods, so the methods are compared on the same resamples.
    """
    n = len(conditions)
    if scheme == "bootstrap":
        rng = np.random.default_rng(seed)
        return rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(float)
    if scheme == "jackknife":
        return 1.0 - np.eye(n)
    raise ValueError(f"Unknown scheme: {scheme}, expected 'bootstrap' or 'jackknife'")


def _retention_from_condition_means(key_means, key_weights):
    """P(A|A) of the weighted mean over condition keys, (replicates x families).

    *key_means* (keys x F x F) are the per condition key mean pair matrices,
    *key_weights* (replicates x keys) their weights in each resample. With
    unit weights this is the 'balanced' aggregation of
    aggregate_state_switch_matrices() followed by
    compute_state_switch_probabilities().
    """
    M = np.einsum("rk,kij->rij", key_weights, key_means)
    diag = np.einsum("rii->ri", M)
    rows = M.sum(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(rows > 0, diag / rows, np.nan)


def state_retention_resampling(pairs, scheme="bootstrap", n_boot=1000, seed=0,
                               families=None):
    """Within- and between-condition state retention P(A|A) of every method,
    on the full data and on every resample of the biological conditions.

    *pairs* is the state_switch_pair_table() of one dataset (all methods).
    A resample weighs each condition key (c1, c2) of the balanced aggregation
    by the multiplicity of its conditions: k_c for a within key (c, c),
    k_c1 * k_c2 for a between key. The within and the between retention of a
    resample, and of every method, come from the same draw, so they and the
    method differences are paired.

    Returns a long DataFrame: Method, Family, Replicate (-1 = full data),
    Within, Between.
    """
    if families is None:
        families = [f for f in utils.STATE_FAMILY_ORDER if f != "Unknown"]
    families = list(families)
    pairs = pairs[pairs["From"].isin(families) & pairs["To"].isin(families)]
    conditions = sorted(set(pairs["Cond1"]) | set(pairs["Cond2"]))
    cidx = {c: i for i, c in enumerate(conditions)}
    W = condition_resampling_weights(conditions, scheme=scheme, n_boot=n_boot, seed=seed)
    W = np.vstack([np.ones(len(conditions)), W])     # row 0: the full data
    replicate_ids = np.arange(-1, len(W) - 1)

    out = []
    for method, df_m in pairs.groupby("Method", sort=False):
        retention = {}
        for kind in ("within", "between"):
            df_k = df_m[df_m["Kind"] == kind]
            if df_k.empty:
                break
            lo = np.minimum(df_k["Cond1"].map(cidx), df_k["Cond2"].map(cidx))
            hi = np.maximum(df_k["Cond1"].map(cidx), df_k["Cond2"].map(cidx))
            df_k = df_k.assign(KeyA=lo.to_numpy(), KeyB=hi.to_numpy())
            # Mean pair matrix of every condition key (c1, c2)
            keys = df_k[["KeyA", "KeyB"]].drop_duplicates().sort_values(["KeyA", "KeyB"])
            key_index = pd.MultiIndex.from_frame(keys)
            n_pairs = (df_k.drop_duplicates(["KeyA", "KeyB", "Id1", "Id2"])
                       .groupby(["KeyA", "KeyB"]).size().reindex(key_index))
            sums = df_k.groupby(["KeyA", "KeyB", "From", "To"])["Bp"].sum()
            full_index = pd.MultiIndex.from_tuples(
                [(a, b, f, t) for a, b in key_index for f in families for t in families],
                names=["KeyA", "KeyB", "From", "To"])
            key_means = (sums.reindex(full_index, fill_value=0.0).to_numpy(dtype=float)
                         .reshape(len(key_index), len(families), len(families)))
            key_means /= n_pairs.to_numpy(dtype=float)[:, None, None]
            a = keys["KeyA"].to_numpy()
            b = keys["KeyB"].to_numpy()
            key_weights = np.where(a == b, W[:, a], W[:, a] * W[:, b])
            retention[kind] = _retention_from_condition_means(key_means, key_weights)
        if len(retention) < 2:
            continue
        for i_f, f in enumerate(families):
            out.append(pd.DataFrame({
                "Method": method, "Family": f, "Replicate": replicate_ids,
                "Within": retention["within"][:, i_f],
                "Between": retention["between"][:, i_f],
            }))
    if not out:
        return pd.DataFrame(columns=["Method", "Family", "Replicate", "Within", "Between"])
    return pd.concat(out, ignore_index=True)


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _expit(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def _interval(full, reps, scheme, level, probability=False):
    """(estimate, lower, upper, se) of a statistic from its resamples.

    Bootstrap: percentile interval, se = sd of the resamples. Jackknife:
    estimate +- t(n-1) * se with the jackknife se; for a *probability* the
    interval is taken on the logit scale and transformed back, so it stays
    inside [0, 1] (the se stays on the probability scale).
    """
    from scipy import stats
    reps = np.asarray(reps, dtype=float)
    reps = reps[np.isfinite(reps)]
    if not np.isfinite(full) or len(reps) < 2:
        return full, np.nan, np.nan, np.nan
    alpha = (1 - level) / 2
    if scheme == "bootstrap":
        lo, hi = np.percentile(reps, [100 * alpha, 100 * (1 - alpha)])
        return full, lo, hi, reps.std(ddof=1)

    def jack_se(values):
        n = len(values)
        return np.sqrt((n - 1) / n * np.sum((values - values.mean()) ** 2))

    t = stats.t.ppf(1 - alpha, len(reps) - 1)
    se = jack_se(reps)
    if probability:
        center, se_logit = _logit(full), jack_se(_logit(reps))
        return full, float(_expit(center - t * se_logit)), float(_expit(center + t * se_logit)), se
    return full, full - t * se, full + t * se, se


def state_switch_condition_counts(pairs):
    """Number of biological conditions and sample pairs behind the within and
    the between retention of every method of a state_switch_pair_table()."""
    rows = []
    for (method, kind), g in pairs.groupby(["Method", "Kind"], sort=False):
        ids = g[["Id1", "Id2", "Cond1", "Cond2"]].drop_duplicates()
        rows.append({"Method": method, "Kind": kind,
                     "Conditions": len(set(ids["Cond1"]) | set(ids["Cond2"])),
                     "Pairs": len(ids)})
    return (pd.DataFrame(rows)
            .pivot(index="Method", columns="Kind", values=["Conditions", "Pairs"]))


STATE_RETENTION_STATS = ["Within", "Between"]


def summarize_state_retention(resampled, scheme="bootstrap", level=0.95):
    """Estimates and intervals of the state retention of every method and family.

    Per (Method, Family): Within = P_within(A|A), Between = P_between(A|A).
    Every statistic gets {stat}, {stat}_lo, {stat}_hi, {stat}_se.
    """
    rows = []
    for (method, family), g in resampled.groupby(["Method", "Family"], sort=False):
        full = g[g["Replicate"] == -1].iloc[0]
        reps = g[g["Replicate"] >= 0]
        finite = np.isfinite(reps["Within"]) & np.isfinite(reps["Between"])
        row = {"Method": method, "Family": family, "Scheme": scheme,
               "Replicates": int(finite.sum())}
        for stat in STATE_RETENTION_STATS:
            est, lo, hi, se = _interval(full[stat], reps[stat], scheme, level,
                                        probability=True)
            row.update({stat: est, f"{stat}_lo": lo, f"{stat}_hi": hi, f"{stat}_se": se})
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_state_retention_summaries(summaries, level=0.95):
    """Mean of the per-dataset state retention summaries, with a normal interval.

    The datasets are independent, so the se of the mean over the n datasets a
    method and family reached is sqrt(sum se_d^2) / n; the interval is
    mean +- z * se, clipped to [0, 1].
    """
    from scipy import stats
    z = stats.norm.ppf(1 - (1 - level) / 2)
    df = pd.concat([s.assign(Dataset=ds) for ds, s in summaries.items() if not s.empty],
                   ignore_index=True)
    rows = []
    for (method, family), g in df.groupby(["Method", "Family"], sort=False):
        row = {"Method": method, "Family": family, "Scheme": "aggregated",
               "Datasets": len(g)}
        for stat in STATE_RETENTION_STATS:
            ok = g[np.isfinite(g[stat])]
            if ok.empty:
                row.update({stat: np.nan, f"{stat}_lo": np.nan,
                            f"{stat}_hi": np.nan, f"{stat}_se": np.nan})
                continue
            est = ok[stat].mean()
            se = np.sqrt(np.nansum(ok[f"{stat}_se"] ** 2)) / len(ok)
            if not np.all(np.isfinite(ok[f"{stat}_se"])):
                se = np.nan
            lo, hi = max(est - z * se, 0.0), min(est + z * se, 1.0)
            row.update({stat: est, f"{stat}_lo": lo, f"{stat}_hi": hi, f"{stat}_se": se})
        rows.append(row)
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Distance to TSS agreement curves (Layout 1: 4-Panel Grid by Method)
# -----------------------------------------------------------------------------

DISTANCE_TSS_BINS = (0, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000, np.inf)
DISTANCE_TSS_LABELS = (
    "0-500bp", "500-1kb", "1-2kb", "2-5kb", "5-10kb",
    "10-20kb", "20-50kb", "50-100kb", ">100kb"
)

STATE_CANONICAL_ORDER = [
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
STATE_CANONICAL_IDX = {s: i for i, s in enumerate(STATE_CANONICAL_ORDER)}


def load_chrom_sizes(path):
    """Load chromosome sizes from a two-column chrom.sizes file."""
    sizes = {}
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                parts = line.split()
                if len(parts) >= 2:
                    sizes[parts[0]] = int(parts[1])
    return sizes


def build_genome_tss_distance_bins(gtf_or_tss_path, chrom_sizes, bin_size=200,
                                   distance_bins=DISTANCE_TSS_BINS):
    """Build distance-to-nearest-TSS tier array for every genomic bin across chromosomes."""
    from collections import defaultdict
    import gzip

    tss_by_chrom = defaultdict(list)
    opener = gzip.open if str(gtf_or_tss_path).endswith(".gz") else open
    with opener(gtf_or_tss_path, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) >= 9 and cols[2] == "gene":
                # GTF gene line
                chrom, start, end, strand = cols[0], int(cols[3]) - 1, int(cols[4]), cols[6]
                tss = start if strand == "+" else end - 1
                tss_by_chrom[chrom].append(tss)
            elif len(cols) >= 3 and not cols[1].isalpha():
                # BED format (e.g. RefSeqTSS bed)
                chrom, start, end = cols[0], int(cols[1]), int(cols[2])
                tss = (start + end) // 2
                tss_by_chrom[chrom].append(tss)

    bin_dist_tiers = {}
    for chrom, size in chrom_sizes.items():
        if chrom not in tss_by_chrom or not tss_by_chrom[chrom]:
            continue
        tss_arr = np.sort(np.array(tss_by_chrom[chrom], dtype=np.int64))
        nbins = (size + bin_size - 1) // bin_size
        midpoints = np.arange(nbins, dtype=np.int64) * bin_size + (bin_size // 2)

        idx = np.searchsorted(tss_arr, midpoints)
        idx_left = np.clip(idx - 1, 0, len(tss_arr) - 1)
        idx_right = np.clip(idx, 0, len(tss_arr) - 1)
        dist = np.minimum(np.abs(midpoints - tss_arr[idx_left]), np.abs(midpoints - tss_arr[idx_right]))

        tier = np.digitize(dist, distance_bins) - 1
        bin_dist_tiers[chrom] = tier.astype(np.int8)

    return bin_dist_tiers


def load_bed_codes(bed_path, chrom_sizes, bin_size=200, state_map=None):
    """Load a BED file and return state codes array per chromosome."""
    if state_map is None:
        state_map = STATE_CANONICAL_IDX

    try:
        df = pd.read_csv(
            bed_path,
            sep="\t",
            header=None,
            comment="#",
            skiprows=_get_skiprows(bed_path),
            usecols=[0, 1, 2, 3],
            dtype={0: str, 1: np.int64, 2: np.int64, 3: str},
            engine="c",
            low_memory=False
        )
    except Exception:
        bed = load_bed(bed_path)
        df = pd.DataFrame(bed, columns=[0, 1, 2, 3])

    codes = {}
    for chrom, grp in df.groupby(0, sort=False):
        if chrom not in chrom_sizes:
            continue
        nbins = (chrom_sizes[chrom] + bin_size - 1) // bin_size
        arr = np.full(nbins, -1, dtype=np.int16)
        starts = (grp[1].values // bin_size).clip(0, nbins)
        ends = ((grp[2].values + bin_size - 1) // bin_size).clip(0, nbins)
        names = grp[3].values
        for s, e, name in zip(starts, ends, names):
            s_clean = name.split("_", 1)[-1] if "_" in name and name.split("_", 1)[0].isdigit() else name
            st_id = state_map.get(s_clean, state_map.get(name, 99))
            arr[s:e] = st_id
        codes[chrom] = arr
    return codes


def _distance_tss_counts(codes_a, codes_b, dist_tiers, n_tiers, target_codes, family_match):
    """Per-tier (matches, totals) of bins compared between two segmentations.

    Without ``target_codes`` every bin called in both segmentations is compared
    and a match means the same state. With ``target_codes`` only bins where at
    least one segmentation calls a target state are compared; when
    ``family_match`` is set a match means both call some target state (the
    family), otherwise both must call the identical state.
    """
    tier_matches = np.zeros(n_tiers, dtype=np.int64)
    tier_totals = np.zeros(n_tiers, dtype=np.int64)
    target_set = list(target_codes) if target_codes is not None else None

    for chrom, tier in dist_tiers.items():
        if chrom in codes_a and chrom in codes_b:
            ca = codes_a[chrom]
            cb = codes_b[chrom]
            min_len = min(len(ca), len(cb), len(tier))
            ca_s = ca[:min_len]
            cb_s = cb[:min_len]
            valid = (ca_s >= 0) & (cb_s >= 0)
            if target_set is not None:
                in_a = np.isin(ca_s, target_set)
                in_b = np.isin(cb_s, target_set)
                valid &= in_a | in_b
                match = valid & ((in_a & in_b) if family_match else (ca_s == cb_s))
            else:
                match = valid & (ca_s == cb_s)

            t = tier[:min_len]
            tier_totals += np.bincount(t[valid], minlength=n_tiers)
            tier_matches += np.bincount(t[match], minlength=n_tiers)
    return tier_matches, tier_totals


def compute_distance_tss_agreement(codes_a, codes_b, dist_tiers, n_tiers=len(DISTANCE_TSS_LABELS),
                                   target_codes=None, family_match=True):
    """Compute state agreement (match rate) per distance tier between two segmentations.

    With ``target_codes`` (the states of one family) the rate is family-level
    agreement: bins where both segmentations call a family state over bins
    where either does. Pass ``family_match=False`` to require the identical
    state instead. Tiers with no compared bins get 0.
    """
    matches, totals = _distance_tss_counts(codes_a, codes_b, dist_tiers, n_tiers,
                                           target_codes, family_match)
    rates = np.zeros(n_tiers, dtype=np.float64)
    nz = totals > 0
    rates[nz] = matches[nz] / totals[nz]
    return rates


def compute_distance_tss_discordance(codes_a, codes_b, dist_tiers, n_tiers=len(DISTANCE_TSS_LABELS),
                                     target_codes=None, family_match=True):
    """Compute state discordance (mismatch rate) per distance tier, the
    complement of :func:`compute_distance_tss_agreement`. Tiers with no
    compared bins get 0."""
    matches, totals = _distance_tss_counts(codes_a, codes_b, dist_tiers, n_tiers,
                                           target_codes, family_match)
    rates = np.zeros(n_tiers, dtype=np.float64)
    nz = totals > 0
    rates[nz] = (totals[nz] - matches[nz]) / totals[nz]
    return rates


def plot_distance_tss_agreement_grid(df_results, title="State agreement vs. Distance to TSS",
                                     out_path=None, distance_labels=DISTANCE_TSS_LABELS,
                                     layout=(1, 4), figsize=(utils.FULL_WIDTH, 2.2), ylim=None):
    """Plot Layout 1: 4-Panel Grid by Method (Method-Centric View).

    Creates a 1x4 grid (or custom layout) where each panel represents one caller
    (ChromHMM, Homer KMeans, MACS2 KMeans, OmniPeak KMeans) and compares Individual
    vs Joint and Replicate vs Between-sample agreement curves as a function of
    distance to nearest TSS.
    """
    panels = [
        ("ChromHMM", utils.CHROMHMM_DEFAULT, utils.JOINT_CHROMHMM),
        ("Homer KMeans", utils.KMEANS_HOMER, utils.JOINT_KMEANS_HOMER),
        ("MACS2 KMeans", utils.KMEANS_MACS2, utils.JOINT_KMEANS_MACS2),
        ("OmniPeak KMeans", utils.KMEANS_OMNI, utils.JOINT_KMEANS_OMNI)
    ]

    nrows, ncols = layout
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=True, sharey=True, squeeze=False)
    x = np.arange(len(distance_labels))

    if isinstance(df_results, pd.DataFrame) and "Group" in df_results.columns:
        if "All" in df_results["Group"].values and len(df_results["Group"].unique()) > 1:
            df_results = df_results[df_results["Group"] == "All"]

    if ylim is None:
        if isinstance(df_results, pd.DataFrame) and not df_results.empty:
            val_col = "Agreement" if "Agreement" in df_results.columns else "Discordance"
            max_val = df_results[val_col].max()
            if pd.notna(max_val) and max_val > 1.0:
                ylim = (0, float(max_val) + 0.05)
            else:
                ylim = (0, 1.05)
        else:
            ylim = (0, 1.05)

    for idx, (panel_title, ind_key, jnt_key) in enumerate(panels):
        r = idx // ncols
        c = idx % ncols
        ax = axes[r, c]
        c_ind = utils.method_color(ind_key)
        c_jnt = utils.method_color(jnt_key)

        if isinstance(df_results, pd.DataFrame):
            val_col = "Agreement" if "Agreement" in df_results.columns else "Discordance"
            df_ind_b = df_results[(df_results["Method"] == ind_key) & (df_results["Type"].isin(["Between", "Between-sample"]))]
            df_ind_r = df_results[(df_results["Method"] == ind_key) & (df_results["Type"].isin(["Replicate", "Within-replicate"]))]
            df_jnt_b = df_results[(df_results["Method"] == jnt_key) & (df_results["Type"].isin(["Between", "Between-sample"]))]
            df_jnt_r = df_results[(df_results["Method"] == jnt_key) & (df_results["Type"].isin(["Replicate", "Within-replicate"]))]

            def _curve(d):
                # Align on the distance label rather than row order; several
                # rows per label (e.g. more than one dataset) are averaged.
                if d.empty:
                    return None
                if "Distance" not in d.columns:
                    return d[val_col].values
                return (d.groupby("Distance", sort=False)[val_col].mean()
                        .reindex(list(distance_labels)).values)

            ind_b = _curve(df_ind_b)
            ind_r = _curve(df_ind_r)
            jnt_b = _curve(df_jnt_b)
            jnt_r = _curve(df_jnt_r)
        elif isinstance(df_results, dict):
            ind_b = df_results.get((ind_key, "Between"), None)
            ind_r = df_results.get((ind_key, "Replicate"), None)
            jnt_b = df_results.get((jnt_key, "Between"), None)
            jnt_r = df_results.get((jnt_key, "Replicate"), None)
        else:
            ind_b, ind_r, jnt_b, jnt_r = None, None, None, None

        if ind_b is not None and len(ind_b) == len(x):
            ax.plot(x, ind_b, color=c_ind, lw=1.2, marker="o", markersize=3)
        if ind_r is not None and len(ind_r) == len(x):
            ax.plot(x, ind_r, color=c_ind, lw=0.9, ls="--", marker=".", markersize=3, alpha=0.7)
        if jnt_b is not None and len(jnt_b) == len(x):
            ax.plot(x, jnt_b, color=c_jnt, lw=1.2, ls="-.", marker="s", markersize=3)
        if jnt_r is not None and len(jnt_r) == len(x):
            ax.plot(x, jnt_r, color=c_jnt, lw=0.9, ls=":", marker="x", markersize=3, alpha=0.7)

        ax.set_title(panel_title, **TITLE_STYLE)
        ax.set_xticks(x)
        ax.set_xticklabels(distance_labels, rotation=45, ha="right", fontsize=TICK_FONTSIZE)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.set_ylim(ylim[0], ylim[1])

        if c == 0:
            ylabel = "State Agreement Rate" if (not isinstance(df_results, pd.DataFrame) or "Agreement" in df_results.columns or "Discordance" not in df_results.columns) else "State Discordance Rate"
            ax.set_ylabel(ylabel, fontsize=AXIS_FONTSIZE)
        else:
            ax.set_ylabel("")

        if r == nrows - 1:
            ax.set_xlabel("Distance to Nearest TSS", fontsize=AXIS_FONTSIZE)
        else:
            ax.set_xlabel("")

    legend_elements = [
        Line2D([0], [0], color="grey", lw=1.2, ls="-", marker="o", markersize=3, label="Indiv — Between-sample"),
        Line2D([0], [0], color="grey", lw=0.9, ls="--", marker=".", markersize=3, label="Indiv — Replicate"),
        Line2D([0], [0], color="grey", lw=1.2, ls="-.", marker="s", markersize=3, label="Joint — Between-sample"),
        Line2D([0], [0], color="grey", lw=0.9, ls=":", marker="x", markersize=3, label="Joint — Replicate"),
    ]
    last_ax = axes.flat[len(panels) - 1]
    last_ax.legend(handles=legend_elements, bbox_to_anchor=(1.02, 1), loc="upper left",
                   borderaxespad=0, fontsize=LEGEND_FONTSIZE, framealpha=0.9)
    if ncols > 1:
        _distance_tss_narrow_panels(fig, axes)

    if title:
        fig.suptitle(title, **TITLE_STYLE)

    plt.tight_layout()
    if out_path:
        save_fig(fig, out_path)
    return fig


plot_distance_tss_discordance_grid = plot_distance_tss_agreement_grid


def _distance_tss_narrow_panels(fig, axes):
    """Upright distance tick labels and one x label for the whole row: at print
    size a panel of a multi-panel row is too narrow for 45-degree labels or
    an x label of its own."""
    for ax in np.ravel(axes):
        plt.setp(ax.get_xticklabels(), rotation=90, ha="center")
        ax.set_xlabel("")
    fig.supxlabel("Distance to Nearest TSS", fontsize=AXIS_FONTSIZE)


def compute_distance_tss_agreement_ratio(df_results, value_col="Agreement"):
    """Ratio of between-sample to replicate agreement per distance tier.

    Takes the long table of :func:`plot_distance_tss_agreement_grid` (columns
    Method, Type, Distance, ``value_col`` and optionally Dataset / Group) and
    returns one row per (keys, Distance) with Between, Replicate,
    Ratio = Between / Replicate and Log10Ratio = log10(Ratio). A ratio near 1
    (log10 near 0) means agreement across conditions is as high as across
    replicates; tiers with zero replicate or between agreement get NaN.
    """
    df = df_results.copy()
    df["Type"] = df["Type"].replace({"Between-sample": "Between", "Within-replicate": "Replicate"})
    keys = [k for k in ("Dataset", "Group", "Method") if k in df.columns] + ["Distance"]
    wide = df.pivot_table(index=keys, columns="Type", values=value_col, aggfunc="mean", sort=False)
    for col in ("Between", "Replicate"):
        if col not in wide.columns:
            wide[col] = np.nan
    wide = wide[["Between", "Replicate"]]
    wide["Ratio"] = wide["Between"] / wide["Replicate"].where(wide["Replicate"] > 0)
    wide["Log10Ratio"] = np.log10(wide["Ratio"].where(wide["Ratio"] > 0))
    wide.columns.name = None
    return wide.reset_index()


DISTANCE_TSS_RATIO_METHODS = (
    utils.CHROMHMM_DEFAULT, utils.JOINT_CHROMHMM,
    utils.KMEANS_HOMER, utils.JOINT_KMEANS_HOMER,
    utils.KMEANS_MACS2, utils.JOINT_KMEANS_MACS2,
    utils.KMEANS_OMNI, utils.JOINT_KMEANS_OMNI,
)
_DISTANCE_TSS_JOINT = {utils.JOINT_CHROMHMM, utils.JOINT_KMEANS_HOMER,
                       utils.JOINT_KMEANS_MACS2, utils.JOINT_KMEANS_OMNI}


def _distance_tss_log10_ylim(values):
    vals = pd.Series(values).replace([np.inf, -np.inf], np.nan).dropna()
    lo = min(-0.1, float(vals.min())) if not vals.empty else -1.0
    hi = max(0.05, float(vals.max())) if not vals.empty else 0.05
    pad = 0.05 * (hi - lo)
    return lo - pad, hi + pad


def _distance_tss_ratio_methods(joint):
    """The joint (``joint=True``) or individual ratio-plot methods."""
    return tuple(m for m in DISTANCE_TSS_RATIO_METHODS if (m in _DISTANCE_TSS_JOINT) == joint)


def _draw_distance_tss_ratio(ax, df, labels, methods=DISTANCE_TSS_RATIO_METHODS,
                             background_alpha=None):
    """Draw one log10 ratio curve per method on ``ax``, in its caller's colour
    (joint models not darkened): Individual solid with filled circles, Joint
    dash-dot with unfilled circles.

    ``background_alpha`` draws the curves faded to that alpha, under the
    others and out of the legend, as context for the curves drawn on top."""
    x = np.arange(len(labels))
    background = background_alpha is not None
    if not background:
        ax.axhline(0.0, color="black", lw=0.6, alpha=0.5)
    for m in methods:
        d = df[df["Method"] == m]
        if d.empty:
            continue
        y = d.groupby("Distance", sort=False)["Log10Ratio"].mean().reindex(labels).values
        is_joint = m in _DISTANCE_TSS_JOINT
        color = utils.bin_color(utils.parse_method(m)[0])
        ax.plot(x, y, color=color, lw=1.2, ls="-." if is_joint else "-",
                marker="o", markersize=3.5 if is_joint else 3,
                markerfacecolor="white" if is_joint else color, markeredgewidth=0.9,
                alpha=background_alpha, zorder=1.5 if background else 2,
                label="_nolegend_" if background else utils.display_name(m))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=TICK_FONTSIZE)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.set_xlabel("Distance to Nearest TSS", fontsize=AXIS_FONTSIZE)


def _shade_distance_tss_ratio(ax):
    """Shade the log10 ratio > 0 half (between-sample agreement higher), as
    above the diagonal of the state retention plots. Call after the y limits
    are set."""
    lo, hi = ax.get_ylim()
    if hi > 0:
        ax.axhspan(max(lo, 0.0), hi, color="lightgrey", alpha=0.3, linewidth=0, zorder=0)
    ax.set_ylim(lo, hi)


def _distance_tss_ratio_side_handles():
    """Legend entries for the two sides of the log10 ratio = 0 line."""
    return [
        Patch(facecolor="lightgrey", alpha=0.3, edgecolor="none",
              label="Above: between-sample\nagreement higher"),
        Line2D([], [], color="black", lw=0.6, alpha=0.5, label="Between-sample = replicate"),
        Patch(facecolor="white", edgecolor="#cccccc", linewidth=0.5,
              label="Below: replicate\nagreement higher"),
    ]


def plot_distance_tss_agreement_ratio_grid(df_results, title="log10 Between-sample / replicate agreement vs. Distance to TSS",
                                           out_path=None, distance_labels=DISTANCE_TSS_LABELS,
                                           figsize=(4.5, 2.5), ylim=None):
    """Plot log10 of the between-sample / replicate agreement ratio by distance to TSS.

    A single panel with one curve per method, coloured by method: Individual
    models solid with circles, Joint models dash-dot with squares, and a
    reference line at 0 (equal agreement). Accepts either the agreement table
    (the ratio is computed) or the output of
    :func:`compute_distance_tss_agreement_ratio`.
    """
    if "Log10Ratio" not in df_results.columns:
        df_results = compute_distance_tss_agreement_ratio(df_results)
    if "Group" in df_results.columns and df_results["Group"].nunique() > 1 \
            and "All" in df_results["Group"].values:
        df_results = df_results[df_results["Group"] == "All"]
    labels = list(distance_labels)

    fig, ax = plt.subplots(figsize=figsize)
    _draw_distance_tss_ratio(ax, df_results, labels)
    ax.set_ylim(*(ylim or _distance_tss_log10_ylim(df_results["Log10Ratio"])))
    _shade_distance_tss_ratio(ax)
    ax.set_ylabel("log10(Between-sample /\nReplicate agreement)", fontsize=AXIS_FONTSIZE)
    handles = ax.get_legend_handles_labels()[0]
    if handles:
        ax.legend(handles=handles + _distance_tss_ratio_side_handles(), bbox_to_anchor=(1.02, 1),
                  loc="upper left", borderaxespad=0, fontsize=LEGEND_FONTSIZE, framealpha=0.9)
    if title:
        ax.set_title(title, **TITLE_STYLE)
    plt.tight_layout()
    if out_path:
        save_fig(fig, out_path)
    return fig


def plot_distance_tss_agreement_ratio_groups(
        df_results, groups,
        title="log10 Between-sample / replicate agreement vs. Distance to TSS by state family",
        out_path=None, distance_labels=DISTANCE_TSS_LABELS,
        panel_size=(1.4, 1.6), ylim=None, width_scale=1.0, background_alpha=0.1):
    """log10 between-sample / replicate agreement ratio by distance to TSS:
    a row of individual and a row of joint models, a column per state family
    in ``groups`` (those with no rows skipped), all panels on one x and y
    range. Accepts the agreement table (the ratio is computed) or the output
    of :func:`compute_distance_tss_agreement_ratio`.

    Drawing all eight methods in one panel would stack the individual and
    joint curves of a caller on top of each other; a row per kind keeps four
    curves per panel, and a caller's two curves sit one above the other in
    the same column. Each panel also draws the other row's models faded to
    ``background_alpha`` behind its own (None to leave them out). Distance
    tick labels only under the bottom row. The legend goes below, a column
    per caller with its individual model over its joint one, matching the
    rows.

    ``panel_size`` is the size of one panel at print size; the figure is
    capped at FULL_WIDTH, the panels narrowing to fit, then widened
    ``width_scale`` times - above 1 the figure is wider than the page, and
    its text shrinks below the print sizes when it is scaled to fit.
    """
    if "Log10Ratio" not in df_results.columns:
        df_results = compute_distance_tss_agreement_ratio(df_results)
    labels = list(distance_labels)
    groups = [g for g in groups if (df_results["Group"] == g).any()]
    if not groups:
        return None
    df_sel = df_results[df_results["Group"].isin(groups)
                        & df_results["Method"].isin(DISTANCE_TSS_RATIO_METHODS)]

    rows = ((False, "Individual models"), (True, "Joint models"))
    n = len(groups)
    y_label_inches = 0.8
    fig, axes = plt.subplots(len(rows), n,
                             figsize=(fig_width(panel_size[0] * n + y_label_inches) * width_scale,
                                      panel_size[1] * len(rows) + 0.9),
                             sharex=True, sharey=True, squeeze=False)
    for r, (joint, row_label) in enumerate(rows):
        methods = _distance_tss_ratio_methods(joint)
        other = _distance_tss_ratio_methods(not joint)
        for c, g in enumerate(groups):
            ax = axes[r, c]
            df_g = df_sel[df_sel["Group"] == g]
            # The other row's models faded behind, for comparison in place
            if background_alpha is not None:
                _draw_distance_tss_ratio(ax, df_g, labels, other, background_alpha=background_alpha)
            _draw_distance_tss_ratio(ax, df_g, labels, methods)
            ax.set_xlabel("")
            if r == 0:
                ax.set_title(g, **TITLE_STYLE)
        axes[r, 0].set_ylabel("log10(Between-sample /\nReplicate agreement)", fontsize=AXIS_FONTSIZE)
        # Row label on the right, as the family titles over the columns
        axes[r, -1].annotate(row_label, xy=(1.04, 0.5), xycoords="axes fraction",
                             rotation=-90, ha="left", va="center", **TITLE_STYLE)
    axes[0, 0].set_ylim(*(ylim or _distance_tss_log10_ylim(df_sel["Log10Ratio"])))
    for ax in axes.flat:
        _shade_distance_tss_ratio(ax)
        ax.tick_params(axis="both", labelsize=TICK_FONTSIZE)
    for ax in axes[-1]:
        plt.setp(ax.get_xticklabels(), rotation=90, ha="center")
    fig.supxlabel("Distance to Nearest TSS", fontsize=AXIS_FONTSIZE)
    if title:
        fig.suptitle(title, **TITLE_STYLE)
    plt.tight_layout(h_pad=0.6, w_pad=0.4)

    # One column per caller: individual model over its joint one, then the
    # two sides of the 0 line. Legend columns are filled top to bottom.
    by_label = {}
    for ax in axes[:, -1]:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            by_label.setdefault(lab, h)
    handles = [by_label[utils.display_name(m)] for m in DISTANCE_TSS_RATIO_METHODS
               if utils.display_name(m) in by_label]
    if handles:
        side = _distance_tss_ratio_side_handles()
        # Between-sample = replicate line, then the two shaded sides
        handles = handles + [side[1], side[0], side[2]]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0),
                   ncol=(len(handles) + 1) // 2,
                   fontsize=LEGEND_FONTSIZE, frameon=False)
    if out_path:
        save_fig(fig, out_path)
    return fig
