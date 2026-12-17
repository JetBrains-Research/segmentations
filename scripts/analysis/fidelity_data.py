#!/usr/bin/env python
"""Independent expression and open chromatin datasets for the biological fidelity analysis.

Condition-specific genomic features are defined from assays the segmentations
never see, RNA-seq and open chromatin, collected here into two datasets of one
layout:

  encode   ENCODE tissues and cell lines of config_encode.yaml with both
           RNA-seq (gene quantifications, TPM, GENCODE v29) and ATAC-seq peaks,
           GRCh38. A dataset whose ATAC-seq fails the ENCODE FRiP audit
           (`atac_low_frip: true` in the config) is left out unless asked for.
  epi1000  Roadmap Epigenomics consolidated epigenomes of names.txt with both
           RNA-seq (RPKM, Ensembl v65 protein-coding genes) and DNase-seq
           MACS2 narrowPeaks, hg19. The condition of an epigenome is its
           epi1000_replicates.yaml group, or the epigenome itself.

Every dataset directory holds:

  samples.tsv                   one row per sample: condition, peaks file, peak statistics
  genes.tsv                     protein-coding genes, 0-based half-open, with their TSS
  expression.tsv                gene x sample expression matrix
  peaks/{sample}.narrowPeak.gz  open chromatin peaks on the canonical chromosomes
  dataset.yaml                  genome, assays, units and the source of every file

Usage:
  python fidelity_data.py encode  --config config_encode.yaml --encode-dir ~/data/.../encode
  python fidelity_data.py epi1000 --epi-dir ~/data/.../epi1000 --replicates epi1000_replicates.yaml
"""
import argparse
import gzip
import os
import re
import sys
import urllib.request

import pandas as pd
import yaml

CANONICAL_CHROMS = [f"chr{c}" for c in [*range(1, 23), "X", "Y"]]
NARROWPEAK_COLUMNS = ["chrom", "start", "end", "name", "score", "strand",
                      "signal", "p", "q", "summit"]
GENE_COLUMNS = ["gene_id", "gene_name", "gene_type", "chrom", "start", "end", "strand", "tss"]
SAMPLE_COLUMNS = ["sample", "condition", "assay", "peaks", "n_peaks", "peak_bp",
                  "median_peak_width", "qc"]

ENCODE_URL = "https://www.encodeproject.org/files/{acc}/@@download/{acc}.{ext}"
GENCODE_GTF = "gencode.v46.basic.annotation.gtf.gz"

ROADMAP = "https://egg2.wustl.edu/roadmap/data"
ROADMAP_RPKM = f"{ROADMAP}/byDataType/rna/expression/57epigenomes.RPKM.pc.gz"
ROADMAP_GENES = f"{ROADMAP}/byDataType/rna/expression/Ensembl_v65.Gencode_v10.ENSG.gene_info"
ROADMAP_DNASE_DIR = f"{ROADMAP}/byFileType/peaks/consolidated/narrowPeak/"
ROADMAP_DNASE = ROADMAP_DNASE_DIR + "{eid}-DNase.macs2.narrowPeak.gz"
ROADMAP_GENE_INFO_COLUMNS = ["gene_id", "chrom", "start", "end", "strand", "gene_type",
                             "gene_name", "description"]


def download(url, path):
    """Fetch *url* into *path* unless it is there; written under a temporary
    name and renamed, so an interrupted download never looks complete."""
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".part"
    print(f"  downloading {url}", file=sys.stderr)
    req = urllib.request.Request(url, headers={"User-Agent": "segmentations"})
    with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    os.replace(tmp, path)
    return path


def read_narrowpeak(path):
    """Peaks of a narrowPeak / ENCODE bed narrowPeak file on the canonical
    chromosomes, sorted by position."""
    df = pd.read_csv(path, sep="\t", header=None, comment="#",
                     usecols=range(len(NARROWPEAK_COLUMNS)), names=NARROWPEAK_COLUMNS)
    df = df[df["chrom"].isin(CANONICAL_CHROMS)].copy()
    df["chrom"] = pd.Categorical(df["chrom"], categories=CANONICAL_CHROMS, ordered=True)
    df = df.sort_values(["chrom", "start", "end"]).reset_index(drop=True)
    df["chrom"] = df["chrom"].astype(str)
    return df


def peak_stats(peaks):
    """Number of peaks, bp they cover (overlaps merged) and median width."""
    if peaks.empty:
        return {"n_peaks": 0, "peak_bp": 0, "median_peak_width": 0}
    bp = 0
    for _, g in peaks.groupby("chrom", sort=False):
        cur_s = cur_e = None
        for s, e in zip(g["start"].to_numpy(), g["end"].to_numpy()):
            if cur_e is None or s > cur_e:
                if cur_e is not None:
                    bp += cur_e - cur_s
                cur_s, cur_e = s, e
            else:
                cur_e = max(cur_e, e)
        bp += cur_e - cur_s
    return {"n_peaks": len(peaks), "peak_bp": int(bp),
            "median_peak_width": int((peaks["end"] - peaks["start"]).median())}


def _gene_table(df):
    """Canonical-chromosome genes with their TSS, one row per gene ID."""
    df = df[df["chrom"].isin(CANONICAL_CHROMS)].copy()
    df["tss"] = df["start"].where(df["strand"] == "+", df["end"] - 1)
    df = df.drop_duplicates("gene_id")
    df["chrom"] = pd.Categorical(df["chrom"], categories=CANONICAL_CHROMS, ordered=True)
    df = df.sort_values(["chrom", "start", "end"]).reset_index(drop=True)
    df["chrom"] = df["chrom"].astype(str)
    return df[GENE_COLUMNS]


def load_gencode_genes(gtf_path, gene_type="protein_coding"):
    """Genes of a GENCODE GTF of one *gene_type*, IDs without their version.
    The PAR copies on chrY (`_PAR_Y` IDs) are dropped, the chrX one is kept."""
    rows = []
    with gzip.open(gtf_path, "rt") if gtf_path.endswith(".gz") else open(gtf_path) as f:
        for line in f:
            if line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 9 or cols[2] != "gene":
                continue
            attrs = dict(re.findall(r'(\S+) "([^"]*)"', cols[8]))
            gid = attrs.get("gene_id", "")
            if gid.endswith("_PAR_Y") or attrs.get("gene_type") != gene_type:
                continue
            rows.append((gid.split(".")[0], attrs.get("gene_name", ""), attrs["gene_type"],
                         cols[0], int(cols[3]) - 1, int(cols[4]), cols[6]))
    return _gene_table(pd.DataFrame(rows, columns=GENE_COLUMNS[:-1]))


def load_encode_expression(path, column="TPM"):
    """Gene expression of an ENCODE RSEM gene quantification, indexed by the
    gene ID without its version; spike-ins and `_PAR_Y` copies are dropped."""
    df = pd.read_csv(path, sep="\t", usecols=["gene_id", column], dtype={"gene_id": str})
    df = df[df["gene_id"].str.startswith("ENSG") & ~df["gene_id"].str.endswith("_PAR_Y")]
    s = df.set_index(df["gene_id"].str.split(".").str[0])[column].astype(float)
    return s.groupby(level=0).max()


def load_roadmap_genes(path, gene_type="protein_coding"):
    """Genes of the Roadmap Ensembl v65 gene info table (1-based, strand +-1,
    chromosomes without the chr prefix) in the GENCODE layout of load_gencode_genes()."""
    # Rows are ragged: some carry 10 fields with an empty name and NA tail,
    # the first six are the same in all of them.
    extra = ["extra1", "extra2"]
    df = pd.read_csv(path, sep="\t", header=None, names=ROADMAP_GENE_INFO_COLUMNS + extra,
                     dtype={"chrom": str, "gene_name": str}, keep_default_na=False,
                     na_values={"start": ["NA"], "end": ["NA"]})
    df = df.drop(columns=extra)
    df = df[df["gene_type"] == gene_type].copy()
    df["gene_name"] = df["gene_name"].where(df["gene_name"] != "", df["gene_id"])
    df["chrom"] = "chr" + df["chrom"].replace({"MT": "M"})
    df["start"] = df["start"] - 1
    df["strand"] = df["strand"].map({1: "+", -1: "-"})
    return _gene_table(df)


def load_roadmap_expression(path):
    """Roadmap RPKM matrix, gene x epigenome, without the universal reference E000.

    Every data row ends with a tab the header lacks; read as is, pandas would
    take the gene IDs for the index and shift every epigenome by a column, so
    the columns are pinned to the header.
    """
    header = pd.read_csv(path, sep="\t", nrows=0).columns.tolist()
    df = pd.read_csv(path, sep="\t", usecols=header, index_col=False)
    df = df.set_index(header[0])
    df.index.name = "gene_id"
    return df.drop(columns=[c for c in df.columns if c == "E000"])


def roadmap_dnase_eids(listing_html):
    """Epigenomes with a consolidated DNase MACS2 narrowPeak in the Roadmap directory listing."""
    return sorted(set(re.findall(r"(E\d{3})-DNase\.macs2\.narrowPeak\.gz", listing_html)))


def epi1000_conditions(replicate_groups, eids):
    """Condition of every epigenome: its replicate group, or the epigenome itself."""
    group_of = {e: g for g, info in replicate_groups.items() for e in info["eids"]}
    return {e: group_of.get(e, e) for e in eids}


def write_dataset(outdir, samples, genes, expression, peaks, meta):
    """Write the dataset layout of the module docstring into *outdir*.

    *samples* is a DataFrame with sample, condition, assay and qc; *peaks* maps
    every sample to its read_narrowpeak() table; *expression* is gene x sample.
    Genes without an expression value are dropped from both tables.
    """
    os.makedirs(os.path.join(outdir, "peaks"), exist_ok=True)
    order = list(samples["sample"])
    expression = expression.reindex(columns=order)
    genes = genes[genes["gene_id"].isin(expression.dropna().index)].reset_index(drop=True)
    expression = expression.loc[genes["gene_id"]]

    rows = []
    for _, s in samples.iterrows():
        rel = os.path.join("peaks", f"{s['sample']}.narrowPeak.gz")
        peaks[s["sample"]].to_csv(os.path.join(outdir, rel), sep="\t", header=False,
                                  index=False, compression="gzip")
        rows.append({**s.to_dict(), "peaks": rel, **peak_stats(peaks[s["sample"]])})
    samples = pd.DataFrame(rows)
    samples = samples[SAMPLE_COLUMNS + [c for c in samples.columns if c not in SAMPLE_COLUMNS]]

    samples.to_csv(os.path.join(outdir, "samples.tsv"), sep="\t", index=False)
    genes.to_csv(os.path.join(outdir, "genes.tsv"), sep="\t", index=False)
    expression.to_csv(os.path.join(outdir, "expression.tsv"), sep="\t", float_format="%.4f")
    meta = {**meta, "n_samples": len(samples), "n_genes": len(genes),
            "conditions": int(samples["condition"].nunique())}
    with open(os.path.join(outdir, "dataset.yaml"), "w") as f:
        yaml.safe_dump(meta, f, sort_keys=False)
    print(f"{meta['name']}: {len(samples)} samples, {meta['conditions']} conditions, "
          f"{len(genes)} genes -> {outdir}", file=sys.stderr)
    return samples


def build_encode(config_path, encode_dir, outdir=None, gtf=None, include_low_frip=False):
    """ENCODE RNA-seq + ATAC-seq dataset from config_encode.yaml.

    The RNA-seq and ATAC-seq files are the ones the Snakemake pipeline already
    downloads into {encode_dir}/{ds}/; a missing one is fetched from ENCODE.
    """
    with open(config_path) as f:
        datasets = yaml.safe_load(f)["datasets"]
    outdir = outdir or os.path.join(encode_dir, "fidelity")
    gtf = gtf or os.path.join(encode_dir, GENCODE_GTF)

    samples, expr, peaks, sources = [], {}, {}, {}
    for ds, cfg in datasets.items():
        if not (cfg.get("rnaseq") and cfg.get("atac")):
            continue
        low_frip = bool(cfg.get("atac_low_frip"))
        if low_frip and not include_low_frip:
            print(f"  {ds}: skipped, ATAC-seq fails the ENCODE FRiP audit", file=sys.stderr)
            continue
        rna = download(ENCODE_URL.format(acc=cfg["rnaseq"], ext="tsv"),
                       os.path.join(encode_dir, ds, f"rnaseq_{cfg['rnaseq']}.tsv"))
        atac = download(ENCODE_URL.format(acc=cfg["atac"], ext="bed.gz"),
                        os.path.join(encode_dir, ds, f"atac_{cfg['atac']}.bed.gz"))
        expr[ds] = load_encode_expression(rna)
        peaks[ds] = read_narrowpeak(atac)
        samples.append({"sample": ds, "condition": cfg.get("cell", ds), "assay": "ATAC-seq",
                        "qc": "low_frip" if low_frip else "pass"})
        sources[ds] = {"rnaseq": cfg["rnaseq"], "atac": cfg["atac"]}

    meta = {"name": "encode", "genome": "hg38", "open_chromatin": "ATAC-seq",
            "expression_unit": "TPM", "gene_annotation": os.path.basename(gtf),
            "gene_type": "protein_coding", "sources": sources}
    return write_dataset(outdir, pd.DataFrame(samples), load_gencode_genes(gtf),
                         pd.DataFrame(expr), peaks, meta)


def build_epi1000(epi_dir, replicates_path, outdir=None, names=None):
    """Roadmap RNA-seq + DNase-seq dataset over the epigenomes of names.txt.

    Downloads go to {epi_dir}/fidelity_downloads/, so a rebuild reuses them.
    """
    outdir = outdir or os.path.join(epi_dir, "fidelity")
    dl = os.path.join(epi_dir, "fidelity_downloads")
    if names is None:
        with open(os.path.join(epi_dir, "names.txt")) as f:
            names = [l.strip() for l in f if l.strip()]
    with open(replicates_path) as f:
        replicate_groups = yaml.safe_load(f)["epi1000replicates"]

    rpkm = load_roadmap_expression(download(ROADMAP_RPKM, os.path.join(dl, os.path.basename(ROADMAP_RPKM))))
    genes = load_roadmap_genes(download(ROADMAP_GENES, os.path.join(dl, os.path.basename(ROADMAP_GENES))))
    with open(download(ROADMAP_DNASE_DIR, os.path.join(dl, "dnase_narrowPeak_index.html"))) as f:
        dnase = set(roadmap_dnase_eids(f.read()))

    eids = sorted(e for e in set(names) if e in rpkm.columns and e in dnase)
    print(f"  {len(eids)} of {len(set(names))} epigenomes have RNA-seq and DNase-seq", file=sys.stderr)
    conditions = epi1000_conditions(replicate_groups, eids)

    meta_path = os.path.join(epi_dir, "EID_metadata.tab")
    eid_meta = (pd.read_csv(meta_path, sep="\t", index_col="EID")
                if os.path.exists(meta_path) else pd.DataFrame())
    samples, peaks, sources = [], {}, {}
    for e in eids:
        url = ROADMAP_DNASE.format(eid=e)
        peaks[e] = read_narrowpeak(download(url, os.path.join(dl, os.path.basename(url))))
        row = {"sample": e, "condition": conditions[e], "assay": "DNase-seq", "qc": "pass"}
        if e in eid_meta.index:
            row.update({"name": eid_meta.at[e, "STD_NAME"], "group": eid_meta.at[e, "GROUP"],
                        "anatomy": eid_meta.at[e, "ANATOMY"]})
        samples.append(row)
        sources[e] = {"rnaseq": ROADMAP_RPKM, "dnase": url}

    meta = {"name": "epi1000", "genome": "hg19", "open_chromatin": "DNase-seq",
            "expression_unit": "RPKM", "gene_annotation": os.path.basename(ROADMAP_GENES),
            "gene_type": "protein_coding", "sources": sources}
    return write_dataset(outdir, pd.DataFrame(samples), genes, rpkm, peaks, meta)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="dataset", required=True)
    e = sub.add_parser("encode", help="ENCODE RNA-seq + ATAC-seq")
    e.add_argument("--config", required=True, help="config_encode.yaml")
    e.add_argument("--encode-dir", required=True, help="ENCODE pipeline working directory")
    e.add_argument("--outdir", help="default: {encode-dir}/fidelity")
    e.add_argument("--gtf", help=f"default: {{encode-dir}}/{GENCODE_GTF}")
    e.add_argument("--include-low-frip", action="store_true",
                   help="keep datasets whose ATAC-seq fails the ENCODE FRiP audit")
    r = sub.add_parser("epi1000", help="Roadmap RNA-seq + DNase-seq")
    r.add_argument("--epi-dir", required=True, help="1000 epigenomes working directory with names.txt")
    r.add_argument("--replicates", required=True, help="epi1000_replicates.yaml")
    r.add_argument("--outdir", help="default: {epi-dir}/fidelity")
    a = p.parse_args(argv)
    if a.dataset == "encode":
        build_encode(a.config, os.path.expanduser(a.encode_dir), a.outdir, a.gtf, a.include_low_frip)
    else:
        build_epi1000(os.path.expanduser(a.epi_dir), a.replicates, a.outdir)


if __name__ == "__main__":
    main()
