"""Roadmap Epigenomics data for the 1000 epigenomes switches analysis (hg19):
RNA-seq RPKM of protein-coding genes and consolidated DNase-seq MACS2 narrowPeaks."""
import os
import re
import sys
import urllib.request

import pandas as pd

CANONICAL_CHROMS = [f"chr{c}" for c in [*range(1, 23), "X", "Y"]]
NARROWPEAK_COLUMNS = ["chrom", "start", "end", "name", "score", "strand",
                      "signal", "p", "q", "summit"]
GENE_COLUMNS = ["gene_id", "gene_name", "gene_type", "chrom", "start", "end", "strand", "tss"]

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


def _sort_canonical(df):
    """Rows on the canonical chromosomes, sorted by position."""
    df = df[df["chrom"].isin(CANONICAL_CHROMS)].copy()
    df["chrom"] = pd.Categorical(df["chrom"], categories=CANONICAL_CHROMS, ordered=True)
    df = df.sort_values(["chrom", "start", "end"]).reset_index(drop=True)
    df["chrom"] = df["chrom"].astype(str)
    return df


def read_narrowpeak(path):
    """Peaks of a narrowPeak file on the canonical chromosomes, sorted by position."""
    return _sort_canonical(pd.read_csv(path, sep="\t", header=None, comment="#",
                                       usecols=range(len(NARROWPEAK_COLUMNS)),
                                       names=NARROWPEAK_COLUMNS))


def load_roadmap_genes(path, gene_type="protein_coding"):
    """Genes of the Roadmap Ensembl v65 gene info table (1-based, strand +-1, chromosomes
    without the chr prefix) on the canonical chromosomes, 0-based half-open, with their TSS."""
    # Rows are ragged: some carry 10 fields with an empty name and NA tail,
    # the first six are the same in all of them.
    extra = ["extra1", "extra2"]
    df = pd.read_csv(path, sep="\t", header=None, names=ROADMAP_GENE_INFO_COLUMNS + extra,
                     dtype={"chrom": str, "gene_name": str}, keep_default_na=False,
                     na_values={"start": ["NA"], "end": ["NA"]})
    df = df[df["gene_type"] == gene_type].copy()
    df["gene_name"] = df["gene_name"].where(df["gene_name"] != "", df["gene_id"])
    df["chrom"] = "chr" + df["chrom"]
    df["start"] = df["start"] - 1
    df["strand"] = df["strand"].map({1: "+", -1: "-"})
    df["tss"] = df["start"].where(df["strand"] == "+", df["end"] - 1)
    return _sort_canonical(df.drop_duplicates("gene_id"))[GENE_COLUMNS]


def load_roadmap_expression(path):
    """Roadmap RPKM matrix, gene x epigenome, without the universal reference E000.

    Every data row ends with a tab the header lacks; read as is, pandas would
    take the gene IDs for the index and shift every epigenome by a column, so
    the columns are pinned to the header.
    """
    header = pd.read_csv(path, sep="\t", nrows=0).columns.tolist()
    df = pd.read_csv(path, sep="\t", usecols=header, index_col=False).set_index(header[0])
    df.index.name = "gene_id"
    return df.drop(columns=["E000"], errors="ignore")


def load_rna(download_dir):
    """Protein-coding genes with an RPKM value and their gene x epigenome RPKM matrix,
    in the same order; the Roadmap files are downloaded into *download_dir* once."""
    rpkm = load_roadmap_expression(
        download(ROADMAP_RPKM, os.path.join(download_dir, os.path.basename(ROADMAP_RPKM))))
    genes = load_roadmap_genes(
        download(ROADMAP_GENES, os.path.join(download_dir, os.path.basename(ROADMAP_GENES))))
    genes = genes[genes["gene_id"].isin(rpkm.index)].reset_index(drop=True)
    return genes, rpkm.loc[genes["gene_id"]]


def roadmap_dnase_eids(listing_html):
    """Epigenomes with a consolidated DNase MACS2 narrowPeak in the Roadmap directory listing."""
    return sorted(set(re.findall(r"(E\d{3})-DNase\.macs2\.narrowPeak\.gz", listing_html)))


def epi1000_conditions(replicate_groups, eids):
    """Condition of every epigenome: its replicate group, or the epigenome itself."""
    group_of = {e: g for g, info in replicate_groups.items() for e in info["eids"]}
    return {e: group_of.get(e, e) for e in eids}
