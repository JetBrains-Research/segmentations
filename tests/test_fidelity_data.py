import gzip
import os
import sys

import pandas as pd
import pytest
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts", "analysis")))
import fidelity_data as fd


def _write(path, text, gz=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with (gzip.open(path, "wt") if gz else open(path, "w")) as f:
        f.write(text)
    return str(path)


NARROWPEAK = (
    "chr2\t500\t700\tp3\t10\t.\t3.0\t5.0\t4.0\t100\n"
    "chr1\t100\t300\tp1\t10\t.\t2.0\t4.0\t3.0\t50\n"
    "chr1\t250\t400\tp2\t10\t.\t2.0\t4.0\t3.0\t50\n"
    "chrM\t0\t1000\tpm\t10\t.\t9.0\t9.0\t9.0\t10\n"
    "chr1_KI270706v1_random\t0\t50\tpr\t10\t.\t1.0\t1.0\t1.0\t10\n"
)

GTF = (
    "##description: test\n"
    'chr1\tHAVANA\tgene\t1001\t2000\t.\t+\t.\tgene_id "ENSG01.3"; gene_type "protein_coding"; gene_name "A";\n'
    'chr1\tHAVANA\ttranscript\t1001\t2000\t.\t+\t.\tgene_id "ENSG01.3"; gene_type "protein_coding"; gene_name "A";\n'
    'chr2\tHAVANA\tgene\t5001\t9000\t.\t-\t.\tgene_id "ENSG02.1"; gene_type "protein_coding"; gene_name "B";\n'
    'chr2\tHAVANA\tgene\t1\t100\t.\t+\t.\tgene_id "ENSG03.1"; gene_type "lncRNA"; gene_name "C";\n'
    'chrY\tHAVANA\tgene\t1\t100\t.\t+\t.\tgene_id "ENSG04.1_PAR_Y"; gene_type "protein_coding"; gene_name "D";\n'
    'chrX\tHAVANA\tgene\t1\t100\t.\t+\t.\tgene_id "ENSG04.1"; gene_type "protein_coding"; gene_name "D";\n'
)


def _quant(tpms):
    lines = ["gene_id\ttranscript_id(s)\tTPM\tFPKM"]
    lines += [f"{g}\tT\t{v}\t{v}" for g, v in tpms.items()]
    return "\n".join(lines) + "\n"


def test_read_narrowpeak_keeps_canonical_sorted(tmp_path):
    df = fd.read_narrowpeak(_write(tmp_path / "p.bed.gz", NARROWPEAK, gz=True))
    assert list(df["name"]) == ["p1", "p2", "p3"]
    assert list(df.columns) == fd.NARROWPEAK_COLUMNS


def test_peak_stats_merges_overlaps(tmp_path):
    df = fd.read_narrowpeak(_write(tmp_path / "p.bed", NARROWPEAK))
    st = fd.peak_stats(df)
    # chr1 100-400 merged (300 bp) + chr2 500-700 (200 bp)
    assert st == {"n_peaks": 3, "peak_bp": 500, "median_peak_width": 200}
    assert fd.peak_stats(df.iloc[:0])["n_peaks"] == 0


def test_load_gencode_genes(tmp_path):
    genes = fd.load_gencode_genes(_write(tmp_path / "g.gtf.gz", GTF, gz=True))
    assert list(genes["gene_id"]) == ["ENSG01", "ENSG02", "ENSG04"]
    a, b = genes.iloc[0], genes.iloc[1]
    assert (a["start"], a["end"], a["tss"]) == (1000, 2000, 1000)
    assert (b["strand"], b["tss"]) == ("-", 8999)
    assert genes.iloc[2]["chrom"] == "chrX"


def test_load_encode_expression_strips_versions(tmp_path):
    path = _write(tmp_path / "q.tsv", _quant({"ENSG01.3": 5.0, "ENSG04.1": 1.0,
                                              "ENSG04.1_PAR_Y": 0.0, "gSpikein_ERCC-1": 9.0,
                                              "10904": 0.0}))
    s = fd.load_encode_expression(path)
    assert s.to_dict() == {"ENSG01": 5.0, "ENSG04": 1.0}


def test_load_roadmap_genes_converts_coordinates(tmp_path):
    path = _write(tmp_path / "gi", "ENSG01\t1\t1001\t2000\t1\tprotein_coding\tA\tdesc\n"
                                   "ENSG02\tX\t5001\t9000\t-1\tprotein_coding\tB\tdesc\n"
                                   "ENSG03\t2\t1\t100\t1\tlincRNA\tC\tdesc\n"
                                   "ENSG06\t3\t11\t20\t1\tprotein_coding\t\t\tNA\tNA\n"
                                   "ENSG05\tGL000192.1\t1\t100\t1\tprotein_coding\tE\tdesc\n")
    genes = fd.load_roadmap_genes(path)
    assert list(genes["gene_id"]) == ["ENSG01", "ENSG06", "ENSG02"]
    assert list(genes["chrom"]) == ["chr1", "chr3", "chrX"]
    assert list(genes["tss"]) == [1000, 10, 8999]
    assert genes.iloc[1]["gene_name"] == "ENSG06"     # a ragged row without a name


def test_roadmap_dnase_eids():
    html = ('<a href="E003-DNase.macs2.narrowPeak.gz">x</a>'
            '<a href="E003-DNase.hotspot.all.peaks.v2.bed.gz">x</a>'
            '<a href="E129-DNase.macs2.narrowPeak.gz">x</a>')
    assert fd.roadmap_dnase_eids(html) == ["E003", "E129"]


def test_epi1000_conditions():
    groups = {"ESC": {"eids": ["E003", "E008"]}}
    assert fd.epi1000_conditions(groups, ["E003", "E008", "E050"]) == \
        {"E003": "ESC", "E008": "ESC", "E050": "E050"}


def test_build_encode(tmp_path):
    enc = tmp_path / "encode"
    cfg = {"datasets": {
        "a": {"cell": "A", "rnaseq": "R1", "atac": "P1"},
        "b": {"cell": "B", "rnaseq": "R2", "atac": "P2", "atac_low_frip": True},
        "c": {"cell": "C", "rnaseq": "R3", "atac": None},
        "d": {"cell": "D", "rnaseq": "R4", "atac": "P4"},
    }}
    config = _write(tmp_path / "config.yaml", yaml.safe_dump(cfg))
    for ds, r, p, v in [("a", "R1", "P1", 1.0), ("b", "R2", "P2", 2.0), ("d", "R4", "P4", 4.0)]:
        _write(enc / ds / f"rnaseq_{r}.tsv", _quant({"ENSG01.3": v, "ENSG02.1": 0.0}))
        _write(enc / ds / f"atac_{p}.bed.gz", NARROWPEAK, gz=True)
    gtf = _write(enc / fd.GENCODE_GTF, GTF, gz=True)

    samples = fd.build_encode(config, str(enc))
    out = enc / "fidelity"
    assert list(samples["sample"]) == ["a", "d"]
    expr = pd.read_csv(out / "expression.tsv", sep="\t", index_col=0)
    assert list(expr.columns) == ["a", "d"]
    assert list(expr.index) == ["ENSG01", "ENSG02"]       # ENSG04 has no expression
    assert expr.loc["ENSG01", "d"] == 4.0
    genes = pd.read_csv(out / "genes.tsv", sep="\t")
    assert list(genes["gene_id"]) == list(expr.index)
    s = pd.read_csv(out / "samples.tsv", sep="\t")
    assert list(s["condition"]) == ["A", "D"] and set(s["qc"]) == {"pass"}
    assert len(pd.read_csv(out / s.loc[0, "peaks"], sep="\t", header=None)) == 3
    meta = yaml.safe_load(open(out / "dataset.yaml"))
    assert (meta["genome"], meta["n_samples"], meta["expression_unit"]) == ("hg38", 2, "TPM")

    samples = fd.build_encode(config, str(enc), outdir=str(tmp_path / "all"),
                              gtf=gtf, include_low_frip=True)
    assert list(samples["sample"]) == ["a", "b", "d"]
    assert list(samples["qc"]) == ["pass", "low_frip", "pass"]


def test_build_epi1000(tmp_path):
    epi = tmp_path / "epi"
    dl = epi / "fidelity_downloads"
    _write(epi / "names.txt", "E003\nE008\nE050\nE099\n")
    _write(epi / "EID_metadata.tab", "EID\tGROUP\tSTD_NAME\tANATOMY\n"
                                     "E003\tESC\tH1 Cells\tESC\nE008\tESC\tH9 Cells\tESC\n")
    _write(dl / "57epigenomes.RPKM.pc.gz",
           # The real matrix ends every data row with a tab the header lacks
           "gene_id\tE000\tE003\tE008\tE050\nENSG01\t1\t10\t20\t0\t\nENSG02\t1\t0\t1\t5\t\n", gz=True)
    _write(dl / "Ensembl_v65.Gencode_v10.ENSG.gene_info",
           "ENSG01\t1\t1001\t2000\t1\tprotein_coding\tA\td\nENSG02\t2\t5001\t9000\t-1\tprotein_coding\tB\td\n")
    _write(dl / "dnase_narrowPeak_index.html",
           '"E003-DNase.macs2.narrowPeak.gz" "E008-DNase.macs2.narrowPeak.gz" "E099-DNase.macs2.narrowPeak.gz"')
    for e in ("E003", "E008", "E099"):
        _write(dl / f"{e}-DNase.macs2.narrowPeak.gz", NARROWPEAK, gz=True)
    replicates = _write(tmp_path / "rep.yaml", yaml.safe_dump(
        {"epi1000replicates": {"ESC": {"eids": ["E003", "E008"]}}}))

    samples = fd.build_epi1000(str(epi), replicates)
    out = epi / "fidelity"
    # E050 lacks DNase-seq, E099 lacks RNA-seq
    assert list(samples["sample"]) == ["E003", "E008"]
    s = pd.read_csv(out / "samples.tsv", sep="\t")
    assert list(s["condition"]) == ["ESC", "ESC"]
    assert list(s["name"]) == ["H1 Cells", "H9 Cells"]
    expr = pd.read_csv(out / "expression.tsv", sep="\t", index_col=0)
    assert list(expr.columns) == ["E003", "E008"] and expr.loc["ENSG01", "E008"] == 20
    meta = yaml.safe_load(open(out / "dataset.yaml"))
    assert (meta["genome"], meta["open_chromatin"], meta["conditions"]) == ("hg19", "DNase-seq", 1)
