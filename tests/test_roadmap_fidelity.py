import gzip
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts", "analysis")))
import roadmap_fidelity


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

GENE_INFO = ("ENSG01\t1\t1001\t2000\t1\tprotein_coding\tA\tdesc\n"
             "ENSG02\tX\t5001\t9000\t-1\tprotein_coding\tB\tdesc\n"
             "ENSG03\t2\t1\t100\t1\tlincRNA\tC\tdesc\n"
             "ENSG06\t3\t11\t20\t1\tprotein_coding\t\t\tNA\tNA\n"
             "ENSG05\tGL000192.1\t1\t100\t1\tprotein_coding\tE\tdesc\n")


def test_read_narrowpeak_keeps_canonical_sorted(tmp_path):
    df = roadmap_fidelity.read_narrowpeak(_write(tmp_path / "p.bed.gz", NARROWPEAK, gz=True))
    assert list(df["name"]) == ["p1", "p2", "p3"]
    assert list(df.columns) == roadmap_fidelity.NARROWPEAK_COLUMNS


def test_load_roadmap_genes_converts_coordinates(tmp_path):
    genes = roadmap_fidelity.load_roadmap_genes(_write(tmp_path / "gi", GENE_INFO))
    assert list(genes["gene_id"]) == ["ENSG01", "ENSG06", "ENSG02"]
    assert list(genes["chrom"]) == ["chr1", "chr3", "chrX"]
    assert list(genes["tss"]) == [1000, 10, 8999]
    assert genes.iloc[1]["gene_name"] == "ENSG06"     # a ragged row without a name


def test_load_rna_aligns_genes_and_expression(tmp_path):
    _write(tmp_path / os.path.basename(roadmap_fidelity.ROADMAP_GENES), GENE_INFO)
    _write(tmp_path / os.path.basename(roadmap_fidelity.ROADMAP_RPKM),
           # The real matrix ends every data row with a tab the header lacks
           "gene_id\tE000\tE003\tE008\nENSG02\t1\t0\t1\t\nENSG01\t1\t10\t20\t\nENSG03\t1\t5\t5\t\n", gz=True)
    genes, expr = roadmap_fidelity.load_rna(str(tmp_path))
    assert list(genes["gene_id"]) == ["ENSG01", "ENSG02"]   # ENSG06 has no RPKM, ENSG03 is lincRNA
    assert list(expr.index) == list(genes["gene_id"])
    assert list(expr.columns) == ["E003", "E008"] and expr.loc["ENSG01", "E008"] == 20


def test_roadmap_dnase_eids():
    html = ('<a href="E003-DNase.macs2.narrowPeak.gz">x</a>'
            '<a href="E003-DNase.hotspot.all.peaks.v2.bed.gz">x</a>'
            '<a href="E129-DNase.macs2.narrowPeak.gz">x</a>')
    assert roadmap_fidelity.roadmap_dnase_eids(html) == ["E003", "E129"]


def test_epi1000_conditions():
    groups = {"ESC": {"eids": ["E003", "E008"]}}
    assert roadmap_fidelity.epi1000_conditions(groups, ["E003", "E008", "E050"]) == \
        {"E003": "ESC", "E008": "ESC", "E050": "E050"}
