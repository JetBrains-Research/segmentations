import sys
import os
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts", "analysis")))
import summary_plots


def test_state_palette_numbered_states_tab20():
    states = ["1", "2", "10", "11", "12", "E1", "E2", "E10", "E11", "E12"]
    palette = summary_plots.state_palette(states)
    cmap = plt.get_cmap("tab20")

    def expected_hex(num):
        r, g, b = cmap((num - 1) % 20)[:3]
        return "#{:02x}{:02x}{:02x}".format(int(r * 255), int(g * 255), int(b * 255))

    for num in [1, 2, 10, 11, 12]:
        assert palette[str(num)] == expected_hex(num)
        assert palette[f"E{num}"] == expected_hex(num)

    # State 10, 11, 12 should not have the same color as State 1
    assert palette["11"] != palette["1"]
    assert palette["12"] != palette["1"]
    assert palette["E11"] != palette["E1"]
    assert palette["E12"] != palette["E1"]


def test_unknown_state_handling(tmp_path):
    states = ["Tss", "Tx", "Quies", "Unknown"]
    sorted_states = summary_plots.sort_states(states)
    assert sorted_states[-1] == "Unknown"
    assert sorted_states[0] == "Tss"

    palette = summary_plots.state_palette(states)
    assert "Unknown" in palette
    assert palette["Unknown"] == "#000000"

    coverages = {
        "dataset_a": {"Tss": 0.2, "Tx": 0.3, "Quies": 0.5},
        "dataset_b": {"Tss": 0.1, "Tx": 0.2, "Quies": 0.6, "Unknown": 0.1},
    }
    outfile = str(tmp_path / "composition_test.pdf")
    summary_plots._stacked_composition_chart(
        coverages, ["dataset_a", "dataset_b"], "Test Composition", outfile
    )
    assert os.path.exists(outfile)


def test_plot_method_composition_with_custom_title(tmp_path):
    # Mock reference bed file
    bed_path = tmp_path / "ref_chromhmm.bed"
    with open(bed_path, "w") as f:
        f.write("chr1\t0\t1000\tTss\t0\t.\t0\t1000\t255,0,0\n")
        f.write("chr1\t1000\t5000\tQuies\t0\t.\t1000\t5000\t220,220,220\n")

    outfile = str(tmp_path / "method_composition.pdf")
    summary_plots.run_summary_plots(
        datasets=["test_ds"],
        cells=["test_cell"],
        workdir=str(tmp_path),
        ref_paths=[str(bed_path)],
        methods=["ref"],
        method_composition_outfile=outfile,
        method_composition_title="State composition per method — mean across datasets (ChIP-seq)",
    )
    assert os.path.exists(outfile)


def test_plot_per_dataset_method_composition_reference(tmp_path):
    ds_dir = tmp_path / "ds1"
    ds_dir.mkdir()
    bed_path = ds_dir / "ENCFF123_chromhmm.bed"
    with open(bed_path, "w") as f:
        f.write("chr1\t0\t1000\tTss\t0\t.\t0\t1000\t255,0,0\n")
        f.write("chr1\t1000\t5000\tQuies\t0\t.\t1000\t5000\t220,220,220\n")

    outdir = str(tmp_path / "out")
    summary_plots.run_summary_plots(
        datasets=["ds1"],
        cells=["Cell1"],
        workdir=str(tmp_path),
        ref_paths=[str(bed_path)],
        method_ds_composition_outdir=outdir,
    )
    ref_file = os.path.join(outdir, "method_ds_composition_reference.pdf")
    assert os.path.exists(ref_file)


def test_plot_reference_distribution(tmp_path):
    # Mock similarity matrix TSVs
    matrix_content = "cell\tCellA\tCellB\nCellA\t1.0\t0.8\nCellB\t0.8\t1.0\n"
    comp_file = tmp_path / "comp.tsv"
    kappa_file = tmp_path / "kappa.tsv"
    jaccard_file = tmp_path / "jaccard.tsv"

    for f in [comp_file, kappa_file, jaccard_file]:
        with open(f, "w") as fp:
            fp.write(matrix_content)

    outfile = str(tmp_path / "similarity_distribution.pdf")
    summary_plots.run_summary_plots(
        ref_comp_matrix=str(comp_file),
        ref_kappa_matrix=str(kappa_file),
        ref_jaccard_matrix=str(jaccard_file),
        ref_dist_outfile=outfile,
    )
    assert os.path.exists(outfile)


def test_plot_method_similarity_distribution(tmp_path):
    method_dir = tmp_path / "chromhmm"
    method_dir.mkdir()
    matrix_content = "\tds1:chromhmm\tds2:chromhmm\nds1:chromhmm\t1.0\t0.75\nds2:chromhmm\t0.75\t1.0\n"
    for filename in ["composition_similarity_matrix.tsv", "kappa_matrix.tsv", "jaccard_similarity_matrix.tsv"]:
        with open(method_dir / filename, "w") as f:
            f.write(matrix_content)

    outfile = str(tmp_path / "method_sim.pdf")
    summary_plots._plot_method_similarity_distribution(
        methods=["chromhmm"],
        inter_ds_dir=str(tmp_path),
        outfile=outfile,
    )
    assert os.path.exists(outfile)


def test_plot_replicate_consistency_bars(tmp_path):
    ds1_dir = tmp_path / "ds1"
    ds1_dir.mkdir()
    comp_table = ds1_dir / "comparison_table.tsv"
    with open(comp_table, "w") as f:
        f.write("method\tdisplay_name\treplicate\tkappa_rep1_vs_rep2\tjaccard_rep1_vs_rep2\n")
        f.write("chromhmm_default\tChromHMM\t\t0.85\t0.80\n")

    outdir = str(tmp_path / "out")
    summary_plots._plot_rep_consistency(
        datasets=["ds1"],
        methods_dirs=[str(ds1_dir)],
        outdir=outdir,
    )
    assert os.path.exists(os.path.join(outdir, "rep_consistency_kappa_rep1_vs_rep2.pdf"))
    assert os.path.exists(os.path.join(outdir, "rep_consistency_jaccard_rep1_vs_rep2.pdf"))


def test_collect_per_state_metrics_keeps_pooled_vs_ref(tmp_path):
    comp_dir = tmp_path / "ds1" / "comparison"
    comp_dir.mkdir(parents=True)
    with open(comp_dir / "per_state_metrics.tsv", "w") as f:
        f.write("seg1\tseg2\tstate\tkappa\tjaccard\n")
        f.write("ENCFF000AAA\tchromhmm_default\tTssA\t0.8\t0.7\n")
        f.write("ENCFF000AAA\tchromhmm_default_rep1\tTssA\t0.6\t0.5\n")
        f.write("kmeans_omni\tENCFF000AAA\tTssA\t0.4\t0.3\n")
        f.write("chromhmm_default\tkmeans_omni\tTssA\t0.2\t0.1\n")

    df = summary_plots._collect_per_state_metrics(
        ["ds1"], [str(tmp_path / "ds1")], "jaccard")
    assert sorted(df["method"]) == ["chromhmm_default", "kmeans_omni"]
    assert df.set_index("method").loc["kmeans_omni", "kappa"] == 0.4


def test_2way_scatter_labels(tmp_path, monkeypatch):
    import pandas as pd
    x_data = pd.DataFrame({"ds1": [50.0, 60.0]}, index=["ref", "chromhmm_default"])
    y_data = pd.DataFrame({"ds1": [40.0, 70.0]}, index=["ref", "chromhmm_default"])
    outfile = str(tmp_path / "test_2way.pdf")

    captured_labels = {}
    orig_save = summary_plots.save_fig

    def mock_save_fig(fig, outpath, **kwargs):
        ax = fig.axes[0]
        captured_labels["xlabel"] = ax.get_xlabel()
        captured_labels["ylabel"] = ax.get_ylabel()
        orig_save(fig, outpath, **kwargs)

    monkeypatch.setattr(summary_plots, "save_fig", mock_save_fig)

    summary_plots._plot_2way_scatter(
        x_data, y_data,
        "Test Title",
        "Expressed gene bodies bp overlap (Sensitivity, %)",
        "Tx state bp overlap (Precision, %)",
        outfile
    )
    assert os.path.exists(outfile)
    assert captured_labels["xlabel"] == "Expressed gene bodies bp overlap (Sensitivity, %)"
    assert captured_labels["ylabel"] == "Tx state bp overlap (Precision, %)"


def test_plot_composition_with_functional_sweep_fallback(tmp_path):
    ds_dir = tmp_path / "ds1"
    sweep_dir = ds_dir / "functional_chr1_sweep"
    chromhmm_dir = sweep_dir / "chromhmm_default" / "0.0001" / "model"
    chromhmm_dir.mkdir(parents=True)
    bed_path = chromhmm_dir / "Cell1_15_dense_matched.bed"
    with open(bed_path, "w") as f:
        f.write("chr1\t0\t1000\tTss\t0\t.\t0\t1000\t255,0,0\n")
        f.write("chr1\t1000\t5000\tQuies\t0\t.\t1000\t5000\t220,220,220\n")

    ref_path = sweep_dir / "ENCFF001_chromhmm_chr1.bed"
    with open(ref_path, "w") as f:
        f.write("chr1\t0\t1000\tTss\t0\t.\t0\t1000\t255,0,0\n")
        f.write("chr1\t1000\t5000\tQuies\t0\t.\t1000\t5000\t220,220,220\n")

    outdir = str(tmp_path / "out")
    summary_plots.run_summary_plots(
        datasets=["ds1"],
        cells=["Cell1"],
        workdir=str(tmp_path),
        ref_paths=[str(ref_path)],
        ref_labels=["Cell1"],
        methods=summary_plots.INTER_DS_METHODS,
        nstates=15,
        match_method="matched",
        ref_composition_outfile=os.path.join(outdir, "ref_comp.pdf"),
        method_ds_composition_outdir=outdir,
        all_methods_composition_outdir=outdir,
        method_composition_outfile=os.path.join(outdir, "method_comp.pdf"),
    )
    assert os.path.exists(os.path.join(outdir, "ref_comp.pdf"))
    assert os.path.exists(os.path.join(outdir, "method_ds_composition_chromhmm_default.pdf"))
    assert os.path.exists(os.path.join(outdir, "ds_composition_ds1.pdf"))
    assert os.path.exists(os.path.join(outdir, "method_comp.pdf"))


def test_plot_sweep_composition(tmp_path):
    ds_dir = tmp_path / "ds1"
    sweep_dir = ds_dir / "functional_chr1_sweep"
    chromhmm_dir = sweep_dir / "chromhmm_default" / "0.0001" / "model"
    chromhmm_dir.mkdir(parents=True)
    bed_path = chromhmm_dir / "Cell1_15_dense_matched.bed"
    with open(bed_path, "w") as f:
        f.write("chr1\t0\t1000\tTss\t0\t.\t0\t1000\t255,0,0\n")
        f.write("chr1\t1000\t5000\tQuies\t0\t.\t1000\t5000\t220,220,220\n")

    omni_dir = sweep_dir / "omni" / "0.05"
    omni_dir.mkdir(parents=True)
    bed_omni = omni_dir / "omni_kmeans_states_matched.bed"
    with open(bed_omni, "w") as f:
        f.write("chr1\t0\t1000\tTss\t0\t.\t0\t1000\t255,0,0\n")
        f.write("chr1\t1000\t5000\tQuies\t0\t.\t1000\t5000\t220,220,220\n")

    outdir = tmp_path / "out"
    outdir.mkdir()
    single_out = str(outdir / "sweep_comp_chromhmm.pdf")
    summary_plots.plot_sweep_composition(
        datasets=["ds1"],
        cells=["Cell1"],
        workdir=str(tmp_path),
        nstates=15,
        method_key="chromhmm_default",
        method_label="Default ChromHMM",
        thresholds=[0.0001],
        outfile=single_out,
    )
    assert os.path.exists(single_out)

    multi_out = str(outdir / "sweep_comp_all.pdf")
    summary_plots.plot_all_methods_sweep_composition(
        datasets=["ds1"],
        cells=["Cell1"],
        workdir=str(tmp_path),
        nstates=15,
        methods_config=[
            ("chromhmm_default", "Default ChromHMM", [0.0001]),
            ("kmeans_omni", "OmniPeak KMeans", [0.05]),
        ],
        outfile=multi_out,
    )
    assert os.path.exists(multi_out)


def test_summary_ranking_and_benchmarks(tmp_path, monkeypatch):
    import json
    import pandas as pd
    import numpy as np
    with open("summary.ipynb") as f:
        nb = json.load(f)

    env = {}
    for i in [2, 3, 4, 13, 17, 18, 19]:
        exec("".join(nb["cells"][i]["source"]), env)

    env["AXIS_WEIGHTS"] = {"replicates": 2}

    df_evidence = pd.DataFrame([
        {"Method": "reference", "Axis": "replicates", "Dataset": "encode", "Cell": "encode:pooled", "Value": 0.5, "score": 0.5},
        {"Method": "chromhmm_default", "Axis": "replicates", "Dataset": "encode", "Cell": "encode:pooled", "Value": 0.8, "score": 1.0},
        {"Method": "kmeans_omni", "Axis": "replicates", "Dataset": "encode", "Cell": "encode:pooled", "Value": 0.6, "score": 0.0},
        {"Method": "chromhmm_default", "Axis": "entropy", "Dataset": "encode", "Cell": "encode:pooled", "Value": 0.2, "score": 0.0},
        {"Method": "kmeans_omni", "Axis": "entropy", "Dataset": "encode", "Cell": "encode:pooled", "Value": 0.05, "score": 1.0},
    ])

    table_scores = env["axis_scores"](df_evidence)
    axis_feats = env["axis_features"](df_evidence)
    # entropy favors lower values, so it must be flipped (1 - value)
    assert np.isclose(axis_feats.loc["chromhmm_default", "entropy"], 0.8)
    assert np.isclose(axis_feats.loc["kmeans_omni", "entropy"], 0.95)
    # replicates favors higher values, so it remains unchanged
    assert np.isclose(axis_feats.loc["chromhmm_default", "replicates"], 0.8)
    assert np.isclose(axis_feats.loc["kmeans_omni", "replicates"], 0.6)

    # 1) Rank scores based summary ranking
    ranking_indiv = env["summary_ranking"](df_evidence, [env["REFERENCE"], "chromhmm_default", "kmeans_omni"], table_scores)
    # ENCODE reference must be excluded
    assert env["REFERENCE"] not in ranking_indiv.index
    # chromhmm_default: (1.0 * 2 + 0.0 * 1) / 3 = 2/3
    # kmeans_omni: (0.0 * 2 + 1.0 * 1) / 3 = 1/3
    assert np.isclose(ranking_indiv.loc["chromhmm_default", "Score"], 2.0 / 3.0)
    assert np.isclose(ranking_indiv.loc["kmeans_omni", "Score"], 1.0 / 3.0)

    # 2) Feature based summary ranking (benchmarks)
    benchmarks_indiv = env["summary_ranking"](df_evidence, [env["REFERENCE"], "chromhmm_default", "kmeans_omni"], axis_feats)
    # ENCODE reference must be excluded
    assert env["REFERENCE"] not in benchmarks_indiv.index
    # chromhmm_default: (0.8 * 2 + 0.8 * 1) / 3 = 0.8
    # kmeans_omni: (0.6 * 2 + 0.95 * 1) / 3 = 2.15 / 3
    assert np.isclose(benchmarks_indiv.loc["chromhmm_default", "Score"], 0.80)
    assert np.isclose(benchmarks_indiv.loc["kmeans_omni", "Score"], 2.15 / 3.0)

    # 3) Uniform weights based summary ranking
    ranking_indiv_uni = env["summary_ranking"](df_evidence, [env["REFERENCE"], "chromhmm_default", "kmeans_omni"], table_scores, axis_weights={})
    assert env["REFERENCE"] not in ranking_indiv_uni.index
    # chromhmm_default: (1.0 * 1 + 0.0 * 1) / 2 = 0.5
    # kmeans_omni: (0.0 * 1 + 1.0 * 1) / 2 = 0.5
    assert np.isclose(ranking_indiv_uni.loc["chromhmm_default", "Score"], 0.5)
    assert np.isclose(ranking_indiv_uni.loc["kmeans_omni", "Score"], 0.5)

    # Output figures verification
    saved_titles = {}
    orig_save_fig = env["utils"].save_fig
    def mock_save_fig(fig, path, *args, **kwargs):
        saved_titles[path] = fig.axes[0].get_title()
        return orig_save_fig(fig, path, *args, **kwargs)
    monkeypatch.setattr(env["utils"], "save_fig", mock_save_fig)

    out_rank_indiv = str(tmp_path / "ranking_all_individual.pdf")
    env["plot_ranking"](ranking_indiv, table_scores, "individual", out_rank_indiv, xlabel="Summary rank score")
    assert os.path.exists(out_rank_indiv)
    assert saved_titles[out_rank_indiv] == "Summary ranks of the individual models"

    out_rank_joint = str(tmp_path / "ranking_all_joint.pdf")
    env["plot_ranking"](ranking_indiv, table_scores, "joint", out_rank_joint, xlabel="Summary rank score")
    assert os.path.exists(out_rank_joint)
    assert saved_titles[out_rank_joint] == "Summary ranks of the joint models"

    out_rank_indiv_uni = str(tmp_path / "ranking_all_individual_uni.pdf")
    env["plot_ranking"](ranking_indiv_uni, table_scores, "individual", out_rank_indiv_uni, xlabel="Summary rank score")
    assert os.path.exists(out_rank_indiv_uni)
    assert saved_titles[out_rank_indiv_uni] == "Summary ranks of the individual models"

    out_rank_joint_uni = str(tmp_path / "ranking_all_joint_uni.pdf")
    env["plot_ranking"](ranking_indiv_uni, table_scores, "joint", out_rank_joint_uni, xlabel="Summary rank score")
    assert os.path.exists(out_rank_joint_uni)
    assert saved_titles[out_rank_joint_uni] == "Summary ranks of the joint models"


def test_plot_replicate_family_heatmaps(tmp_path):
    import json
    import pandas as pd
    with open("summary.ipynb") as f:
        nb = json.load(f)

    env = {}
    for i in [2, 3, 4, 7, 8, 9, 10, 18]:
        exec("".join(nb["cells"][i]["source"]), env)

    df_families = pd.DataFrame([
        {"Dataset": "encode", "Method": "chromhmm_default", "Metric": "Jaccard", "Family": "Promoter", "Value": 0.8},
        {"Dataset": "encode", "Method": "kmeans_omni", "Metric": "Jaccard", "Family": "Promoter", "Value": 0.6},
        {"Dataset": "encode", "Method": "chromhmm_default", "Metric": "Kappa", "Family": "Promoter", "Value": 0.7},
        {"Dataset": "encode", "Method": "kmeans_omni", "Metric": "Kappa", "Family": "Promoter", "Value": 0.5},
    ])
    written = env["plot_replicate_family_heatmaps"](df_families, str(tmp_path))
    assert "agreement_replicates_per_state_families_jaccard.pdf" in written
    assert "agreement_replicates_per_state_families_kappa.pdf" in written
    assert os.path.exists(tmp_path / "agreement_replicates_per_state_families_jaccard.pdf")
    assert os.path.exists(tmp_path / "agreement_replicates_per_state_families_kappa.pdf")


def test_method_color_omnipeak_kmeans_consistency():
    import utils
    # Individual models match their binarization colors
    assert utils.method_color("chromhmm_omni") == utils.BIN_COLORS["omnipeak"]
    assert utils.method_color("kmeans_omni") == utils.BIN_COLORS["omnipeak"]
    assert utils.method_color("chromhmm_default") == utils.BIN_COLORS["default"]
    assert utils.method_color("chromhmm_homer") == utils.BIN_COLORS["homer"]
    assert utils.method_color("kmeans_homer") == utils.BIN_COLORS["homer"]
    assert utils.method_color("chromhmm_macs2") == utils.BIN_COLORS["macs2"]
    assert utils.method_color("kmeans_macs2") == utils.BIN_COLORS["macs2"]

    # Joint models use darker colors
    assert utils.method_color("joint_kmeans_omni") == utils.darken_color(utils.BIN_COLORS["omnipeak"])
    assert utils.method_color("joint_chromhmm") == utils.darken_color(utils.BIN_COLORS["default"])
    assert utils.method_color("joint_kmeans_homer") == utils.darken_color(utils.BIN_COLORS["homer"])
    assert utils.method_color("joint_kmeans_macs2") == utils.darken_color(utils.BIN_COLORS["macs2"])


def test_plot_replicates_vs_cross_sample_dumbbell(tmp_path):
    import pandas as pd
    df_comparisons = pd.DataFrame([
        {"Dataset": "encode", "Method": "chromhmm_default", "Comparison": "replicates", "Metric": "Kappa", "Value": 0.8},
        {"Dataset": "encode", "Method": "chromhmm_default", "Comparison": "cross_sample", "Metric": "Kappa", "Value": 0.4},
        {"Dataset": "encode", "Method": "joint_chromhmm", "Comparison": "replicates", "Metric": "Kappa", "Value": 0.85},
        {"Dataset": "encode", "Method": "joint_chromhmm", "Comparison": "cross_sample", "Metric": "Kappa", "Value": 0.45},
        {"Dataset": "sagaconf", "Method": "chromhmm_default", "Comparison": "replicates", "Metric": "Kappa", "Value": 0.75},
        {"Dataset": "sagaconf", "Method": "chromhmm_default", "Comparison": "cross_sample", "Metric": "Kappa", "Value": 0.35},
        {"Dataset": "epi1000", "Method": "chromhmm_default", "Comparison": "replicates", "Metric": "Kappa", "Value": 0.55},
        {"Dataset": "epi1000", "Method": "chromhmm_default", "Comparison": "cross_sample", "Metric": "Kappa", "Value": 0.25},
    ])

    outpath = str(tmp_path / "agreement_replicates_vs_cross_sample_kappa.pdf")
    fig, ax = summary_plots.plot_replicates_vs_cross_sample_dumbbell(
        df_comparisons, metric="Kappa", path=outpath
    )
    assert os.path.exists(outpath)
    assert ax is not None
    assert len(ax.get_xticks()) == 8

    # Backward compatibility alias test
    outpath_alias = str(tmp_path / "agreement_replicates_vs_cross_sample_kappa_alias.pdf")
    fig_alias, ax_alias = summary_plots.plot_replicates_vs_cross_sample_scatter(
        df_comparisons, metric="Kappa", path=outpath_alias
    )
    assert os.path.exists(outpath_alias)


def test_plot_replicates_vs_cross_sample_crosshair(tmp_path):
    import numpy as np
    import pandas as pd
    rows = []
    for ds, n_rep, n_cross in [("encode", 3, 20), ("sagaconf", 5, 10)]:
        for m in ["chromhmm_default", "joint_chromhmm"]:
            rows += [{"Dataset": ds, "Method": m, "Comparison": "replicates",
                      "Metric": "Kappa", "Value": v} for v in np.linspace(0.5, 0.8, n_rep)]
            rows += [{"Dataset": ds, "Method": m, "Comparison": "cross_sample",
                      "Metric": "Kappa", "Value": v} for v in np.linspace(0.1, 0.5, n_cross)]
    # Other metrics and comparisons are ignored
    rows.append({"Dataset": "encode", "Method": "chromhmm_default", "Comparison": "replicates",
                 "Metric": "AMI", "Value": 0.0})
    df_comparisons = pd.DataFrame(rows)

    spread = summary_plots.replicates_vs_cross_sample_spread(df_comparisons, metric="Kappa")
    assert len(spread) == 4
    r = spread[(spread["Dataset"] == "encode") & (spread["Method"] == "chromhmm_default")].iloc[0]
    assert r["Replicates_n"] == 3 and r["Cross_n"] == 20
    assert np.isclose(r["Replicates"], 0.65)
    assert np.isclose(r["Replicates_lo"], np.quantile(np.linspace(0.5, 0.8, 3), 0.025))
    assert np.isclose(r["Cross_hi"], np.quantile(np.linspace(0.1, 0.5, 20), 0.975))
    assert r["Replicates_lo"] < r["Replicates"] < r["Replicates_hi"]

    outpath = str(tmp_path / "agreement_replicates_vs_cross_sample_kappa_crosshair.pdf")
    fig, axes, _ = summary_plots.plot_replicates_vs_cross_sample_crosshair(
        df_comparisons, metric="Kappa", path=outpath)
    assert os.path.exists(outpath)
    # Two dataset panels and the legend column
    assert len(axes) == 3
    assert [ax.get_title() for ax in axes[:2]] == ["ENCODE", "SAGAconf"]


def test_plot_state_retention_dumbbell(tmp_path):
    import pandas as pd
    import numpy as np
    import utils

    methods = [
        utils.CHROMHMM_DEFAULT, utils.JOINT_CHROMHMM,
        utils.KMEANS_HOMER, utils.JOINT_KMEANS_HOMER,
        utils.KMEANS_MACS2, utils.JOINT_KMEANS_MACS2,
        utils.KMEANS_OMNI, utils.JOINT_KMEANS_OMNI
    ]
    families = [f for f in utils.STATE_FAMILY_ORDER if f != "Unknown"]

    pw_by_method = {}
    pb_by_method = {}
    for m in methods:
        data_w = np.full((len(families), len(families)), 0.1)
        np.fill_diagonal(data_w, 0.8)
        pw_by_method[m] = pd.DataFrame(data_w, index=families, columns=families)

        data_b = np.full((len(families), len(families)), 0.1)
        np.fill_diagonal(data_b, 0.4)
        pb_by_method[m] = pd.DataFrame(data_b, index=families, columns=families)

    outpath = str(tmp_path / "state_retention_test.pdf")
    fig, ax = summary_plots.plot_state_retention_dumbbell(
        pw_by_method, pb_by_method, path=outpath, title="State retention test"
    )
    assert os.path.exists(outpath)
    assert ax is not None
    assert len(ax.get_xticks()) == 8
    assert ax.get_ylabel() == r"State retention probability $P(A \mid A)$"
    assert ax.get_ylim() == (0.0, 1.05)


def test_plot_state_retention_figures_summary_notebook(tmp_path):
    import json
    import pandas as pd
    import numpy as np
    import utils

    with open("summary.ipynb") as f:
        nb = json.load(f)

    env = {}
    for i in [2, 3, 4, 7, 8, 9, 10, 18]:
        exec("".join(nb["cells"][i]["source"]), env)

    methods = [
        utils.CHROMHMM_DEFAULT, utils.JOINT_CHROMHMM,
        utils.KMEANS_HOMER, utils.JOINT_KMEANS_HOMER,
        utils.KMEANS_MACS2, utils.JOINT_KMEANS_MACS2,
        utils.KMEANS_OMNI, utils.JOINT_KMEANS_OMNI
    ]
    families = [f for f in utils.STATE_FAMILY_ORDER if f != "Unknown"]

    state_switch = {"p_within": {"balanced": {}}, "p_between": {"balanced": {}}}
    for ds in ["encode", "sagaconf", "epi1000"]:
        state_switch["p_within"]["balanced"][ds] = {}
        state_switch["p_between"]["balanced"][ds] = {}
        for m in methods:
            data_w = np.full((len(families), len(families)), 0.1)
            np.fill_diagonal(data_w, 0.75)
            state_switch["p_within"]["balanced"][ds][m] = pd.DataFrame(data_w, index=families, columns=families)

            data_b = np.full((len(families), len(families)), 0.1)
            np.fill_diagonal(data_b, 0.35)
            state_switch["p_between"]["balanced"][ds][m] = pd.DataFrame(data_b, index=families, columns=families)

    written = env["plot_state_retention_dumbbells"](state_switch, str(tmp_path))
    for ds in ["encode", "sagaconf", "epi1000"]:
        assert f"state_retention_dumbbell_{ds}.pdf" in written
        assert os.path.exists(tmp_path / f"state_retention_dumbbell_{ds}.pdf")

    # Within vs between with paired intervals, from the resampled summaries
    rows = []
    for m in methods:
        for f in families:
            row = {"Method": m, "Family": f, "Scheme": "bootstrap"}
            for stat, v in (("Within", 0.75), ("Between", 0.35)):
                row.update({stat: v, f"{stat}_lo": v - 0.05, f"{stat}_hi": v + 0.05, f"{stat}_se": 0.02})
            rows.append(row)
    summary = pd.DataFrame(rows)
    written = env["plot_state_retention_figures"]({"encode": summary}, {}, str(tmp_path))
    assert written == ["state_retention_encode.pdf"]
    assert os.path.exists(tmp_path / "state_retention_encode.pdf")
