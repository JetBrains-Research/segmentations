#!/bin/bash
# Project root directory
ROOT=$(cd "$(dirname "$0")" && pwd)
source "$ROOT/match.sh"

# ChromHMM over peaks of the ENCODE datasets: ChromHMM LearnModel over the peak binarization
# the Snakemake pipeline wrote for KMeans ({ds}/{caller}/chromhmm_peaks/*_binary.txt.gz, rule
# binarize_peaks), so that ChromHMM and KMeans over peaks are learned from the same binary
# matrices; compared in chromhmm_bins_vs_peaks.ipynb. Pooled folders only (no replicates).
# Please ensure that snakemake part was already processed, see README.md
DIR=~/data/2026_segmentations/encode
mkdir -p "$DIR"

CHROMHMM_JAR="$DIR/ChromHMM/ChromHMM.jar"
GENOME=hg38
STATES=15
PEAKS_BIN=100
# Number of available CPUs (Linux: nproc, macOS: sysctl)
NCPU=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
# Java heap of ChromHMM: LearnModel over PEAKS_BIN=100 bins keeps forward/backward arrays per
# training thread, 4G runs out of memory with 16 threads. Override with JAVA_MEM=... bash ...
JAVA_MEM=${JAVA_MEM:-32G}

# Datasets: the ChIP-seq datasets of config_encode.yaml, without the outliers
# (uterus, thyroid_gland, neurosphere) and Mint-ChIP
DATASETS="imr90 monocytes spleen heart_right_ventricle sigmoid_colon adrenal_gland \
tibial_nerve heart_left_ventricle substantia_nigra temporal_lobe"

# ENCODE reference segmentation of a dataset
ref_bed() {
 case "$1" in
  imr90) echo "ENCFF714POQ_chromhmm.bed" ;;
  monocytes) echo "ENCFF227EMB_chromhmm.bed" ;;
  spleen) echo "ENCFF183AWD_chromhmm.bed" ;;
  heart_right_ventricle) echo "ENCFF393FJX_chromhmm.bed" ;;
  sigmoid_colon) echo "ENCFF130HAO_chromhmm.bed" ;;
  adrenal_gland) echo "ENCFF950TVI_chromhmm.bed" ;;
  tibial_nerve) echo "ENCFF771QDN_chromhmm.bed" ;;
  heart_left_ventricle) echo "ENCFF490FOH_chromhmm.bed" ;;
  substantia_nigra) echo "ENCFF675GXD_chromhmm.bed" ;;
  temporal_lobe) echo "ENCFF538HOC_chromhmm.bed" ;;
 esac
}

# Cell type name of a dataset
cell_name() {
 case "$1" in
  imr90) echo "IMR90" ;;
  monocytes) echo "Monocyte" ;;
  spleen) echo "Spleen" ;;
  heart_right_ventricle) echo "HeartRightVentricle" ;;
  sigmoid_colon) echo "SigmoidColon" ;;
  adrenal_gland) echo "AdrenalGland" ;;
  tibial_nerve) echo "TibialNerve" ;;
  heart_left_ventricle) echo "HeartLeftVentricle" ;;
  substantia_nigra) echo "SubstantiaNigra" ;;
  temporal_lobe) echo "TemporalLobe" ;;
 esac
}

for ds in $DATASETS
do
 echo "===================="; echo "$ds"
 cd "$DIR/$ds" || continue
 CELL=$(cell_name "$ds")
 for PC in homer macs2 omni
 do
  echo "~~~~~~~~~~~~~~~~~~~~"; echo "ChromHMM over peaks: $ds $PC"
  STATES_BED="$PC/${PC}_chromhmm_states.bed"

  # 1. ChromHMM over the Snakemake peak binarization. A model is kept only when its stamp
  # names this input: models from before (ChromHMM BinarizeBed -peaks) are relearned.
  BINS_DIR="$PC/chromhmm_peaks"
  STAMP="$PC/${PC}_chromhmm_states.input"
  if [[ -f "$STATES_BED" && -f "$STAMP" && "$(cat "$STAMP")" == "$BINS_DIR" ]]; then
    echo "Exists $ds/$STATES_BED"
  elif ! ls "$BINS_DIR"/*_binary.txt.gz >/dev/null 2>&1; then
    echo "No $ds/$BINS_DIR/*_binary.txt.gz, run snakemake first, skipping"
  else
    # Drop the previous model with its matching, so that a failed run leaves nothing stale behind
    rm -f "$STATES_BED" "$STAMP" "${STATES_BED%.bed}".bin_emissions.npz "${STATES_BED%.bed}"_matched.*
    # LearnModel reads every file of its input directory: link the binary files only
    TMP_DIR=$(mktemp -d)
    mkdir "$TMP_DIR/binary"
    ln -s "$DIR/$ds/$BINS_DIR"/*_binary.txt.gz "$TMP_DIR/binary/"
    if java -mx"$JAVA_MEM" -jar "$CHROMHMM_JAR" LearnModel -p "$NCPU" -b "$PEAKS_BIN" "$TMP_DIR/binary" "$TMP_DIR/model" "$STATES" "$GENOME"; then
      cp "$TMP_DIR/model/${CELL}_${STATES}_dense.bed" "$STATES_BED" 2>/dev/null || \
      cp "$TMP_DIR/model/${STATES}_dense.bed" "$STATES_BED"
      [[ -f "$STATES_BED" ]] && echo "$BINS_DIR" > "$STAMP"
    else
      echo "ERROR: ChromHMM failed for $ds $PC, see the output above"
    fi
    rm -rf "$TMP_DIR"
  fi

  # 2. Match ChromHMM over peaks to the ENCODE reference
  echo "Matching $ds $PC ChromHMM over peaks to the ENCODE reference"
  match_states "$(ref_bed "$ds")" "$STATES_BED" "$PC" "$PEAKS_BIN" "."
 done
done
