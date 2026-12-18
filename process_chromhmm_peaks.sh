#!/bin/bash
# Project root directory
ROOT=$(cd "$(dirname "$0")" && pwd)
source "$ROOT/match.sh"

# ChromHMM over peaks of the ENCODE datasets: peak calls binarized by ChromHMM BinarizeBed -peaks,
# then ChromHMM LearnModel, compared against KMeans over the same peaks in chromhmm_bins_vs_peaks.ipynb.
# Please ensure that snakemake part was already processed, see README.md
DIR=~/data/2026_segmentations/encode
mkdir -p "$DIR"

CHROMSIZES="$DIR/hg38.chrom.sizes"
CHROMHMM_JAR="$DIR/ChromHMM/ChromHMM.jar"
GENOME=hg38
STATES=15
PEAKS_BIN=100
# Number of available CPUs (Linux: nproc, macOS: sysctl)
NCPU=$(nproc 2>/dev/null || sysctl -n hw.ncpu)

# ENCODE reference segmentation of a dataset
ref_bed() {
 case "$1" in
  imr90) echo "ENCFF714POQ_chromhmm.bed" ;;
  monocytes) echo "ENCFF227EMB_chromhmm.bed" ;;
  spleen) echo "ENCFF183AWD_chromhmm.bed" ;;
 esac
}

# Cell type name of a dataset
cell_name() {
 case "$1" in
  imr90) echo "IMR90" ;;
  monocytes) echo "Monocyte" ;;
  spleen) echo "Spleen" ;;
 esac
}

# 1. ChromHMM over peaks processing
for ds in imr90 monocytes spleen
do
 echo "===================="; echo "$ds"
 cd "$DIR/$ds" || exit
 CELL=$(cell_name "$ds")
 for PC in homer macs2 omni
 do
  echo "~~~~~~~~~~~~~~~~~~~~"; echo "ChromHMM over peaks: $PC"
  TMP_DIR=$(mktemp -d)
  TABLE="$TMP_DIR/table.txt"
  CS="$TMP_DIR/chromsizes.txt"
  grep -v "_" "$CHROMSIZES" > "$CS"
  > "$TABLE"
  for M in H3K4me3 H3K27ac H3K4me1 H3K36me3 H3K9me3 H3K27me3
  do
   case "$PC" in
    omni)  P="${M}.peak" ;;
    homer) P="${M}.bed" ;;
    macs2) P="${M}.bed" ;;
   esac
   if [[ -f "$PC/$P" ]]; then
     echo -e "${CELL}\t${M}\t${P}" >> "$TABLE"
   fi
  done

  java -mx4000M -jar "$CHROMHMM_JAR" BinarizeBed -peaks -b "$PEAKS_BIN" "$CS" "$PC" "$TABLE" "$TMP_DIR/binary"
  java -mx4000M -jar "$CHROMHMM_JAR" LearnModel -p "$NCPU" -b "$PEAKS_BIN" "$TMP_DIR/binary" "$TMP_DIR/model" "$STATES" "$GENOME"

  cp "$TMP_DIR/model/${CELL}_${STATES}_dense.bed" "$PC/${PC}_chromhmm_states.bed" 2>/dev/null || \
  cp "$TMP_DIR/model/${STATES}_dense.bed" "$PC/${PC}_chromhmm_states.bed"

  rm -rf "$TMP_DIR"
 done
done

# 2. Match ChromHMM over peaks to the ENCODE reference
for ds in imr90 monocytes spleen
do
 echo "===================="; echo "$ds"
 cd "$DIR/$ds" || exit
 for PC in homer macs2 omni
 do
  echo "Matching $ds $PC ChromHMM over peaks to the ENCODE reference"
  match_states "$(ref_bed "$ds")" "$PC/${PC}_chromhmm_states.bed" "$PC" "$PEAKS_BIN" "."
 done
done
