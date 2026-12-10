#!/bin/bash
#SBATCH --job-name=pruning_k
#SBATCH --account=m4012
#SBATCH --qos=regular
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128   # 64 threads
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out

# run_pruning_k_perlmutter.sh: how many top terms dimension overlap pruning should check (ablation step B3).
#
# The job measures QPS at matched recall for pruning with K = 8, 16, 24, 30 and 32 top terms per row, against no
# pruning (layout off, rung R3 of the ladder). A row's top-K term IDs follow its 4 B header, so K <= 30 keeps them in
# slot line 0, while K = 32 makes the check of a long row spill into line 1. The grid, graphs and settings are the
# ladder's (run_ladder_perlmutter.sh): M32, alpha 0.85, efC 200 and 1600, seeds top_k 8 (8 terms x 4 docs), beta 2-8,
# ef 10-1600, no stop and the distance-gap stop (gap 0.05-0.3), 5 timed runs after 1 warmup.
#
# Slot size: 320 B on msmarco_full and 448 B on nq_splade by default; any other SLOT_SIZE gets its own _s<size> folder.
# Output: results/ablation/gate_k_<dataset>[_s<size>]/gate_k_<dataset>_M32_efc<efC>_a0.85_<jobid>.csv, with rows
# SparseHNSW_b<beta>_p<stop>[_inline<K>] and Params layout=inline<K> (off has no layout= key).
# Binary: the frozen sparse_hnsw_sweep of step B1 (no engine change since then); set BIN to use another. The log
# records its md5.
#
# Usage:
#   cd sparse/scripts/ablation
#   sbatch run_pruning_k_perlmutter.sh                                       # msmarco_full
#   sbatch --export=ALL,SPKNN_DATASET=nq_splade run_pruning_k_perlmutter.sh
#   sbatch --export=ALL,EFCS=200 run_pruning_k_perlmutter.sh                 # one graph only
#   sbatch --export=ALL,SLOT_SIZE=384,OVERLAP_KS=8-16-24 run_pruning_k_perlmutter.sh   # another slot size or K set
#   python analyze_pruning_k.py <dataset> [tag]                              # afterwards

set -euo pipefail
REPO="$SCRATCH/repos/sparse_hnsw/minimal_hnsw"
cd "$REPO/sparse/scripts/ablation"
mkdir -p logs

source "${SPKNN_HNSW_REPO:-$SCRATCH/repos/sparse_hnsw/minimal_hnsw}/sparse/scripts/bench_env_perlmutter.sh"
bench_provenance
case "$SPKNN_DATASET" in
    msmarco_full) DEF_SLOT=320 ;;
    nq_splade) DEF_SLOT=448 ;;
    *) echo "unsupported SPKNN_DATASET=$SPKNN_DATASET" >&2; exit 1 ;;
esac
SLOT_SIZE=${SLOT_SIZE:-$DEF_SLOT}
TAG=""; [ "$SLOT_SIZE" = "$DEF_SLOT" ] || TAG="_s$SLOT_SIZE"
TAG="$TAG${OUT_TAG:+_$OUT_TAG}"   # optional, e.g. OUT_TAG=allk keeps a rerun out of an older run's folder
BIN=${BIN:-/pscratch/sd/d/dhaura/ablation_b1/bin/sparse_hnsw_sweep}
bench_assert_optimized "$BIN"
echo "### bin md5 : $(md5sum "$BIN" | cut -d' ' -f1)"

EFCS=${EFCS:-200-1600}
[ -z "${GATE_KS:-}" ] || { echo "GATE_KS was renamed OVERLAP_KS" >&2; exit 1; }  # old commands fail, no silent default
OVERLAP_KS=${OVERLAP_KS:-8-16-24-30-32}
LAYOUTS=off; for K in ${OVERLAP_KS//-/ }; do LAYOUTS="$LAYOUTS,inline$K"; done
EF_LIST=10,20,30,40,50,100,200,400,800,1600
# EF_GRID=dense (a name, since sbatch --export splits commas): 16 efs, for averaged repeat runs (2026-11-19)
[ "${EF_GRID:-}" = dense ] && EF_LIST=10,20,30,40,50,60,75,100,150,200,300,400,600,800,1200,1600
BETAS=2,3,4,5,8
STOPS=0,g0.05,g0.1,g0.15,g0.2,g0.3
OUT="$REPO/sparse/scripts/results/ablation/gate_k_${SPKNN_DATASET}${TAG}"
mkdir -p "$OUT"
echo "### dataset : $SPKNN_DATASET / $SPKNN_QSET   threads=$BENCH_THREADS   launch: $BENCH_LAUNCH"
echo "### efC=$EFCS layouts=$LAYOUTS stops=$STOPS betas=$BETAS slot_size=$SLOT_SIZE efs=$EF_LIST"

for EFC in ${EFCS//-/ }; do
    CSV="$OUT/gate_k_${SPKNN_DATASET}_M32_efc${EFC}_a0.85_${SLURM_JOB_ID}.csv"
    echo "########## efC=$EFC -> $CSV ##########"
    # args after the CSV: model, repeats 5, warmup 1, quantize 1, seed table top_k 8, seeds 8:4,
    # stops, -slot size (slots only), layouts.
    $BENCH_LAUNCH stdbuf -oL -eL "$BIN" \
        32 "$EFC" "$EF_LIST" 0.85 "$BETAS" "$SPKNN_BASE" "$SPKNN_QUERIES" "$SPKNN_GT" \
        "$CSV" SparseHNSW 5 1 1 8 8:4 "$STOPS" "-$SLOT_SIZE" "$LAYOUTS"
done
echo "########## done -> $OUT ##########"
