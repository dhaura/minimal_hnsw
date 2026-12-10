#!/bin/bash
#SBATCH --job-name=slot_size
#SBATCH --account=m4012
#SBATCH --qos=regular
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128   # 64 threads
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out

# run_slot_size_perlmutter.sh: compares slot sizes (ablation step B4).
#
# For each slot size, the job measures QPS at matched recall, overflow rows and slot memory, without and with
# dimension overlap pruning at the dataset's tuned K. The slots are rebuilt for each size (layouts off@<B> and
# inline<K>@<B>) on one graph per efC, so every size sees the same graph, seeds and u8 codes and gives the same
# predictions; only the row stride and the share of overflow rows change.
#   msmarco_full  256, 320 (the default at the time), 384 and 448 B; pruning K = 8 and 16
#   nq_splade     320, 384, 448 (the default at the time) and 512 B; pruning K = 16 and 24
# The grid and settings are those of run_pruning_k_perlmutter.sh: M32, alpha 0.85, seeds top_k 8 (8 terms x 4 docs),
# beta 2-8, ef 10-1600, no stop and the distance-gap stop (gap 0.05-0.3), 5 timed runs after 1 warmup. EFCS picks the
# graphs (default 200 and 1600, built in turn; one job per efC runs them in parallel).
#
# Output: results/ablation/slot_size_<dataset>/slot_size_<dataset>_M32_efc<efC>_a0.85_<jobid>.{csv,log}, with rows
# SparseHNSW_b<beta>_p<stop>_<layout> and Params slots=<B> layout=<layout>. The .log keeps the binary's output, whose
# "Slot layout ..." lines give the overflow rows and MiB for each size.
# Binary: sparse_hnsw_sweep with the @<bytes> layouts, a frozen copy (md5 410fecb7); set BIN to use another.
#
# Usage:
#   cd sparse/scripts/ablation
#   sbatch --export=ALL,EFCS=200 run_slot_size_perlmutter.sh                                  # msmarco_full
#   sbatch --export=ALL,EFCS=1600 run_slot_size_perlmutter.sh
#   sbatch --export=ALL,SPKNN_DATASET=nq_splade,EFCS=200 run_slot_size_perlmutter.sh
#   sbatch --export=ALL,SPKNN_DATASET=nq_splade,EFCS=1600 run_slot_size_perlmutter.sh
#   python analyze_slot_size.py <dataset>                                                     # afterwards

set -euo pipefail
REPO="$SCRATCH/repos/sparse_hnsw/minimal_hnsw"
cd "$REPO/sparse/scripts/ablation"
mkdir -p logs

source "${SPKNN_HNSW_REPO:-$SCRATCH/repos/sparse_hnsw/minimal_hnsw}/sparse/scripts/bench_env_perlmutter.sh"
bench_provenance
case "$SPKNN_DATASET" in
    msmarco_full) SLOT_SIZE=320; SIZES="256 320 384 448"; KS="8 16" ;;
    nq_splade) SLOT_SIZE=448; SIZES="320 384 448 512"; KS="16 24" ;;
    *) echo "unsupported SPKNN_DATASET=$SPKNN_DATASET" >&2; exit 1 ;;
esac
# SIZE_SET=all: 256-512 B on both datasets (2026-11-19 repeat rerun; same sizes in both panels)
[ "${SIZE_SET:-}" = all ] && SIZES="256 320 384 448 512"
BIN=${BIN:-/pscratch/sd/d/dhaura/ablation_b4/bin/sparse_hnsw_sweep}
bench_assert_optimized "$BIN"
echo "### bin md5 : $(md5sum "$BIN" | cut -d' ' -f1)"

EFCS=${EFCS:-200-1600}
LAYOUTS=""
for B in $SIZES; do # size by size: no pruning, then each K (one slot rebuild per layout)
    LAYOUTS="$LAYOUTS,off@$B"
    [ "${LAYOUT_SET:-}" = packed_off ] && continue
    for K in $KS; do LAYOUTS="$LAYOUTS,inline$K@$B"; done
done
# LAYOUT_SET=packed_off (2026-11-20): no pruning; adds the no-slot baseline (packed u8 rows, SD-QC) in the same job,
# for slots at each size over no slots.
[ "${LAYOUT_SET:-}" = packed_off ] && LAYOUTS=",packed$LAYOUTS"
LAYOUTS=${LAYOUTS#,}
EF_LIST=10,20,30,40,50,100,200,400,800,1600
# EF_GRID=dense (a name, since sbatch --export splits commas): 16 efs, for averaged repeat runs (2026-11-19)
[ "${EF_GRID:-}" = dense ] && EF_LIST=10,20,30,40,50,60,75,100,150,200,300,400,600,800,1200,1600
BETAS=2,3,4,5,8
STOPS=0,g0.05,g0.1,g0.15,g0.2,g0.3
OUT="$REPO/sparse/scripts/results/ablation/slot_size_${SPKNN_DATASET}${OUT_TAG:+_$OUT_TAG}"  # OUT_TAG: own folder for a rerun
mkdir -p "$OUT"
echo "### dataset : $SPKNN_DATASET / $SPKNN_QSET   threads=$BENCH_THREADS   launch: $BENCH_LAUNCH"
echo "### efC=$EFCS layouts=$LAYOUTS stops=$STOPS betas=$BETAS efs=$EF_LIST"

for EFC in ${EFCS//-/ }; do
    STEM="$OUT/slot_size_${SPKNN_DATASET}_M32_efc${EFC}_a0.85_${SLURM_JOB_ID}"
    echo "########## efC=$EFC -> $STEM.csv ##########"
    # args after the CSV: model, repeats 5, warmup 1, quantize 1, seed table top_k 8, seeds 8:4,
    # stops, -slot size (slots only; each layout's @<B> overrides it), layouts.
    $BENCH_LAUNCH stdbuf -oL -eL "$BIN" \
        32 "$EFC" "$EF_LIST" 0.85 "$BETAS" "$SPKNN_BASE" "$SPKNN_QUERIES" "$SPKNN_GT" \
        "$STEM.csv" SparseHNSW 5 1 1 8 8:4 "$STOPS" "-$SLOT_SIZE" "$LAYOUTS" | tee "$STEM.log"
done
echo "########## done -> $OUT ##########"
