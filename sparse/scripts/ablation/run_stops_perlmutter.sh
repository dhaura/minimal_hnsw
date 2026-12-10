#!/bin/bash
#SBATCH --job-name=stops
#SBATCH --account=m4012
#SBATCH --qos=regular
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128   # 64 threads
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x_%j.out

# run_stops_perlmutter.sh: compares the stop rules, distance gap vs patience vs none (ablation step B10).
#
# The job builds one graph per efC with the final configuration (M32, alpha 0.85, 384 B slots, seeds 8 terms x 4 docs,
# seed table top 8) and searches it with every combination of ef, beta, stop and layout, so all stop rules share the
# graph, the node and the pruning setting.
#   stops    none; gap 0.05, 0.1, 0.15, 0.2 and 0.3; patience 32, 64, 128, 256 and 512. Gap G stops when the next
#            candidate scores below (1 - G) x the k-th best; patience P stops after P expansions that do not change
#            the top k.
#   layouts  off (no pruning) and inline<K> for the tuned K pair (8 and 16 on msmarco_full, 16 and 24 on nq_splade)
# Each point gets 5 timed runs after 1 warmup.
#
# Output: results/ablation/stops_<dataset>[_<OUT_TAG>]/stops_<dataset>_M32_efc<efC>_a0.85_<jobid>.csv. Params carry
# gap=<G> or pat=<P> (neither means no stop) and layout=inline<K> (none means no pruning).
# Binary: the final sweep's sparse_hnsw_sweep, a frozen copy (the log records its md5); set BIN to use another.
#
# Usage:
#   cd sparse/scripts/ablation
#   sbatch --export=ALL,BENCH_SKIP_GIT_DIFF=1 run_stops_perlmutter.sh                          # msmarco_full
#   sbatch --export=ALL,BENCH_SKIP_GIT_DIFF=1,SPKNN_DATASET=nq_splade run_stops_perlmutter.sh
#   python analyze_stops.py <dataset>                                                          # afterwards

set -euo pipefail
REPO="$SCRATCH/repos/sparse_hnsw/minimal_hnsw"
cd "$REPO/sparse/scripts/ablation"
mkdir -p logs

source "${SPKNN_HNSW_REPO:-$SCRATCH/repos/sparse_hnsw/minimal_hnsw}/sparse/scripts/bench_env_perlmutter.sh"
bench_provenance
case "$SPKNN_DATASET" in
    msmarco_full) OVERLAP_KS=8-16 ;;
    nq_splade) OVERLAP_KS=16-24 ;;
    *) echo "unsupported SPKNN_DATASET=$SPKNN_DATASET" >&2; exit 1 ;;
esac
SLOT_SIZE=384
BIN=${BIN:-/pscratch/sd/d/dhaura/cleanup_6b/bin/sparse_hnsw_sweep}
bench_assert_optimized "$BIN"
echo "### bin md5 : $(md5sum "$BIN" | cut -d' ' -f1)"

EFCS=${EFCS:-200-1600}
LAYOUTS=off; for K in ${OVERLAP_KS//-/ }; do LAYOUTS="$LAYOUTS,inline$K"; done
EF_LIST=10,20,30,40,50,100,200,400,800,1600
# EF_GRID=dense (a name, since sbatch --export splits commas): 16 efs, for averaged repeat runs (2026-11-19)
[ "${EF_GRID:-}" = dense ] && EF_LIST=10,20,30,40,50,60,75,100,150,200,300,400,600,800,1200,1600
BETAS=2,3,4,5,8
STOPS=0,g0.05,g0.1,g0.15,g0.2,g0.3,32,64,128,256,512
OUT="$REPO/sparse/scripts/results/ablation/stops_${SPKNN_DATASET}${OUT_TAG:+_$OUT_TAG}"  # OUT_TAG: own folder for a rerun
mkdir -p "$OUT"
echo "### dataset : $SPKNN_DATASET / $SPKNN_QSET   threads=$BENCH_THREADS   launch: $BENCH_LAUNCH"
echo "### efC=$EFCS layouts=$LAYOUTS stops=$STOPS betas=$BETAS slot_size=$SLOT_SIZE efs=$EF_LIST"

for EFC in ${EFCS//-/ }; do
    CSV="$OUT/stops_${SPKNN_DATASET}_M32_efc${EFC}_a0.85_${SLURM_JOB_ID}.csv"
    echo "########## efC=$EFC -> $CSV ##########"
    # args after the output CSV: model name, repeats 5, warmup 1, quantize 1, seed table top_k 8, seeds 8:4,
    # stops, -slot size (slots only), layouts.
    $BENCH_LAUNCH stdbuf -oL -eL "$BIN" 32 "$EFC" "$EF_LIST" 0.85 "$BETAS" \
        "$SPKNN_BASE" "$SPKNN_QUERIES" "$SPKNN_GT" \
        "$CSV" SparseHNSW 5 1 1 8 8:4 "$STOPS" "-$SLOT_SIZE" "$LAYOUTS"
done
echo "########## done -> $OUT ##########"
