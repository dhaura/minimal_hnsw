#!/bin/bash
#SBATCH --job-name=ladder
#SBATCH --account=m4012
#SBATCH --qos=regular
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128   # 64 threads
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out

# run_ladder_perlmutter.sh: the ablation ladder, which shows what each contribution buys (ablation step B1).
#
# Each rung adds one feature to the one before. The ladder has to be cumulative because the features depend on each
# other: pruning reads slot line 0, slots hold u8 rows, and u8 rows and pruning both need the dense query.
#   R0 merge       fp16 rows, sorted-list merge kernel        (no dense query)
#   R1 dense-fp16  fp16 rows, dense-query kernel              (+ contribution 3)
#   R2 packed      u8 rows, packed and offset-indexed         (+ u8 rows)
#   R3 off         u8 rows in fixed 64 B-aligned slots        (+ contribution 2)
#   R4 inline16    R3 + dimension overlap pruning, top 16     (+ contribution 1)
# Every rung runs over the grid preset's ef x beta lists, once without an early stop and once with the distance-gap stop
# (gap 0.05-0.3). All rungs share one graph per efC (M32, alpha 0.85; EFCS, default 200 and 1600, built in turn) and
# the inverted seeds (top_k 8, 8 terms x 4 docs). Each point gets 5 timed runs after 1 warmup.
#
# Slot size: 320 B on msmarco_full and 448 B on nq_splade by default; SLOT_SIZE=384 writes to a _s384 folder.
# Output: results/ablation/ladder_<dataset>/ladder_<dataset>_M32_efc<efC>_a0.85_<jobid>.csv, with rows
# SparseHNSW_b<beta>_p<stop>[_<layout>] and Params layout=merge|dense-fp16|packed|inline16 (R3 has no layout= key, as
# in every earlier sweep).
# Binary: sparse_hnsw_sweep from a PrgEnv-intel Release build (see the README, "Build"). The default is a copy kept
# aside, so rebuilding build/ while jobs are queued cannot change it; set BIN to use another. The log records its md5.
#
# Usage:
#   cd sparse/scripts/ablation
#   sbatch run_ladder_perlmutter.sh                                       # msmarco_full
#   sbatch --export=ALL,SPKNN_DATASET=nq_splade run_ladder_perlmutter.sh
#   sbatch --export=ALL,EFCS=200 run_ladder_perlmutter.sh                 # one graph only
#   sbatch --export=ALL,OVERLAP_KS=8-16 run_ladder_perlmutter.sh          # tuned K: R4 per K, in ladder_<ds>_k8-16/
#   python analyze_ladder.py <dataset>                                    # afterwards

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
SLOT_SIZE=${SLOT_SIZE:-$DEF_SLOT}   # SLOT_SIZE=384 overrides; a non-default size writes to a _s<size> folder
BIN=${BIN:-/pscratch/sd/d/dhaura/ablation_b1/bin/sparse_hnsw_sweep}
bench_assert_optimized "$BIN"
echo "### bin md5 : $(md5sum "$BIN" | cut -d' ' -f1)"

EFCS=${EFCS:-200-1600}
[ -z "${GATE_KS:-}" ] || { echo "GATE_KS was renamed OVERLAP_KS" >&2; exit 1; }  # old commands fail, no silent default
OVERLAP_KS=${OVERLAP_KS:-16}   # pruning top-K values, dash-separated (e.g. 8-16); any other than 16 writes to a _k<KS> folder
TAG=""; [ "$OVERLAP_KS" = 16 ] || TAG="_k$OVERLAP_KS"
LAYOUTS=merge,dense-fp16,packed,off; for K in ${OVERLAP_KS//-/ }; do LAYOUTS="$LAYOUTS,inline$K"; done
EF_LIST=10,20,30,40,50,100,200,400,800,1600
BETAS=2,3,4,5,8
STOPS=0,g0.05,g0.1,g0.15,g0.2,g0.3
[ "$SLOT_SIZE" = "$DEF_SLOT" ] || TAG="${TAG}_s$SLOT_SIZE"
OUT="$REPO/sparse/scripts/results/ablation/ladder_${SPKNN_DATASET}${TAG}"
mkdir -p "$OUT"
echo "### dataset : $SPKNN_DATASET / $SPKNN_QSET   threads=$BENCH_THREADS   launch: $BENCH_LAUNCH"
echo "### efC=$EFCS layouts=$LAYOUTS stops=$STOPS betas=$BETAS slot_size=$SLOT_SIZE"

for EFC in ${EFCS//-/ }; do
    CSV="$OUT/ladder_${SPKNN_DATASET}_M32_efc${EFC}_a0.85_${SLURM_JOB_ID}.csv"
    echo "########## efC=$EFC -> $CSV ##########"
    # args after the CSV: model, repeats 5, warmup 1, quantize 1, seed table top_k 8, seeds 8:4,
    # stops, -slot size (slots only), layouts.
    $BENCH_LAUNCH stdbuf -oL -eL "$BIN" \
        32 "$EFC" "$EF_LIST" 0.85 "$BETAS" "$SPKNN_BASE" "$SPKNN_QUERIES" "$SPKNN_GT" \
        "$CSV" SparseHNSW 5 1 1 8 8:4 "$STOPS" "-$SLOT_SIZE" "$LAYOUTS"
done
echo "########## done -> $OUT ##########"
