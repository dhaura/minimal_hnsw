#!/bin/bash
#SBATCH --job-name=time_split
#SBATCH --account=m4012
#SBATCH --qos=regular
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128   # 64 threads
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

# run_time_split_perlmutter.sh: where the search time goes on each ablation rung (ablation step C1).
#
# The job splits the search time into the distance kernel, the pruning check and the traversal, at matched recall
# 0.95, 0.98 and 0.99. sparse_profile runs the search once normally, then replays it with the recorded distances (no
# row is read) and, with pruning, once more with the recorded pruning decisions too (slot line 0 is not read either).
# Distance = full - replay, pruning check = replay - replay with decisions, and traversal is the rest.
#
# Each point runs in two settings: replay@64 (all queries on 64 threads, the node as the ladder sweep uses it) and
# replay@1:2000 (one thread, the first 2000 queries, no bandwidth contention). batch@64 runs first, a warm-up and then
# a measured pass, for recall and QPS. The rungs are the ladder's (run_ladder_perlmutter.sh), all on one graph per efC
# (the profiler's rungs argument). Each rung runs at the ef that reached the target recall in an earlier per-rung
# profile (now in scripts/archive): efC 200 for 0.95 and 0.98, efC 1600 for 0.99. M32, alpha 0.85, beta 3, seeds 8:4,
# no stop. PRESET=tunedk runs only the slots rung and the best-K pruning rung, at the efs where step B3 reached each
# target recall, and writes to time_split_<dataset>_tunedk/.
#
# Slot size: 320 B on msmarco_full and 448 B on nq_splade by default; SLOT_SIZE=384 writes to a _s384 folder.
# Output: results/ablation/time_split_<dataset>/time_split_<dataset>_M32_efc<efC>_a0.85_<jobid>.log
# Binary: sparse_profile from a PrgEnv-intel Release build (see the README, "Build"). The default is a copy kept aside,
# so rebuilding build/ while jobs are queued cannot change it; set BIN to use another. The log records its md5.
#
# Usage:
#   cd sparse/scripts/ablation
#   sbatch run_time_split_perlmutter.sh                                       # msmarco_full
#   sbatch --export=ALL,SPKNN_DATASET=nq_splade run_time_split_perlmutter.sh
#   python analyze_time_split.py <dataset>                                    # afterwards

set -euo pipefail
REPO="$SCRATCH/repos/sparse_hnsw/minimal_hnsw"
cd "$REPO/sparse/scripts/ablation"
mkdir -p logs

source "${SPKNN_HNSW_REPO:-$SCRATCH/repos/sparse_hnsw/minimal_hnsw}/sparse/scripts/bench_env_perlmutter.sh"
bench_provenance
# Matched-recall ef per rung (merge dense-fp16 packed slots inline16), from B2: "<0.95 efs>;<0.98 efs>" at
# efC 200 and "<0.99 efs>" at efC 1600.
case "$SPKNN_DATASET" in
    msmarco_full) DEF_SLOT=320; EF200="72 72 72 72 72;443 444 449 449 452"; EF1600="123 124 125 125 127" ;;
    nq_splade) DEF_SLOT=448; EF200="63 63 63 63 70;266 266 266 266 351"; EF1600="191 190 191 191 326" ;;
    *) echo "unsupported SPKNN_DATASET=$SPKNN_DATASET" >&2; exit 1 ;;
esac
SLOT_SIZE=${SLOT_SIZE:-$DEF_SLOT}   # SLOT_SIZE=384 overrides; a non-default size writes to a _s<size> folder
BIN=${BIN:-/pscratch/sd/d/dhaura/ablation_c1/bin/sparse_profile}
bench_assert_optimized "$BIN"
echo "### bin md5 : $(md5sum "$BIN" | cut -d' ' -f1)"

MODES="batch@$BENCH_THREADS,batch@$BENCH_THREADS,replay@$BENCH_THREADS,replay@1:2000"
echo "### dataset : $SPKNN_DATASET / $SPKNN_QSET   threads=$BENCH_THREADS   launch: $BENCH_LAUNCH   slot_size=$SLOT_SIZE"

RUNG_NAMES=(merge dense-fp16 packed slots inline16); TAG=""
case "${PRESET:-ladder}" in
    ladder) ;;
    tunedk) TAG=_tunedk
        case "$SPKNN_DATASET" in
            msmarco_full) RUNG_NAMES=(slots inline8); EF200="73 83;479 585"; EF1600="125 177" ;;
            nq_splade) RUNG_NAMES=(slots inline24); EF200="63 64;264 271"; EF1600="193 205" ;;
        esac ;;
    *) echo "unknown PRESET=$PRESET" >&2; exit 1 ;;
esac
[ "$SLOT_SIZE" = "$DEF_SLOT" ] || TAG="${TAG}_s$SLOT_SIZE"
OUT="$REPO/sparse/scripts/results/ablation/time_split_${SPKNN_DATASET}${TAG}"
mkdir -p "$OUT"
for EFC in 200 1600; do
    if [ "$EFC" = 200 ]; then SETS="$EF200"; else SETS="$EF1600"; fi
    RUNGS=""
    for j in "${!RUNG_NAMES[@]}"; do # rung by rung, so the slots are rebuilt top-16 first only once
        IFS=';' read -ra TARGETS <<< "$SETS"
        for T in "${TARGETS[@]}"; do
            read -ra E <<< "$T"
            RUNGS="$RUNGS,${RUNG_NAMES[$j]}@${E[$j]}"
        done
    done
    LOG="$OUT/time_split_${SPKNN_DATASET}_M32_efc${EFC}_a0.85_${SLURM_JOB_ID}.log"
    echo "########## efC=$EFC rungs=${RUNGS#,} -> $LOG ##########"
    # args after the modes: all queries, unused (cold), quantize 1, seed table top_k 8, seeds 8:4, patience 0,
    # slot size, inline_k 0, no gap stop, kernel dense, rungs.
    $BENCH_LAUNCH stdbuf -oL -eL "$BIN" \
        32 "$EFC" 100 0.85 3 "$SPKNN_BASE" "$SPKNN_QUERIES" "$SPKNN_GT" \
        "$MODES" 0 cold 1 8 8 4 0 "$SLOT_SIZE" 0 -1 dense "${RUNGS#,}" | tee "$LOG"
done
echo "########## done -> $OUT ##########"
