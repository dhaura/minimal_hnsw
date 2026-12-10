#!/bin/bash
#SBATCH --job-name=kernel_bench
#SBATCH --account=m4012
#SBATCH --qos=regular
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128   # whole socket allocated so the pinned core shares its memory with nobody
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

# run_kernel_bench_perlmutter.sh: times each distance kernel alone (ablation step B5, the data for fig_kernels).
#
# bench_distance runs every kernel of the ladder on one pinned core with local memory, over random rows of the alpha
# 0.85 pruned base, and reports ns per call and GB/s. The kernels are merge (R0), dense-fp16 (R1), packed (R2), slots
# (R3) and, at the dataset's tuned K, the pruning check alone (gate<K>) and the check plus slots (inline<K>, R4). Three
# controls help read dense-fp16: floor-alu (16 rows kept in L1, the compute floor), floor-mem (the same bytes read with
# no arithmetic, the memory floor) and dense-fp16-pf (with the search's batched prefetch).
#
# The job has three parts:
#   1. A working-set sweep: rows drawn from the first N rows, with N growing from L2-sized to the whole base.
#   2. All kernels on the whole base, 3 repetitions (the analysis takes the best).
#   3. Hardware counters per kernel on the whole base, through perf_groups.sh (skipped if perf is missing).
# Random rows pass the check far less often than real neighbors do (query 0; the log prints the pass rate), so
# inline<K> here is a lower bound on its real cost. The split inside the search comes from step C1.
#
# Slot size: 320 B on msmarco_full and 448 B on nq_splade by default; SLOT_SIZE=384 (the final size) writes to a
# _s384 folder.
# Output: results/ablation/kernel_bench_<dataset>[_s<size>]/kernel_bench_<dataset>_<jobid>.log
# Binary: bench_distance, a frozen copy (md5 4982ddd6); set BIN to use another.
#
# Usage:
#   cd sparse/scripts/ablation
#   sbatch run_kernel_bench_perlmutter.sh                                       # msmarco_full
#   sbatch --export=ALL,SPKNN_DATASET=nq_splade run_kernel_bench_perlmutter.sh
#   python analyze_kernel_bench.py <dataset> [tag]                              # afterwards

set -euo pipefail
REPO="$SCRATCH/repos/sparse_hnsw/minimal_hnsw"
cd "$REPO/sparse/scripts/ablation"
mkdir -p logs

source "${SPKNN_HNSW_REPO:-$SCRATCH/repos/sparse_hnsw/minimal_hnsw}/sparse/scripts/bench_env_perlmutter.sh"
bench_provenance
case "$SPKNN_DATASET" in
    msmarco_full) DEF_SLOT=320; KS="8 16" ;;
    nq_splade) DEF_SLOT=448; KS="16 24" ;;
    *) echo "unsupported SPKNN_DATASET=$SPKNN_DATASET" >&2; exit 1 ;;
esac
SLOT_SIZE=${SLOT_SIZE:-$DEF_SLOT}   # SLOT_SIZE=384 overrides; a non-default size writes to a _s<size> folder
BIN=${BIN:-/pscratch/sd/d/dhaura/ablation_b5/bin/bench_distance}
echo "### bin md5 : $(md5sum "$BIN" | cut -d' ' -f1)"
ALPHA=0.85
KERNELS="floor-alu,floor-mem,merge,dense-fp16,dense-fp16-pf,packed,slots"
for K in $KS; do KERNELS="$KERNELS,gate$K,inline$K"; done
WS="1000,4000,16000,64000,250000,1000000,0"   # rows; 0 = the whole base
PIN1="numactl --physcpubind=8 --membind=0"
export OMP_NUM_THREADS=1
TAG=""
[ "$SLOT_SIZE" = "$DEF_SLOT" ] || TAG="${TAG}_s$SLOT_SIZE"
OUT="$REPO/sparse/scripts/results/ablation/kernel_bench_${SPKNN_DATASET}${TAG}"
mkdir -p "$OUT"
LOG="$OUT/kernel_bench_${SPKNN_DATASET}_${SLURM_JOB_ID}.log"
echo "### dataset : $SPKNN_DATASET   alpha=$ALPHA slot_size=$SLOT_SIZE kernels=$KERNELS -> $LOG"

{
    echo "########## 1. working-set sweep ($WS rows) ##########"
    # args: ncalls, kernels, working sets, reps, alpha, slot size, query
    $PIN1 "$BIN" "$SPKNN_BASE" "$SPKNN_QUERIES" 1000000 "$KERNELS" "$WS" 1 "$ALPHA" "$SLOT_SIZE" 0
    echo "########## 2. whole base, 3 reps ##########"
    $PIN1 "$BIN" "$SPKNN_BASE" "$SPKNN_QUERIES" 2000000 "$KERNELS" 0 3 "$ALPHA" "$SLOT_SIZE" 0
    if command -v perf >/dev/null 2>&1; then
        echo "########## 3. counters per kernel, whole base ##########"
        for V in ${KERNELS//,/ }; do
            echo "======== kernel $V ========"
            "$REPO/sparse/profiling/perf_groups.sh" $PIN1 "$BIN" "$SPKNN_BASE" "$SPKNN_QUERIES" 2000000 "$V" 0 1 \
                "$ALPHA" "$SLOT_SIZE" 0 || echo "perf_groups failed for $V"
        done
    else
        echo "########## 3. skipped: perf not found ##########"
    fi
} 2>&1 | tee "$LOG"
echo "########## done -> $LOG ##########"
