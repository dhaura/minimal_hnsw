#!/bin/bash
#SBATCH --job-name=outcome
#SBATCH --account=m4012
#SBATCH --qos=regular
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128   # 64 threads
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

# run_outcome_perlmutter.sh: records what happens to every neighbor the search scores (the data for fig_motivation).
#
# The job builds one graph (M32, efC200, alpha 0.85, beta 3, seeds 8 terms x 4 docs, u8 slots, no early stop and no
# pruning) and searches it over a dense ef grid. Each point is timed once, then searched again, untimed, with the
# outcome counters on; that second pass appends one row to <csv>.outcome.csv. The QPS in the main CSV therefore
# comes from one instrumented pass and is not a real timing.
#
# An outcome row counts the neighbors scored after the result list is full, by what happened to them (never added to
# the candidate list, added but never expanded, expanded, or returned in the top k * beta) and by how many of their
# 16 (and 32) heaviest terms are query terms. fig_motivation uses the row at the ef nearest recall 0.98. Binaries
# built from 2026-11-30 on add two more groups of columns:
#   ov_<n>, ovt_<n>    every layer-0 distance call by how many nonzeros the document shares with the query, on the
#                      original rows (ov_, read by fig_overlap_pruning) and on the alpha-pruned rows the search reads
#                      (ovt_); n = 0..255, where 255 means 255 or more.
#   <class>_first_<r>  from 2026-11-30 on: the neighbors of each outcome class by the rank r (0..31) of their first
#                      query term among their 32 heaviest terms (32 = none). Dimension overlap pruning with top-K
#                      keeps exactly those with r < K (fig_overlap_pruning).
#
# Without pruning the slot size does not change the search. The paper's run (2026-10,
# results/motivation/outcome_<dataset>/) used 320 / 448 B slots; this runner uses the final 384 B.
#
# Binary: sparse_hnsw_sweep_outcome, the sweep compiled with -DSPARSE_HNSW_OUTCOME (see sparse/CMakeLists.txt). It
# defaults to your build; set BIN to use another copy. The log records its md5.
# Output: results/motivation/outcome_<dataset>_<OUT_TAG>/. OUT_TAG defaults to rerun, so the paper's data is kept.
#
# Usage:
#   cd sparse/scripts/motivation
#   sbatch run_outcome_perlmutter.sh                                       # MS MARCO v1
#   sbatch --export=ALL,SPKNN_DATASET=nq_splade run_outcome_perlmutter.sh
#   cd ../figures && python fig_motivation.py rerun                        # afterwards

set -euo pipefail
REPO="${SPKNN_HNSW_REPO:-$SCRATCH/repos/sparse_hnsw/minimal_hnsw}"
cd "$REPO/sparse/scripts/motivation"
mkdir -p logs

source "$REPO/sparse/scripts/bench_env_perlmutter.sh"
bench_provenance
case "$SPKNN_DATASET" in
    msmarco_full | nq_splade) ;;
    *) echo "unsupported SPKNN_DATASET=$SPKNN_DATASET" >&2; exit 1 ;;
esac
BIN=${BIN:-$REPO/build/bin/sparse_hnsw_sweep_outcome}
bench_assert_optimized "$BIN"
echo "### bin md5 : $(md5sum "$BIN" | cut -d' ' -f1)"

OUT="$REPO/sparse/scripts/results/motivation/outcome_${SPKNN_DATASET}_${OUT_TAG:-rerun}"
mkdir -p "$OUT"
CSV="$OUT/outcome_${SPKNN_DATASET}_M32_efc200_a0.85_${SLURM_JOB_ID}.csv"
EF_LIST=20,30,50,75,100,150,200,300,400,600,800,1200,1600
echo "### dataset : $SPKNN_DATASET / $SPKNN_QSET   threads=$BENCH_THREADS   launch: $BENCH_LAUNCH"
echo "### layout off, ef $EF_LIST, slot_size=384 -> $CSV"
# args after the CSV: model, repeats 1, warmup 0, quantize 1, seed table top_k 8, seeds 8:4, no stop,
# -384 (slots only, 384 B), layout off.
$BENCH_LAUNCH stdbuf -oL -eL "$BIN" \
    32 200 "$EF_LIST" 0.85 3 "$SPKNN_BASE" "$SPKNN_QUERIES" "$SPKNN_GT" \
    "$CSV" SparseHNSW 1 0 1 8 8:4 0 -384 off
echo "########## done -> $OUT ##########"
