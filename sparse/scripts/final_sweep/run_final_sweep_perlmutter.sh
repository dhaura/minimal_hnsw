#!/bin/bash
#SBATCH --job-name=final_sweep
#SBATCH --account=m4012
#SBATCH --qos=regular
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128   # 64 threads
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out

# run_final_sweep_perlmutter.sh: the final method sweep (the QPS / recall points behind the paper's results).
#
# Each job builds one HNSW graph per (M, efC, alpha) and searches it with every combination of ef, beta (the refine
# factor), stop rule and layout (pruning on or off), so four series share one graph and one node
# (row names in the CSV Model column; COGS's rows all start with SparseHNSW):
#   SparseHNSW              no pruning, no early stop   (the baseline the other three are compared with)
#   SparseHNSW +Gap         no pruning, distance-gap stop  (Params carry gap=)
#   SparseHNSW_inline16     dimension overlap pruning (top 16), no early stop
#   SparseHNSW_inline16 +Gap
# All series use the method's defaults: u8 quantized rows in 384 B slots (ablation step B4; 320 / 448 B until
# 2026-11-12), inverted seeds (top_k 8, 8 query terms x 4 docs per term), and 5 timed runs after 1 warmup run.
#
# Presets hold the grids (sbatch --export splits values on commas, so lists use dashes):
#   alpha   M 32, efC 200, alpha from ALPHAS_LIST, small ef          (low and mid recall)
#   grid    alpha 0.85, M from --export, efC from EFCS              (mid and high recall)
#   lowrec  as alpha, but every point both with and without seeds. Seeds raise the lowest reachable recall to about
#           0.87 (msmarco_full) and 0.82 (nq_splade); the unseeded runs cover 0.75-0.87.
# To use pruning K tuned per dataset (ablation step B3), add OVERLAP_KS=8-16 (msmarco_full, msmarco_v2) or
# OVERLAP_KS=16-24 (nq_splade) to any line below. The layouts then become off plus inline<K> for each K, and the CSVs
# go to full_sweep_<dataset>_k<KS>/ (+ _<OUT_TAG> if set).
#
# Output: results/final_sweep/full_sweep_<dataset>/final_<dataset>_[lowrec_]M.._efc.._a.._<jobid>.csv
# Binary: sparse_hnsw_sweep from a Release build made with PrgEnv-intel (see the README, "Build"). The default is a
# copy of that build kept aside, so rebuilding build/ while jobs are queued cannot change the binary under them; set
# BIN to use another. Each log records the binary's md5.
#
# Usage:
#   cd sparse/scripts/final_sweep
#   sbatch --export=ALL,PRESET=alpha,ALPHAS_LIST=0.75-0.8-0.85-0.9 run_final_sweep_perlmutter.sh
#   sbatch --export=ALL,PRESET=grid,M=32,EFCS=200-400-800-1600 run_final_sweep_perlmutter.sh
#   sbatch --export=ALL,PRESET=grid,M=48,EFCS=800-1600 run_final_sweep_perlmutter.sh
#   sbatch --export=ALL,PRESET=lowrec,ALPHAS_LIST=0.65-0.7-0.75-0.8-0.85 run_final_sweep_perlmutter.sh
#   sbatch --export=ALL,SPKNN_DATASET=nq_splade,PRESET=alpha,ALPHAS_LIST=0.65-0.7-0.725-0.75-0.8 run_final_sweep_perlmutter.sh
#   sbatch --export=ALL,SPKNN_DATASET=nq_splade,PRESET=grid,M=32,EFCS=200-400-800-1600 run_final_sweep_perlmutter.sh
#   sbatch --export=ALL,SPKNN_DATASET=nq_splade,PRESET=grid,M=64,EFCS=400-800 run_final_sweep_perlmutter.sh
#   sbatch --export=ALL,SPKNN_DATASET=nq_splade,PRESET=lowrec,ALPHAS_LIST=0.6-0.65-0.7-0.75-0.8 run_final_sweep_perlmutter.sh
# msmarco_v2_splade (138.4M passages, 3,903 dev queries) runs on 128 threads like its baselines (BENCH_LAUNCH becomes
# numactl --interleave=all), one efC per job. M32 builds took 1.3 h (efC 200) and 9.5 h (efC 1600) on 128 threads,
# with a peak RSS of about 200 GB before the slots (+53 GB at 384 B). These are MS MARCO passages, so K is as for
# msmarco_full:
#   sbatch --cpus-per-task=256 --time=08:00:00 --export=ALL,SPKNN_DATASET=msmarco_v2_splade,PRESET=grid,M=32,EFCS=200,OVERLAP_KS=8-16 run_final_sweep_perlmutter.sh
#   sbatch --cpus-per-task=256 --time=14:00:00 --export=ALL,SPKNN_DATASET=msmarco_v2_splade,PRESET=grid,M=32,EFCS=800,OVERLAP_KS=8-16 run_final_sweep_perlmutter.sh
# Afterwards: analyze_final_sweep.py (tables) and make_final_figures.sh (figures against the baselines).

set -euo pipefail
PRESET=${PRESET:?set PRESET: alpha, grid or lowrec}
[ -z "${GATE_KS:-}" ] || { echo "GATE_KS was renamed OVERLAP_KS" >&2; exit 1; }  # old commands fail, no silent default
OVERLAP_KS=${OVERLAP_KS:-16}   # pruning top-K values, dash-separated (e.g. 8-16); any other than 16 writes to a _k<KS> folder
TAG=""; [ "$OVERLAP_KS" = 16 ] || TAG="_k$OVERLAP_KS"
TAG="$TAG${OUT_TAG:+_$OUT_TAG}"   # optional, e.g. OUT_TAG=s384 keeps a rerun out of an older run's folder
LAYOUTS=off; for K in ${OVERLAP_KS//-/ }; do LAYOUTS="$LAYOUTS,inline$K"; done
REPO="$SCRATCH/repos/sparse_hnsw/minimal_hnsw"
cd "$REPO/sparse/scripts/final_sweep"
mkdir -p logs

source "${SPKNN_HNSW_REPO:-$SCRATCH/repos/sparse_hnsw/minimal_hnsw}/sparse/scripts/bench_env_perlmutter.sh"
bench_provenance
case "$SPKNN_DATASET" in
    msmarco_full) DEF_SLOT=384 ;;
    nq_splade) DEF_SLOT=384 ;;
    msmarco_v2_splade) DEF_SLOT=384 ;;   # run with --cpus-per-task=256 (128 threads, as its baselines)
    *) echo "unsupported SPKNN_DATASET=$SPKNN_DATASET" >&2; exit 1 ;;
esac
SLOT_SIZE=${SLOT_SIZE:-$DEF_SLOT}
BIN=${BIN:-/pscratch/sd/d/dhaura/cleanup_6b/bin/sparse_hnsw_sweep}
bench_assert_optimized "$BIN"
echo "### bin md5 : $(md5sum "$BIN" | cut -d' ' -f1)"

GAPS=g0.05,g0.1,g0.15,g0.2,g0.3
SEEDS=8:4
NAME_TAG=""   # lowrec files are named final_<dataset>_lowrec_M...
case "$PRESET" in
    lowrec)
        M=32; EFCS="200"; ALPHAS=${ALPHAS_LIST:?set ALPHAS_LIST}; ALPHAS=${ALPHAS//-/ }
        EF_LIST=10,15,20,25,30,40,50,75,100,200,400
        BETAS=2,3,4; STOPS=0,$GAPS; SEEDS=0:1,8:4; NAME_TAG=lowrec_ ;;
    alpha)
        M=32; EFCS="200"; ALPHAS=${ALPHAS_LIST:?set ALPHAS_LIST}; ALPHAS=${ALPHAS//-/ }
        EF_LIST=10,15,20,25,30,40,50,75,100,200,400
        BETAS=2,3,4; STOPS=0,$GAPS ;;
    grid)
        M=${M:?set M}; EFCS=${EFCS:?set EFCS, e.g. 200-400-800-1600}; EFCS=${EFCS//-/ }; ALPHAS="0.85"
        EF_LIST=10,20,30,40,50,100,200,400,800,1600
        BETAS=2,3,4,5,8; STOPS=0,$GAPS ;;
    *) echo "unknown PRESET=$PRESET" >&2; exit 1 ;;
esac

OUT="$REPO/sparse/scripts/results/final_sweep/full_sweep_${SPKNN_DATASET}${TAG}"
mkdir -p "$OUT"
echo "### dataset : $SPKNN_DATASET / $SPKNN_QSET   threads=$BENCH_THREADS   launch: $BENCH_LAUNCH"
echo "### preset  : $PRESET M=$M efC=$EFCS alpha=$ALPHAS seeds=$SEEDS stops=$STOPS layouts=$LAYOUTS slot_size=$SLOT_SIZE"

for EFC in $EFCS; do
    for ALPHA in $ALPHAS; do
        CSV="$OUT/final_${SPKNN_DATASET}_${NAME_TAG}M${M}_efc${EFC}_a${ALPHA}_${SLURM_JOB_ID}.csv"
        echo "########## M=$M efC=$EFC alpha=$ALPHA -> $CSV ##########"
        # args after the output CSV: model name, repeats 5, warmup 1, quantize 1, seed table top_k 8,
        # seeds (terms:per_term, 0:1 = no seeds), stops (0 = none, gG = distance gap G),
        # -slot size (negative = every row in a fixed slot of that many bytes), layouts (inline<K> = pruning).
        $BENCH_LAUNCH stdbuf -oL -eL "$BIN" \
            "$M" "$EFC" "$EF_LIST" "$ALPHA" "$BETAS" \
            "$SPKNN_BASE" "$SPKNN_QUERIES" "$SPKNN_GT" \
            "$CSV" SparseHNSW 5 1 1 8 "$SEEDS" "$STOPS" "-$SLOT_SIZE" "$LAYOUTS"
    done
done
echo "########## done -> $OUT ##########"
