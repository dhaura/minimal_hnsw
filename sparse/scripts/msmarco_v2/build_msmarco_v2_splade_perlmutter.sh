#!/bin/bash
#SBATCH --job-name=v2_splade_build
#SBATCH --account=m4012
#SBATCH --qos=regular
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out

# build_msmarco_v2_splade_perlmutter.sh: converts msmarco_v2 (SPLADE++ ED) to the .csr / .gt files the drivers read.
#
# It starts from the pre-encoded corpus
#   https://rgw.cs.uwaterloo.ca/pyserini/data/msmarco_v2_passage_splade_pp_ed.tar
# and the pre-encoded topics from castorini/eval (topics/, formerly anserini-tools), which the root README shows how
# to download, together with bert_vocab.txt. The job converts each query set (QUERY_SETS, default dev, dev2, dl21,
# dl22 and dl23) to queries.<set>.csr and the 1000 corpus shards to base_v2_splade.csr, then computes the exact
# ground truth for every query set with compute_gt_streaming.py. It takes about 30 minutes on one node. DATA picks
# the dataset folder (default sparse/data/msmarco_v2_splade).
#
# LIMIT_SHARDS=N converts only the first N shards (138,364 passages each), which gives a smaller subset to prototype
# on; its files are named base_v2_splade_<N>shard.*.
#
# Usage:
#   cd sparse/scripts/msmarco_v2
#   sbatch build_msmarco_v2_splade_perlmutter.sh
#   sbatch --export=ALL,LIMIT_SHARDS=100 build_msmarco_v2_splade_perlmutter.sh

set -euo pipefail
cd "$SCRATCH/repos/sparse_hnsw/minimal_hnsw/sparse/scripts/msmarco_v2"
mkdir -p logs

module load python/3.13-26.11.0

DATA=${DATA:-$SCRATCH/repos/sparse_hnsw/minimal_hnsw/sparse/data/msmarco_v2_splade}
WORKERS=${WORKERS:-64}
K=${K:-10}
BLOCK_ROWS=${BLOCK_ROWS:-250000}
QUERY_SETS=${QUERY_SETS:-"dev dev2 dl21 dl22 dl23"}
BASE=$DATA/base_v2_splade${LIMIT_SHARDS:+_${LIMIT_SHARDS}shard}.csr

echo "data=$DATA workers=$WORKERS k=$K base=$BASE"
df -h "$DATA" | tail -1

echo "########## queries ##########"
for q in $QUERY_SETS; do
    case $q in
        dev|dev2) topics=topics.msmarco-v2-passage.$q.splade-pp-ed.tsv.gz ;;
        *)        topics=topics.$q.splade-pp-ed.tsv.gz ;;
    esac
    python3 convert_splade_topics_to_csr.py \
        --topics "$DATA/$topics" --vocab "$DATA/bert_vocab.txt" \
        --out "$DATA/queries.$q.csr"
done

echo "########## corpus ##########"
python3 convert_splade_jsonl_to_csr.py \
    --shards "$DATA/msmarco_v2_passage_splade_pp_ed/*.jsonl.gz" \
    --vocab "$DATA/bert_vocab.txt" \
    --out "$BASE" \
    --workers "$WORKERS" \
    ${LIMIT_SHARDS:+--limit-shards "$LIMIT_SHARDS"}

echo "########## ground truth ##########"
for q in $QUERY_SETS; do
    python3 compute_gt_streaming.py \
        --base "$BASE" --queries "$DATA/queries.$q.csr" \
        --out "${BASE%.csr}.$q.gt" \
        --k "$K" --workers "$WORKERS" --block-rows "$BLOCK_ROWS"
done

echo "########## done ##########"
ls -lh "$DATA"/*.csr "$DATA"/*.gt
