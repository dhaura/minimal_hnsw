# minimal_hnsw

This repository holds two implementations of HNSW (Hierarchical Navigable Small World), the graph index for
approximate nearest neighbor search:

- `dense/`: a small HNSW for dense vectors with L2 distance.
- `sparse/`: **COGS**, a parallel HNSW for learned sparse retrieval (SPLADE vectors, inner product).

## Project Structure

```
minimal_hnsw/
├── dense/           # HNSW for dense vectors
│   ├── hnsw.h                # HNSW header file
│   ├── hnsw.cpp              # HNSW implementation
│   ├── hilbert_ordering.h    # Hilbert curve dataset reordering header
│   ├── hilbert_ordering.cpp  # Faiss PCA projection + Hilbert curve ordering
│   ├── main.cpp              # Demo application
│   ├── hnswlib_main.cpp      # hnswlib benchmark driver
│   ├── scripts/              # Run scripts and plotting utilities
│   ├── perf/                 # Captured perf reports
│   ├── output/               # Timing stats, distributions, plots
│   └── CMakeLists.txt
├── sparse/          # COGS: HNSW for sparse vectors (SPLADE, inner product)
│   ├── sparse_hnsw.h/.cpp    # The COGS index
│   ├── csr_matrix.h          # Sparse matrix in CSR format (16-bit term IDs, fp16 values)
│   ├── prune.h               # Mass-ratio pruning (alpha)
│   ├── quant_csr.h           # 8-bit rows, packed (QuantCSR) or in fixed 384 B slots (QuantSlots)
│   ├── inverted_seed.h       # Seed table: the top documents of every term
│   ├── bench_common.h        # Helpers shared by the drivers (ground truth, recall, CSV rows)
│   ├── main.cpp              # Demo: one configuration
│   ├── sweep_main.cpp        # Sweep: one build, many search settings (ef, beta, seeds, stop rule, pruning K)
│   ├── baselines/            # The methods we compare against, built and run from this repo
│   │   ├── fetch_baselines.sh    # Clones GrassRMA, vsag and pyanns at fixed commits and applies the patches
│   │   ├── patches/              # Our fixes to the baseline sources
│   │   ├── grassRMA_main.cpp, sindi_main.cpp, sindi_sweep_main.cpp   # C++ drivers
│   │   ├── seismic/ kannolo/ pyanns/ grassRMA/ sindi/   # Drivers and Perlmutter runners
│   │   └── common/               # Python harness, venv build script, smoke test
│   ├── profiling/            # sparse_profile (time split) and bench_distance (kernel microbenchmark)
│   ├── scripts/              # SLURM runners and analysis; its README explains how to reproduce the results
│   │   ├── bench_env_perlmutter.sh   # Threads, pinning, NUMA and dataset paths (sourced by every runner)
│   │   ├── final_sweep/ ablation/ motivation/   # One folder per study
│   │   ├── figures/              # One plotting script per figure
│   │   └── archive/              # Earlier studies, kept for reference
│   ├── scripts/results/      # Saved results, one folder per study
│   │                         #   (results/baselines/<dataset>/<method>/ holds the baseline CSVs)
│   ├── .clang-format         # Code style for the sparse sources
│   └── CMakeLists.txt
└── CMakeLists.txt   # Root CMake configuration
```

## Requirements

- CMake 3.10 or newer
- A C++11 compiler for the dense code, and C++17 for COGS and its drivers

## Dense HNSW (`dense/`)

A simple HNSW for dense vectors: a multi-layer graph, point insertion with random layer assignment, and k-NN search
with L2 distance.

### Build and Run

```bash
# Clone hnswlib (for benchmarking) and faiss (for the PCA used by hilbert ordering)
cd dense
git clone https://github.com/nmslib/hnswlib.git
git clone https://github.com/facebookresearch/faiss.git
cd ../

# Build faiss
cmake -S $SCRATCH/repos/minimal_hnsw/dense/faiss -B $SCRATCH/repos/minimal_hnsw/dense/faiss/build -DFAISS_ENABLE_GPU=OFF -DFAISS_ENABLE_PYTHON=OFF -DFAISS_ENABLE_EXTRAS=OFF -DBUILD_TESTING=OFF -DCMAKE_INSTALL_PREFIX=$SCRATCH/repos/minimal_hnsw/dense/faiss/install
cmake --build $SCRATCH/repos/minimal_hnsw/dense/faiss/build -j4
cmake --install $SCRATCH/repos/minimal_hnsw/dense/faiss/build

# Configure and build
module load intel # For MKL support
cmake -S $SCRATCH/repos/minimal_hnsw -B $SCRATCH/repos/minimal_hnsw/build -DFAISS_ROOT=$SCRATCH/repos/minimal_hnsw/dense/faiss/install
cmake --build $SCRATCH/repos/minimal_hnsw/build -j4

# Download the dataset
cd dense
mkdir data
cd data
wget ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz
tar -xzvf sift.tar.gz

# Run the demo
cd ../../build
./bin/hnsw_demo 16 200 150 1 0 0 1 0 $SCRATCH/repos/minimal_hnsw/dense/data/sift/sift_base.fvecs $SCRATCH/repos/minimal_hnsw/dense/data/sift/sift_query.fvecs $SCRATCH/repos/minimal_hnsw/dense/data/sift/sift_groundtruth.ivecs fvecs $SCRATCH/repos/minimal_hnsw/dense/output/timing_stats/mkl_stats.csv

# Usage
# ./bin/hnsw_demo <M> <ef_construction> <ef> <use_heuristic> <extend_candidates> <keep_pruned> <use_mkl> <mklThreshold> <input_filepath> <query_filepath> <gt_filepath> <file_type> <stat_file>
```

### Usage Example

```cpp
#include "hnsw.h"

// Create index: dimension=2, M=16, ef_construction=200
HNSW index(2, 16, 200, 1000);

// Add points
std::vector<float> point = {1.0f, 2.0f};
index.addPoint(point, 0);

// Search for k nearest neighbors
std::vector<float> query = {1.0f, 2.0f};
auto results = index.searchKNN(query, 5);
```

## COGS: Sparse HNSW (`sparse/`)

COGS is a shared-memory parallel HNSW for learned sparse retrieval. Documents and queries are SPLADE vectors stored
as sparse rows (CSR format). The distance is `1 - <q, p>`, so the nearest neighbors are the documents with the
largest inner product. COGS keeps the usual HNSW graph and changes how rows are stored, how distances are computed
and how the search moves through layer 0:

- **Compact rows.** Each entry takes 4 bytes: a 16-bit term ID and an fp16 value.
- **Dense query.** Each query is spread into a dense array once, so a distance only gathers the query's values at
  the document's terms, with no merge of two sorted lists.
- **Mass-ratio pruning (`alpha`).** The graph is built and searched on documents cut down to the entries that hold
  an `alpha` share of their weight. With `beta` > 1, the top `k * beta` candidates are re-scored on the full
  documents.
- **8-bit rows in fixed slots.** The search reads documents quantized to 8 bits, each in a 64 B-aligned slot (384 B
  by default), so a document's address is simply `base + id * slot_size`. Rows that do not fit go to an overflow
  area.
- **Inverted seeds.** The search enters layer 0 at the top documents of the query's heaviest terms, not only at the
  graph's entry point.
- **Dimension overlap pruning (`inline<K>`).** Each slot stores the document's K heaviest terms first. Once the
  result list is full, a neighbor whose top K terms share none with the query is skipped without reading the rest
  of its row.
- **Distance-gap stop.** Layer 0 stops when the next candidate scores below `(1 - G)` times the k-th best so far. A
  patience stop (stop after P expansions that do not improve the top k) is also available.
- **Parallel build and search** with OpenMP, plus software prefetching of the neighbors' rows.

### Quick Start: COGS on MS MARCO

These steps build only COGS and run it on `msmarco_full` (8.8 million documents). For the measurement tools and the
other datasets, see [Build](#build) and [Datasets](#datasets).

**1. Clone the repository.** `REPO` can be any folder; every command below uses it.

```bash
export REPO=$SCRATCH/repos/sparse_hnsw/minimal_hnsw
git clone https://github.com/dhaura/minimal_hnsw.git $REPO
```

**2. Build COGS** on a login node with the Intel compiler. Run `module swap` on its own line, never through a pipe.

```bash
module swap PrgEnv-gnu PrgEnv-intel
module unload craype-accel-nvidia80 cudatoolkit
cmake -S $REPO -B $REPO/build -DCMAKE_BUILD_TYPE=Release
cmake --build $REPO/build --target sparse_hnsw_sweep -j16
```

**Not on Perlmutter?** The `module`, `salloc` and `sbatch` commands in this README are Perlmutter-specific.
Elsewhere, COGS needs CMake 3.10+, a C++17 compiler with `_Float16` (tested: GCC 14, Intel icpx 2025.3.1) and OpenMP:

```bash
cmake -S $REPO -B $REPO/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++
cmake --build $REPO/build --target sparse_hnsw_sweep -j
```

- The build targets the CPU it runs on (`-march=native`); `-DSPARSE_ARCH_FLAGS="-march=..."` targets another.
- In step 4, skip `salloc` and `module load`, and set `OMP_NUM_THREADS` to your physical core count. `numactl` is
  optional: `--cpunodebind=0 --membind=0` keeps a run on one socket, and `--interleave=all` spreads a dataset too
  big for one socket's memory.

**3. Download `msmarco_full`** (about 9 GB once unzipped).

```bash
export DATA=$REPO/sparse/data/msmarco_full
mkdir -p $DATA && cd $DATA
U=https://storage.googleapis.com/ann-challenge-sparse-vectors/csr
wget $U/base_full.csr.gz $U/queries.dev.csr.gz $U/base_full.dev.gt
gunzip base_full.csr.gz queries.dev.csr.gz
```

**4. Run COGS on a compute node** with 64 threads on one socket. This builds the index once (around ten minutes),
then searches with ef = 100, 200 and 400, using 8-bit slots, seeds, dimension overlap pruning (K = 16) and the
distance-gap stop (G = 0.1).

```bash
salloc -N 1 -C cpu -q interactive -t 01:00:00     # add -A <account> if you have more than one
module load intel                                 # the Intel runtime (libiomp5) the binary links
export OMP_NUM_THREADS=64 OMP_PLACES=cores OMP_PROC_BIND=spread
numactl --cpunodebind=0-3 --interleave=0-3 $REPO/build/bin/sparse_hnsw_sweep 32 200 100,200,400 0.85 3 \
  $DATA/base_full.csr $DATA/queries.dev.csr $DATA/base_full.dev.gt cogs_msmarco_full.csv \
  SparseHNSW 5 1 1 8 8:4 g0.1 -384 inline16
```

Each ef prints its recall and QPS and adds a row to `cogs_msmarco_full.csv`.
[Sweeping search settings](#sweeping-search-settings) explains the arguments.

### Build

This builds COGS, its two drivers and its measurement tools on a Perlmutter **login node**. The baselines are set up
in the [scripts README](sparse/scripts/README.md#setup).

**1. Clone the repository** (skip `git clone` if you did the quick start). `REPO` can be any folder. If it is not
`$SCRATCH/repos/sparse_hnsw/minimal_hnsw`, also export `SPKNN_HNSW_REPO` so the SLURM runners find it.

```bash
export REPO=$SCRATCH/repos/sparse_hnsw/minimal_hnsw
export SPKNN_HNSW_REPO=$REPO                           # only needed for another folder
git clone https://github.com/dhaura/minimal_hnsw.git $REPO
```

**2. Build with the Intel compiler.** Run `module swap` on its own line: through a pipe, the swap is lost and CMake
configures a GCC build. A correct build has `OpenMP_CXX_LIB_NAMES=iomp5` in `build/CMakeCache.txt`.

```bash
module swap PrgEnv-gnu PrgEnv-intel
module unload craype-accel-nvidia80 cudatoolkit
cmake -S $REPO -B $REPO/build -DCMAKE_BUILD_TYPE=Release
cmake --build $REPO/build -j16
```

Tested with C++17 and Intel oneAPI icpx 2025.3.1 (through the Cray `CC` wrapper), `-O3 -march=znver3`, OpenMP from
`libiomp5`, and GNU libstdc++ from GCC 14.

**Not on Perlmutter?** Build as in step 2 of the [quick start](#quick-start-cogs-on-ms-marco). The SLURM runners
assume Perlmutter (modules, paths under `$SCRATCH`); elsewhere, follow their steps by hand.

The binaries go to `build/bin`:

- `sparse_hnsw_demo`: builds an index and runs one configuration.
- `sparse_hnsw_sweep`: builds an index once and sweeps many search settings over it.
- `sparse_profile`, `bench_distance` and `sparse_hnsw_sweep_outcome`: measurement tools (time split, kernel
  microbenchmark, and a sweep that counts what happens to every neighbor it scores).

With the baseline sources fetched, the same build also makes `grassRMA_demo`.

### Datasets

Each dataset goes in its own folder under `$REPO/sparse/data/`, where the runners look for it.

|              | `msmarco_full`       | `nq_splade`        | `msmarco_v2_splade`     |
| ------------ | -------------------- | ------------------ | ----------------------- |
| base         | `base_full.csr`      | `base_nq.csr`      | `base_v2_splade.csr`    |
| queries      | `queries.dev.csr`    | `queries.test.csr` | `queries.$QSET.csr`     |
| ground truth | `base_full.dev.gt`   | `base_nq.test.gt`  | `base_v2_splade.$QSET.gt` |
| documents    | 8,841,823            | 2,680,893          | 138,364,198             |
| queries      | 6,980                | 3,452              | 3,903                   |
| dimensions   | 30,109               | 30,522             | 30,522                  |
| nonzeros     | 1.12e9               | 4.12e8             | 1.75e10                 |

All three use the same SPLADE++ model (`naver/splade-cocondenser-ensembledistil`), but the two MS MARCO versions are
packaged differently: the big-ann files (`msmarco_full`) keep only the 30,109 terms that occur and store float
weights, and the Pyserini files (`msmarco_v2_splade`) keep all 30,522 terms and store integer impacts (documents
x100, queries x1000). Never pair a query file from one packaging with a base from the other.

#### MS MARCO (`msmarco_full`)

From the big-ann sparse track. `base_1M` and `base_small` in the same bucket are smaller drop-in versions.

```bash
mkdir -p $REPO/sparse/data/msmarco_full && cd $REPO/sparse/data/msmarco_full
U=https://storage.googleapis.com/ann-challenge-sparse-vectors/csr
wget $U/base_full.csr.gz $U/queries.dev.csr.gz $U/base_full.dev.gt
gunzip base_full.csr.gz queries.dev.csr.gz
```

#### NQ (`nq_splade`)

Download it from [tuskanny/seismic-nq-splade](https://huggingface.co/datasets/tuskanny/seismic-nq-splade) (5.3 GB),
then convert it to CSR and compute the exact ground truth:

```bash
mkdir -p $REPO/sparse/data/nq_splade && cd $REPO/sparse/data/nq_splade
H=https://huggingface.co/datasets/tuskanny/seismic-nq-splade/resolve/main
wget $H/documents.tar.gz $H/queries.tar.gz
tar -xzf documents.tar.gz && tar -xzf queries.tar.gz
module load python/3.13-26.11.0
python3 ../../scripts/data_prep/convert_seismic_json_to_csr.py --json 'documents/*.json' --out base_nq.csr
python3 ../../scripts/data_prep/convert_seismic_json_to_csr.py --json queries/queries.test.json --out queries.test.csr
python3 ../../scripts/data_prep/compute_gt.py --base base_nq.csr --queries queries.test.csr --out base_nq.test.gt --k 10
```

#### MS MARCO v2 (`msmarco_v2_splade`)

The pre-encoded SPLADE++ ED corpus (a ~70 GB tar) and the pre-encoded queries from castorini/eval. Plan for ~350 GB
of disk and about 2 hours.

```bash
mkdir -p $REPO/sparse/data/msmarco_v2_splade && cd $REPO/sparse/data/msmarco_v2_splade
curl -O https://rgw.cs.uwaterloo.ca/pyserini/data/msmarco_v2_passage_splade_pp_ed.tar
tar -xf msmarco_v2_passage_splade_pp_ed.tar          # 1000 shards of *.jsonl.gz
curl -sSL -o bert_vocab.txt https://huggingface.co/bert-base-uncased/resolve/main/vocab.txt
# Queries, from castorini/eval (formerly anserini-tools)
T=https://raw.githubusercontent.com/castorini/eval/master/topics
for q in dev dev2; do curl -sSLO $T/topics.msmarco-v2-passage.$q.splade-pp-ed.tsv.gz; done
for q in dl21 dl22 dl23; do curl -sSLO $T/topics.$q.splade-pp-ed.tsv.gz; done
# Converts the queries and the 1000 shards to CSR, then computes exact ground truth for every query set
# (~30 min on one node).
cd $REPO/sparse/scripts/msmarco_v2 && sbatch build_msmarco_v2_splade_perlmutter.sh
# --export=ALL,LIMIT_SHARDS=N converts only the first N shards (138,364 passages each), for a smaller test corpus.
```

### Running

These are example runs; change the parameters as you like. They run on a compute node, with the datasets under
`$REPO/sparse/data`.

#### Threads and Memory

MS MARCO and NQ run with 64 threads on one socket, with their memory on the same socket:

```bash
module load intel          # the Intel runtime (libiomp5) the binaries link
DATA=$REPO/sparse/data
export OMP_NUM_THREADS=64 OMP_PLACES=cores OMP_PROC_BIND=spread MKL_NUM_THREADS=1
LAUNCH="numactl --cpunodebind=0-3 --interleave=0-3"
```

MS MARCO v2 does not fit in one socket's memory, so it uses the whole node:

```bash
export OMP_NUM_THREADS=128 OMP_PLACES=cores OMP_PROC_BIND=spread MKL_NUM_THREADS=1
LAUNCH="numactl --interleave=all"
```

#### One Configuration

`sparse_hnsw_demo` builds an index and searches every query once with one ef and beta. Run it with no arguments to
see every option.

```bash
# ./bin/sparse_hnsw_demo <M> <ef_construction> <ef> <alpha> <beta> <input_filepath>
#                        <query_filepath> <gt_filepath> <results_csv_path>
#                        [quantize=0] [seed_top_k=0] [seed_terms=0] [seed_per_term=1]
#                        [slot_size=384] [layout_ab=0]

# msmarco_full
$LAUNCH $REPO/build/bin/sparse_hnsw_demo 32 200 200 0.85 3 \
  $DATA/msmarco_full/base_full.csr \
  $DATA/msmarco_full/queries.dev.csr \
  $DATA/msmarco_full/base_full.dev.gt \
  results_msmarco_full.csv 1 8 8 4

# nq_splade
$LAUNCH $REPO/build/bin/sparse_hnsw_demo 32 200 200 0.85 3 \
  $DATA/nq_splade/base_nq.csr \
  $DATA/nq_splade/queries.test.csr \
  $DATA/nq_splade/base_nq.test.gt \
  results_nq_splade.csv 1 8 8 4

# msmarco_v2_splade (with the whole-node settings above)
$LAUNCH $REPO/build/bin/sparse_hnsw_demo 32 200 200 0.85 3 \
  $DATA/msmarco_v2_splade/base_v2_splade.csr \
  $DATA/msmarco_v2_splade/queries.dev.csr \
  $DATA/msmarco_v2_splade/base_v2_splade.dev.gt \
  results_msmarco_v2.csv 1 8 8 4
```

`k` comes from the ground-truth file. `alpha=1.0` turns off pruning, and with it the `beta` re-scoring. `quantize`
and the `seed_*` options are off when set to 0.

#### Sweeping Search Settings

A sweep builds the index once, then searches it with every combination of the listed settings and adds one CSV row
(settings, recall, QPS) per combination, so a single build traces the recall-speed trade-off. `sparse_hnsw_sweep`
runs the full COGS configuration (8-bit slots, seeds, dimension overlap pruning and the distance-gap stop) and can
sweep ef, beta, the seed setting, the stop rule and the pruning K. The example below covers 4 ef values, 4 betas,
2 stop rules and 2 layouts, 64 settings in all; the header of `sparse/sweep_main.cpp` explains the list formats:

```bash
# ... <model> <repeats> <warmup> <quantize> <seed_top_k> <seed_spec> <stop_list> <slot_size> <layouts>
$LAUNCH $REPO/build/bin/sparse_hnsw_sweep 32 200 50,100,200,400 0.85 2,3,4,8 \
  $DATA/msmarco_full/base_full.csr $DATA/msmarco_full/queries.dev.csr \
  $DATA/msmarco_full/base_full.dev.gt sweep_msmarco_full.csv \
  SparseHNSW 5 1 1 8 8:4 0,g0.1 -384 off,inline16
```

- `model` is the name written to the CSV's Model column. The analysis scripts expect `SparseHNSW` for COGS.
- `repeats` and `warmup`: each point is timed `repeats` times after `warmup` untimed runs, and the median time
  gives its QPS.
- `seed_top_k` and `seed_spec`: the seed table keeps the 8 heaviest documents of every term, and `8:4` takes 4 of
  them from each of the query's 8 heaviest terms.
- `stop_list`: 0 means no stop, and `g0.1` is the distance-gap stop with G = 0.1.
- `slot_size`: -384 means slots of 384 B only.
- `layouts`: `off` means no dimension overlap pruning, and `inline<K>` prunes with the top K terms. We use
  K = 8 and 16 on MS MARCO and 16 and 24 on NQ, taking the better one at each recall. The ablation also uses
  `merge` (fp16 rows, merge kernel), `dense-fp16` (fp16 rows, dense-query kernel) and `packed` (8-bit rows packed
  back to back).

#### SLURM Runner

The runner finds every path from `SPKNN_DATASET`, pins the threads and picks the NUMA policy from the thread count.
Its presets cover the common grids, and `M`, `EFCS`, `ALPHAS_LIST`, `OVERLAP_KS` and `OUT_TAG` override them (see
the runner's header):

```bash
cd $REPO/sparse/scripts/final_sweep
sbatch --export=ALL,SPKNN_DATASET=nq_splade,PRESET=grid,M=32,EFCS=200-800,OVERLAP_KS=16-24,OUT_TAG=mytest \
  run_final_sweep_perlmutter.sh     # -> sparse/scripts/results/final_sweep/full_sweep_nq_splade_k16-24_mytest/
```

#### Baselines

To build and run the baselines, see [Setup](sparse/scripts/README.md#setup) in the scripts README.

### Scripts (SLURM on Perlmutter)

Every runner sources `sparse/scripts/bench_env_perlmutter.sh`, which sets the threads, pinning and NUMA policy and
maps `SPKNN_DATASET` (`msmarco_full`, `nq_splade` or `msmarco_v2_splade`) to the dataset files. Submit each runner
from its own folder; its logs go to `logs/` there and its results to the folder of the same name under
`sparse/scripts/results/`. The runners charge the `m4012` account; add `-A <account>` to `sbatch` to use yours.

| folder | what is in it |
| --- | --- |
| `sparse/scripts/final_sweep/` | the main sweep runner (any M, efC, alpha and pruning K on one dataset), its analysis, and the Pareto fronts against the baselines |
| `sparse/scripts/ablation/` | the ablation studies: kernel ladder, time split, kernel microbenchmark, pruning K, stop rules and slot size |
| `sparse/scripts/motivation/` | counts of what happens to every neighbor the search scores |
| `sparse/scripts/figures/` | one plotting script per figure |
| `sparse/scripts/data_prep/` | conversion of the Seismic JSON files (nq_splade) to CSR, and exact ground truth for any CSR dataset |
| `sparse/scripts/msmarco_v2/` | download and conversion of MS MARCO v2 |
| `sparse/baselines/<method>/` | the SEISMIC, kANNolo, PyANNS, GrassRMA and SINDI runners (`_v2_` = MS MARCO v2) |
| `sparse/scripts/archive/` | scripts and results of earlier studies, kept for reference; nothing else depends on them |

### Reproducing the Results

[`sparse/scripts/README.md`](sparse/scripts/README.md) gives step-by-step instructions for every result: the final
sweep, the baselines, the ablation studies and the plots.

### Usage Example

```cpp
#include "sparse_hnsw.h"

// Load the base and query matrices in CSR format
CSRMatrix* base  = new CSRMatrix("base_full.csr", true);
CSRMatrix* query = new CSRMatrix("queries.dev.csr", true);

cogs::COGS index(base->ncol, base, /*M=*/32, /*ef_construction=*/200,
                 base->nrow, /*alpha=*/0.85f, /*beta=*/3);

// With alpha < 1, build and search on the pruned rows; beta re-scores the candidates on the full rows
index.setPrunedDataMatrix(index.pruneMatrix(base));

// Insert every row of the base matrix (in parallel)
index.addPointsBatch(base->nrow);

// Optional search settings
index.enableQuantizedTraversal();          // 8-bit rows in 384 B slots
index.buildSeedTable(/*top_k=*/8);
index.setSeedParams(/*terms=*/8, /*per_term=*/4);
index.enableOverlapPruning(/*k=*/16);      // needs slots
index.setStopGap(0.1);                     // or setPatience(P)

// Search: the k nearest neighbors of every query row (in parallel)
std::vector<uint32_t> labels;
index.searchKNNBatch(query, query->nrow, /*k=*/10, /*ef=*/200, labels);

// Or a single query row
auto results = index.searchKNN(/*query_id=*/0, query, 10, 200);
```
