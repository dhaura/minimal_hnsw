# Guide to the Experiments

All the experiments run on NERSC Perlmutter CPU nodes through SLURM. Each runner sources `bench_env_perlmutter.sh`,
which sets the threads, pinning and NUMA policy and maps `SPKNN_DATASET` to the dataset paths (`SPKNN_BASE`,
`SPKNN_QUERIES`, `SPKNN_GT`). Submit each runner from its own folder; it writes its SLURM log to `logs/` there and its
results to the matching folder under `results/`. The COGS runners use the binaries in `build/bin` (set `BIN` to use
another). Every runner charges the `m4012` account; add `-A <account>` to `sbatch` to use yours.

The paper uses M = 32 and efC = 200 (with larger efC values for high recall), alpha = 0.85 and beta from 2 to 8. Rows
are stored as u8 values in 384 B slots. Each search starts from inverted seeds: the seed table keeps the 8 heaviest
documents of every term, and a query takes 4 of them from each of its 8 heaviest terms. The search uses dimension
overlap pruning (top-K of 8 and 16 on MS MARCO, 16 and 24 on NQ) and the distance-gap stop.

On MS MARCO v1 and NQ, every method runs with 64 threads on one socket (`OMP_PLACES=cores`, `OMP_PROC_BIND=spread`,
memory on the same socket). On MS MARCO v2, several methods need more memory than one socket has, so every method
runs with 128 threads on both sockets.

## Setup

First build COGS and get the datasets ([Build](../../README.md#build) and [Datasets](../../README.md#datasets) in the
root README); the commands here use the same `REPO`. Then set up the five baselines (SEISMIC, kANNolo, PyANNS,
GrassRMA and SINDI) on a Perlmutter **login node**, since the steps need network access.

**1. Get the baseline sources.** The fetch script clones GrassRMA, vsag and pyanns into `sparse/` at fixed commits and
applies the fixes in `sparse/baselines/patches/`; an existing checkout is checked but never changed. Then configure
the COGS build again (in the Intel shell) so that it also builds `grassRMA_demo`:

```bash
bash $REPO/sparse/baselines/fetch_baselines.sh
cmake -S $REPO -B $REPO/build -DCMAKE_BUILD_TYPE=Release
cmake --build $REPO/build --target grassRMA_demo -j16
```

**Not on Perlmutter?** The fetch script needs only `git` and `patch`. Configure with the compiler you used for COGS
(step 2 of the root README's [quick start](../../README.md#quick-start-cogs-on-ms-marco)).

**2. Build SINDI: vsag and a GCC build tree.** Use the default PrgEnv-gnu shell with GCC 14:

```bash
cd $REPO/sparse
cmake -S vsag -B vsag/build-release -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ \
      -DENABLE_TESTS=OFF -DENABLE_EXAMPLES=OFF -DENABLE_TOOLS=OFF \
      -DENABLE_WERROR=OFF -DNUM_BUILDING_JOBS=16 \
      -DCMAKE_INSTALL_PREFIX=$PWD/vsag/install-znver3
cmake --build vsag/build-release --parallel 16
cmake --install vsag/build-release

cmake -S $REPO -B $REPO/build-gnu -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14
cmake --build $REPO/build-gnu --target sindi_demo sindi_sweep -j16
```

`build-gnu/bin/sindi_sweep` must link only `libgomp` (check with `ldd`); the SINDI runner refuses a binary that also
links `libiomp5`.

**Not on Perlmutter?** Replace `gcc-14` and `g++-14` with your GCC. `install-znver3` is only a folder name: CMake
looks for vsag there and in `vsag/install`.

**3. Build the Python environment for the baselines** (SEISMIC, kANNolo, GrassRMA's `sparse_hnswlib` and PyANNS).
It goes to `$SCRATCH/benchmarks/minimal_hnsw/bench-venv-perlmutter` (set `SPKNN_VENV` to change that) and replaces any
environment already there.

```bash
bash $REPO/sparse/baselines/common/build_bench_venv_perlmutter.sh
```

Every version is pinned. SEISMIC 0.5.1 and kANNolo 0.7.1 are built from their PyPI sources with maturin 1.14.1 and
Rust `nightly-2026-08-04` (in `$SCRATCH/.rustup`), plus two patches from `sparse/baselines/patches/`:
`pyseismic_lsr-0.5.1.patch` regenerates `Cargo.lock`, whose pinned git dependency no longer exists, and
`kannolo-0.7.1.patch` turns on `lto = "fat"`.

**Not on Perlmutter?** The script needs `rustup` on the `PATH` and skips the Perlmutter modules when they are missing.
First set `SCRATCH` to a folder with free space (Rust, the build files and, by default, the environment go there), and
change `SPKNN_ARCH=znver3` in `bench_env_perlmutter.sh` to your CPU, for example `native`.

**4. Smoke test.** This runs every method (COGS, SINDI, GrassRMA, kANNolo, SEISMIC and PyANNS) at two settings on
`msmarco_small` (100,000 documents) and checks that each one returns ranked results. It takes a few minutes with 8
threads on a login node, or you can submit it as a job:

```bash
mkdir -p $REPO/sparse/data/msmarco_small && cd $REPO/sparse/data/msmarco_small
U=https://storage.googleapis.com/ann-challenge-sparse-vectors/csr
wget $U/base_small.csr.gz $U/queries.dev.csr.gz $U/base_small.dev.gt
gunzip base_small.csr.gz queries.dev.csr.gz

BENCH_THREADS=8 bash $REPO/sparse/baselines/common/smoke_test_perlmutter.sh
# or: cd $REPO/sparse/baselines/common && sbatch smoke_test_perlmutter.sh
```

**Not on Perlmutter?** `bench_env_perlmutter.sh` pins runs of up to 64 threads to NUMA nodes 0-3 (one Perlmutter
socket); for another NUMA layout, change that `numactl` line first.

**5. Run a baseline manually.** With `DATA` and `LAUNCH` set as in the root README's
[Running](../../README.md#threads-and-memory) section, the C++ baselines take the same dataset paths:

```bash
# ./bin/grassRMA_demo <M> <ef_construction> <ef> <input_filepath> <query_filepath> <gt_filepath>
$LAUNCH $REPO/build/bin/grassRMA_demo 32 200 200 \
  $DATA/nq_splade/base_nq.csr $DATA/nq_splade/queries.test.csr $DATA/nq_splade/base_nq.test.gt

# ./bin/sindi_demo <doc_prune_ratio> <query_prune_ratio> <n_candidate>
#                  <input_filepath> <query_filepath> <gt_filepath>
#                  [term_prune_ratio=0] [window_size=50000] [use_reorder=1] [use_quantization=0|1|fp16]
# n_candidate=0 means n_candidate = k. sindi_demo is in build-gnu, not build.
$LAUNCH $REPO/build-gnu/bin/sindi_demo 0.35 0.5 20 \
  $DATA/msmarco_full/base_full.csr $DATA/msmarco_full/queries.dev.csr $DATA/msmarco_full/base_full.dev.gt
```

The Python baselines (`sparse/baselines/{seismic,kannolo,pyanns,grassRMA}/*_ex.py`) need the job environment and the
venv; `-h` lists each driver's options. Without the environment, which preloads the system `libstdc++`, the PyANNS and
GrassRMA modules fail to import:

```bash
source $REPO/sparse/scripts/bench_env_perlmutter.sh
source $SPKNN_VENV/bin/activate
python3 $REPO/sparse/baselines/kannolo/kannolo_mt_ex.py -h
```

**Not on Perlmutter?** Activating the venv is usually enough; the preload works around Perlmutter's compiler modules.

## 1. Throughput and build time against the baselines (fig_qps_recall, fig_buildtime)

The final sweep lives in `final_sweep/`. The runner's header lists its presets and every job to submit:

```bash
cd $REPO/sparse/scripts/final_sweep
# MS MARCO v1 -> results/final_sweep/full_sweep_msmarco_full_k8-16_s384/
X=ALL,OVERLAP_KS=8-16,OUT_TAG=s384
sbatch --export=$X,PRESET=alpha,ALPHAS_LIST=0.75-0.8-0.85-0.9 run_final_sweep_perlmutter.sh
sbatch --export=$X,PRESET=grid,M=32,EFCS=200-400-800-1600 run_final_sweep_perlmutter.sh
sbatch --export=$X,PRESET=grid,M=48,EFCS=800-1600 run_final_sweep_perlmutter.sh
sbatch --export=$X,PRESET=lowrec,ALPHAS_LIST=0.65-0.7-0.75-0.8-0.85 run_final_sweep_perlmutter.sh
# NQ -> results/final_sweep/full_sweep_nq_splade_k16-24_s384/
X=ALL,SPKNN_DATASET=nq_splade,OVERLAP_KS=16-24,OUT_TAG=s384
sbatch --export=$X,PRESET=alpha,ALPHAS_LIST=0.65-0.7-0.725-0.75-0.8 run_final_sweep_perlmutter.sh
sbatch --export=$X,PRESET=grid,M=32,EFCS=200-400-800-1600 run_final_sweep_perlmutter.sh
sbatch --export=$X,PRESET=grid,M=64,EFCS=400-800 run_final_sweep_perlmutter.sh
sbatch --export=$X,PRESET=lowrec,ALPHAS_LIST=0.6-0.65-0.7-0.75-0.8 run_final_sweep_perlmutter.sh
# MS MARCO v2 (128 threads) -> results/final_sweep/full_sweep_msmarco_v2_splade_k8-16/
sbatch --cpus-per-task=256 --time=08:00:00 \
  --export=ALL,SPKNN_DATASET=msmarco_v2_splade,PRESET=grid,M=32,EFCS=200,OVERLAP_KS=8-16 run_final_sweep_perlmutter.sh
sbatch --cpus-per-task=256 --time=14:00:00 \
  --export=ALL,SPKNN_DATASET=msmarco_v2_splade,PRESET=grid,M=32,EFCS=800,OVERLAP_KS=8-16 run_final_sweep_perlmutter.sh
```

Then, for each dataset, build the tables and the Pareto fronts against every baseline CSV in `results/baselines/<ds>/`.
fig_qps_recall and fig_buildtime read these fronts:

```bash
R=$REPO/sparse/scripts/results/final_sweep
python analyze_final_sweep.py msmarco_full --overlap-ks 8-16 --dir $R/full_sweep_msmarco_full_k8-16_s384 \
  --out $R/final_sweep_msmarco_full_k8-16_s384
DATASET=msmarco_full OVERLAP_KS=8-16 SWEEP=$R/full_sweep_msmarco_full_k8-16_s384 \
  OUT=$R/figures_msmarco_full_k8-16_s384 bash make_final_figures.sh
```

For `nq_splade`, run the same commands with `16-24` and the `_k16-24_s384` folders. MS MARCO v2 uses the default
folders: `python analyze_final_sweep.py msmarco_v2_splade --overlap-ks 8-16` and
`DATASET=msmarco_v2_splade OVERLAP_KS=8-16 bash make_final_figures.sh`.

Each baseline (SEISMIC, kANNolo, PyANNS, GrassRMA, SINDI) has its own runner in `sparse/baselines/<method>/` and writes
its CSVs to `results/baselines/<dataset>/<method>/`. When a baseline driver finds a saved index, it loads it and
records an `IndexSec` of 0. To measure build time, point `SPKNN_OUT` at a new folder so the index is built from
scratch, for example:

```bash
cd $REPO/sparse/baselines/kannolo
sbatch --time=02:00:00 --export=ALL,SPKNN_DATASET=msmarco_full,SPKNN_OUT=$SCRATCH/datasets/SpKNN/msmarco_full/kannolo_buildtime,M=32,EFC=200,EF_LIST=100,EARLY_EXIT_LIST=none,REPEATS=1,WARMUP=0,TAG=buildtime run_kannolo_perlmutter.sh
```

## 2. Ablation (fig_ladder_curves, fig_time_split, fig_kernels, fig_pruning_k, fig_stops, fig_slot_size)

The ablation runners are in `ablation/`. The commands below run MS MARCO v1. For NQ, add `SPKNN_DATASET=nq_splade` to
the exports, and where a K pair is given, use the NQ pair `OVERLAP_KS=16-24`.

| figure | submit | analyze |
| --- | --- | --- |
| fig_ladder_curves | `sbatch --export=ALL,SLOT_SIZE=384,OVERLAP_KS=8-16 run_ladder_perlmutter.sh` | `python analyze_ladder.py <ds> k8-16_s384` |
| fig_time_split | `sbatch --export=ALL,SLOT_SIZE=384 run_time_split_perlmutter.sh` | `python analyze_time_split.py <ds> s384` |
| fig_kernels | `sbatch --export=ALL,SLOT_SIZE=384 run_kernel_bench_perlmutter.sh` | `python analyze_kernel_bench.py <ds> s384` |

Each of the three parameter studies (pruning K, stops and slot size) averages three independent jobs over a dense ef
grid, and every job builds its own graph on its own node. Submit each command three times, then average and analyze
the runs:

```bash
cd $REPO/sparse/scripts/ablation
sbatch --export=ALL,SLOT_SIZE=384,EF_GRID=dense,OUT_TAG=rep run_pruning_k_perlmutter.sh    # K = 8, 16, 24, 30, 32
sbatch --export=ALL,EF_GRID=dense,OUT_TAG=rep run_stops_perlmutter.sh
for e in 200 1600; do      # slot size: one job per graph
  sbatch --export=ALL,EFCS=$e,SIZE_SET=all,LAYOUT_SET=packed_off,EF_GRID=dense,OUT_TAG=packed_rep run_slot_size_perlmutter.sh
done
# once all jobs are done (per dataset):
python average_runs.py ../results/ablation/gate_k_<ds>_s384_rep      # -> <folder>_avg/ and <folder>_job1..3/
python average_runs.py ../results/ablation/stops_<ds>_rep
python average_runs.py ../results/ablation/slot_size_<ds>_packed_rep
python analyze_pruning_k.py <ds> s384_rep_avg
python analyze_stops.py <ds> rep_avg
python analyze_slot_size.py <ds> packed_rep_avg
```

Every study writes its results to `results/ablation/`.

## 3. Motivation (fig_motivation, fig_overlap_pruning)

fig_motivation reads the outcome counts in `results/motivation/outcome_<dataset>/`. They come from
`sparse_hnsw_sweep_outcome`, a build of the sweep that counts what happens to every neighbor it scores
(`-DCOGS_OUTCOME`). To regenerate them:

```bash
cd $REPO/sparse/scripts/motivation
sbatch run_outcome_perlmutter.sh                                     # -> results/motivation/outcome_msmarco_full_rerun/
sbatch --export=ALL,SPKNN_DATASET=nq_splade run_outcome_perlmutter.sh
cd ../figures && python fig_motivation.py rerun                      # draws the figure from the rerun
```

fig_overlap_pruning shows, on MS MARCO v1, how much queries and documents overlap and what dimension overlap pruning
keeps. It reads two sources. The document and query-document counts in panel (a) come from `dataset_overlap.py`,
which reads the dataset files and takes a few minutes on a login node. The candidate counts in panel (a) and all of
panel (b) come from the `ov_<n>` and `<class>_first_<r>` columns of an outcome run, in
`results/motivation/outcome_msmarco_full_firsthit/`. To regenerate them:

```bash
cd $REPO/sparse/scripts/motivation
python dataset_overlap.py msmarco_full                                  # -> results/motivation/overlap_msmarco_full/
sbatch --export=ALL,OUT_TAG=firsthit_rerun run_outcome_perlmutter.sh
cd ../figures && python fig_overlap_pruning.py firsthit_rerun
```

`figures/fig_overlap_pruning.ipynb` draws the same two panels and writes `fig_overlap_pruning_{a,b}.pdf` to
`results/figures/fig_overlap_pruning_notebook/`. They look identical to the script's output.

## 4. Drawing the figures

```bash
module load python/3.13-26.11.0
cd $REPO/sparse/scripts/figures
python tab_buildtime.py                       # fig_buildtime reads its TSV
for f in fig_*.py; do python $f; done
python tab_ladder_steps.py                    # per-step speedup table for the ablation text
```

Each figure goes to its own subfolder of `results/figures/`, with one file per panel, the full figure and the legend,
each as `.pdf` and `.png`. The plotted values go to `<figure>.tsv` next to them. Each figure script's docstring says
what the figure shows and which data it reads.
