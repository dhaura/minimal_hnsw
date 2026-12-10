# Experimental setup and parameters (for the paper)

LaTeX table: `tab_params.tex`. Values were read from the result CSVs the figures use (`results/baselines/<ds>/<method>/`,
`results/final_sweep/full_sweep_<ds>_k<KS>_s384/`) and from the runners, not from defaults (2026-11-17).

## Common setup (all methods)

- NERSC Perlmutter CPU node: 2 sockets x 64 cores (AMD EPYC 7763), 512 GB DDR4.
- MS MARCO v1 and NQ: 64 threads on one socket (`numactl --cpunodebind=0-3 --interleave=0-3`, the socket's four NUMA
  nodes), `OMP_PLACES=cores`, `OMP_PROC_BIND=spread`. MS MARCO v2: 128 threads, both sockets,
  `numactl --interleave=all`.
- k = 10, Recall@10 against exact inner-product top 10; all queries (6,980 MS MARCO v1 dev, 3,452 NQ test, 3,903
  MS MARCO v2 dev). One query batch per point; QPS = queries / median of 5 timed runs after 1 warm-up.
- Every method sweeps its build x search grid below; each reported curve is the QPS-recall Pareto front over all
  configurations. Build time (`tab_buildtime`) is the index behind the fastest point at each recall.

## Ours (COGS)

| | MS MARCO v1 | NQ | MS MARCO v2 |
|---|---|---|---|
| graph degree M | 32, 48 | 32, 64 | 32 |
| efC | 200, 400, 800, 1600 (M48: 800, 1600) | 200, 400, 800, 1600 (M64: 400, 800) | 200, 800 |
| mass-ratio pruning alpha (mass kept per doc) | 0.85; 0.65-0.9 at M32 efC200 (low recall) | 0.85; 0.6-0.8 at M32 efC200 | 0.85 |
| rows | u8, per-row fp16 scale, 384 B slots (64 B aligned) | same | same |
| pruning top-K (dimension overlap pruning; top-K IDs in slot line 0) | 8, 16 | 16, 24 | 8, 16 |
| seeds | table: top 8 docs per term; 8 heaviest query terms x 4 docs | same | same |
| ef | 10-1600 (10, 20, 30, 40, 50, 100, 200, 400, 800, 1600) | same | same |
| beta (refine k x beta on full fp16 vectors) | 2, 3, 4, 5, 8 | same | same |
| distance gap stop | off, 0.05, 0.1, 0.15, 0.2, 0.3 | same | same |

The graph is built on the alpha-pruned vectors (search uses them too); the beta refine scores the k x beta candidates
on the full fp16 vectors. Low-recall presets (M32 efC200): ef 10-400, beta 2-4, also runs without seeds.
Headline configuration (work-per-query tables): M32, efC 200, alpha 0.85, beta 3, gap 0.1, K 8 (MS MARCO v1) / 16 (NQ).

## Baselines

| method | build | search | MS MARCO v2 differences |
|---|---|---|---|
| kANNolo | M 32; efC 200, 400, 800, 1600 | ef 10-25,600 (12 values); early exit off, 0.005, 0.01, 0.05, 0.1, 0.25 | efC 400, 800, 1600 |
| GrassRMA | M 32; efC 200, 400, 800, 1600 | ef 10-12,800 (11 values) | efC 200, 800, 1600; ef 20-6,400 |
| PyANNS | R 32 with L 200, 400, 800, 1600; R 48 and R 64 with L 800 | ef 80-4,800 (7 values); budget 0.005-1.0 (14 values) | not run |
| SEISMIC | n_postings 500, 1000, 2000, 3000, 6000; summary energy 0.4-0.8; centroid fraction 0.05-0.4; max fraction 6; doc cut 15; kNN graph 0 or 16 neighbors; sorted on / off | query cut 1-50 (14 values); heap factor 0.7, 0.8, 0.9, 1.0; kNN neighbors used 0, 4, 8, 16 | n_postings 6,000-128,000; summary energy 0.4-0.8; centroid fraction 0.05-0.4; max fraction 3, 6; doc cut 5-40; no kNN graph |
| SINDI | window 50,000; reordering on; no quantization (fp32 values); no term pruning | doc prune 0-0.9 (10 values); query prune 0-0.9 (7 values); candidates 10-5,000 | candidates 10-100,000 |

Notes: PyANNS re-ranks its candidates by exact inner product; that re-ranking is not timed (it only feeds RR@10).
SINDI runs from a GCC build (vsag); every other method from its own release build.
