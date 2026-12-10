#!/usr/bin/env python3
"""Count nonzeros per vector and query-document overlap (the data for panel a of fig_overlap_pruning).

It memory-maps the dataset files the runners use (sparse/data/<dataset>/, big-ann CSR binary: int64 nrow, ncol, nnz,
int64 indptr[nrow + 1], int32 indices[nnz], float32 data[nnz]). Explicit zeros are not counted as nonzeros. The
output, results/motivation/overlap_<dataset>/dataset_hist.tsv, has one row per (series, value, count):
  doc_nnz    documents by their number of nonzeros
  query_nnz  queries by their number of nonzeros
  query_doc  query-document pairs by the number of nonzeros they share. Every query is paired with a uniform random
             sample of documents (--sample, fixed seed), and pairs that share nothing are included.
The candidate counts in the same panel, the documents the search actually scores, come from
motivation/run_outcome_perlmutter.sh. fig_overlap_pruning uses msmarco_full only.

Usage:
    module load python/3.13-26.11.0
    python dataset_overlap.py msmarco_full      # a few minutes on a login node
    python dataset_overlap.py nq_splade         # not drawn by any paper figure
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent / "data"
FILES = {"msmarco_full": ("base_full.csr", "queries.dev.csr"), "nq_splade": ("base_nq.csr", "queries.test.csr")}


def open_csr(path):
    """(indptr, indices, data, ncol) of a big-ann CSR file, memory-mapped."""
    nrow, ncol, nnz = (int(v) for v in np.fromfile(path, dtype=np.int64, count=3))
    off = 24 + 8 * (nrow + 1)
    return (np.memmap(path, np.int64, "r", 24, (nrow + 1,)), np.memmap(path, np.int32, "r", off, (nnz,)),
            np.memmap(path, np.float32, "r", off + 4 * nnz, (nnz,)), ncol)


def row_nnz(indptr, data, step=1 << 20):
    """Nonzeros of every row, read in blocks of rows."""
    out = np.empty(len(indptr) - 1, np.int64)
    for a in range(0, len(out), step):
        b = min(a + step, len(out))
        c = np.concatenate([[0], np.cumsum(data[indptr[a]:indptr[b]] != 0)])
        out[a:b] = c[indptr[a + 1:b + 1] - indptr[a]] - c[indptr[a:b] - indptr[a]]
    return out


def pattern(indptr, indices, data, rows, ncol):
    """0/1 CSR matrix of the nonzero pattern of `rows`."""
    lo, hi = np.asarray(indptr[rows]), np.asarray(indptr[rows + 1])
    idx = np.concatenate([indices[a:b] for a, b in zip(lo, hi)])
    val = np.concatenate([data[a:b] for a, b in zip(lo, hi)])
    m = sp.csr_matrix(((val != 0).astype(np.int32), idx, np.concatenate([[0], np.cumsum(hi - lo)])),
                      shape=(len(rows), ncol))
    m.eliminate_zeros()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=FILES)
    ap.add_argument("--sample", type=int, default=100_000, help="documents each query is compared with")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    base, queries = (DATA / a.dataset / f for f in FILES[a.dataset])
    bp, bi, bd, ncol = open_csr(base)
    qp, qi, qd, qcol = open_csr(queries)
    assert qcol == ncol, (qcol, ncol)
    nq = len(qp) - 1
    doc = row_nnz(bp, bd)
    q = pattern(qp, qi, qd, np.arange(nq), ncol)
    rows = np.sort(np.random.default_rng(a.seed).choice(len(doc), size=a.sample, replace=False))
    dt = pattern(bp, bi, bd, rows, ncol).T.tocsr()
    pairs = np.zeros(int(q.getnnz(axis=1).max()) + 1, np.int64)
    for s in range(0, nq, 256):  # shared nonzeros = (0/1 queries) x (0/1 documents)^T, a block of queries at a time
        p = (q[s:s + 256] @ dt).tocsr()
        pairs += np.bincount(p.data, minlength=len(pairs))
        pairs[0] += p.shape[0] * p.shape[1] - p.nnz
    out = HERE.parent / "results" / "motivation" / f"overlap_{a.dataset}"
    out.mkdir(parents=True, exist_ok=True)
    rows_out = []
    for name, counts in (("doc_nnz", np.bincount(doc)), ("query_nnz", np.bincount(q.getnnz(axis=1))),
                         ("query_doc", pairs)):
        v = np.arange(len(counts))
        rows_out.append(pd.DataFrame(dict(series=name, value=v, count=counts)))
        print(f"{a.dataset} {name}: n={counts.sum():,} mean={(v * counts).sum() / counts.sum():.2f} "
              f"median={v[np.searchsorted(np.cumsum(counts), counts.sum() / 2)]} zero={counts[0] / counts.sum():.4f}")
    pd.concat(rows_out).to_csv(out / "dataset_hist.tsv", sep="\t", index=False)
    print(f"wrote {out / 'dataset_hist.tsv'} ({a.sample:,} sampled documents, seed {a.seed})")


if __name__ == "__main__":
    main()
