// bench_distance: a microbenchmark for the distance kernels (the data behind fig_kernels).
//
// Each kernel is timed on one core, outside the search, over random base rows read in batches of 32 (about one
// neighbor list). Comparing kernels shows what each optimization step buys, and the control kernels split the cost
// of the dense kernel into memory and compute.
//
// Kernels, in the order of the paper's steps:
//   merge             sorted-list merge of the query and a row, on fp16 rows (SS-HC)
//   dense-fp16        the query is scattered into a dense array once, and each row gathers from it (SD-HC)
//   packed            the same gather on 8-bit quantized rows stored back to back (SD-QC)
//   slots             the quantized rows in fixed 64 B slots, so a row's address is base + id * slot (SD-QF)
//   gate<K>           the dimension overlap pruning check on its own: does any of the row's first K term IDs appear
//                     in the query? (The kernel keeps its old name because the analysis scripts parse it.)
//   inline<K>         the check, then the slots kernel on the rows that pass (SD-QF-P)
//
// Control kernels for dense-fp16:
//   floor-alu         dense-fp16 on 16 rows that stay in L1, which gives the compute floor
//   floor-mem         reads the same bytes with no arithmetic, which gives the memory floor
//   dense-fp16-pf     dense-fp16 with a prefetch of each batch, as searchLayer does
//   dense-fp16-stage  copies each batch into a scratch buffer first, then computes
//
// The merge is slow on memory because every step depends on data it has just loaded. The dense gather avoids that
// chain but adds a second random stream, the dense query (dim x 4 B, which lives in L2); floor-alu includes its cost.
//
// How to read the output:
//   memory share      = (dense-fp16 - floor-alu) / dense-fp16
//   fusion penalty    = dense-fp16 - (floor-alu + floor-mem), positive when loads and arithmetic do not overlap
//   pipelining bound  = max(floor-alu, floor-mem)
//   The ratio of two neighboring steps (merge / dense-fp16, dense-fp16 / packed, packed / slots, slots / inline<K>)
//   is what the later step buys.
//
// Usage:
//   bench_distance <base.csr> <queries.csr> [ncalls=2000000] [kernels=all] [maxrow=0] [reps=1] [alpha=1.0]
//                  [slot_size=384] [query=0]
//   kernels    comma-separated kernel names, or all. Run one kernel per process under perf_groups.sh for clean
//              counters. The old numbers 1 to 8 still work.
//   maxrow     draw rows only from the first maxrow rows (0 = all). A comma-separated list sweeps several
//              working-set sizes after a single load.
//   reps       repeat everything; on a busy node, take the best repetition.
//   alpha      mass-ratio pruning applied before timing. Use the index's alpha: the search only reads pruned rows.
//   slot_size  slot size in bytes, a multiple of 64. 0 skips slots, gate<K> and inline<K>.
//   query      the query used for every call (the check's pass rate depends on it).

#include <unistd.h>
#include "csr_matrix.h"
#include "prune.h"
#include "quant_csr.h"
#include "perf_ctl.h"
#include <algorithm>
#include <chrono>
#include <map>
#include <random>
#include <vector>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

static const int HOPS_BATCH = 32; // ~= level-0 degree (2*M with M=16)

// The fp16 dense kernel: SPARSE_HNSW::distanceDense(), verbatim.
__attribute__((always_inline)) static inline float dense(const float* qd, const IndiceDataPair* p, uint32_t pn) {
    float res = 0.0f;
#pragma omp simd reduction(+ : res)
    for (uint32_t i = 0; i < pn; ++i) {
        res += static_cast<float>(p[i].data) * qd[p[i].indice];
    }
    return 1.0f - res;
}

// SPARSE_HNSW::distance(): branchless sorted-list merge (graph build; in the search only for SS-HC).
__attribute__((always_inline)) static inline float merge(const IndiceDataPair* q, uint32_t qn, const IndiceDataPair* p,
                                                         uint32_t pn) {
    const IndiceDataPair* qe = q + qn;
    const IndiceDataPair* pe = p + pn;
    float res = 0;
    while (q < qe && p < pe) {
        const int32_t qc = q->indice;
        const int32_t pc = p->indice;
        res += (qc == pc) ? static_cast<float>(q->data) * static_cast<float>(p->data) : 0.0f;
        q += (qc <= pc);
        p += (pc <= qc);
    }
    return 1.0f - res;
}

// SPARSE_HNSW::distanceQuant() on one u8 row (packed and slots: same row format)
__attribute__((always_inline)) static inline float quant(const float* qd, const uint8_t* p) {
    uint16_t n16;
    _Float16 scale16;
    std::memcpy(&n16, p, sizeof(n16));
    std::memcpy(&scale16, p + 2, sizeof(scale16));
    const uint32_t pn = n16;
    const uint16_t* idx = reinterpret_cast<const uint16_t*>(p + sparse_hnsw::QuantCSR::kHeader);
    const uint8_t* code = p + sparse_hnsw::QuantCSR::kHeader + 2 * static_cast<size_t>(pn);
    float res = 0.0f;
#pragma omp simd reduction(+ : res)
    for (uint32_t i = 0; i < pn; ++i) {
        res += static_cast<float>(code[i]) * qd[idx[i]];
    }
    return 1.0f - res * static_cast<float>(scale16);
}

// SPARSE_HNSW::inlinePasses(): true if a query term is among the row's first K IDs.
__attribute__((always_inline)) static inline bool overlapCheck(const float* qd, const uint8_t* p, uint32_t K) {
    uint16_t n16;
    std::memcpy(&n16, p, sizeof(n16));
    const uint16_t* idx = reinterpret_cast<const uint16_t*>(p + sparse_hnsw::QuantCSR::kHeader);
    for (uint32_t j = 0, e = std::min<uint32_t>(n16, K); j < e; ++j) {
        if (qd[idx[j]] != 0.0f) return true;
    }
    return false;
}

// Streaming read of a row, no ALU: isolates memory.
__attribute__((always_inline)) static inline uint64_t stream_row(const IndiceDataPair* p, uint32_t pn) {
    uint64_t acc = 0;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(p);
    for (uint32_t i = 0; i < pn; ++i) acc += w[i];
    return acc;
}

template <typename F> static void timeit(const char* name, uint64_t ncalls, double bytes, F&& f) {
    perf_ctl::enable();
    auto t0 = std::chrono::steady_clock::now();
    volatile double sink = f();
    auto t1 = std::chrono::steady_clock::now();
    perf_ctl::disable();
    (void)sink;
    double sec = std::chrono::duration<double>(t1 - t0).count();
    printf("%-24s %8.1f ns/call   %7.2f GB/s   (%.2f s)\n", name, sec * 1e9 / ncalls, bytes / sec / 1e9, sec);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr,
                "usage: %s <base.csr> <queries.csr> [ncalls=2000000] "
                "[kernels=all] [maxrow=0[,maxrow...]] [reps=1] [alpha=1.0] [slot_size=384] [query=0]\n",
                argv[0]);
        return 1;
    }
    uint64_t NCALL = (argc > 3) ? strtoull(argv[3], nullptr, 10) : 2000000ULL;
    // Kernels to run (empty = all); old numbers map to names.
    static const char* kLegacy[] = {
        "", "floor-alu", "floor-mem", "dense-fp16", "dense-fp16-pf", "dense-fp16-stage", "merge", "packed", "slots"};
    std::vector<std::string> want;
    std::vector<uint32_t> overlap_ks; // K of each requested gate<K> / inline<K>
    {
        std::string spec = (argc > 4) ? argv[4] : "all", tok;
        for (size_t a = 0, b; a <= spec.size(); a = b + 1) {
            b = std::min(spec.find(',', a), spec.size());
            tok = spec.substr(a, b - a);
            if (tok.empty() || tok == "all" || tok == "0") continue;
            if (std::isdigit(static_cast<unsigned char>(tok[0]))) tok = kLegacy[std::min(atoi(tok.c_str()), 8)];
            want.push_back(tok);
            for (const char* g : {"gate", "inline"})
                if (tok.rfind(g, 0) == 0) overlap_ks.push_back(static_cast<uint32_t>(atoi(tok.c_str() + strlen(g))));
        }
        if (want.empty()) overlap_ks = {16};
    }
    auto on = [&](const std::string& name) {
        return want.empty() || std::find(want.begin(), want.end(), name) != want.end();
    };
    int reps = (argc > 6) ? atoi(argv[6]) : 1;
    float alpha = (argc > 7) ? strtof(argv[7], nullptr) : 1.0f;
    const uint32_t slot_size = (argc > 8) ? static_cast<uint32_t>(atoi(argv[8])) : 384u;
    const uint32_t qid = (argc > 9) ? static_cast<uint32_t>(atoi(argv[9])) : 0u;

    // Working-set sizes to sweep, in order. 0 = the whole base matrix.
    std::vector<long> ws_list;
    {
        std::string spec = (argc > 5) ? argv[5] : "0";
        size_t pos = 0;
        while (pos <= spec.size()) {
            size_t comma = spec.find(',', pos);
            if (comma == std::string::npos) comma = spec.size();
            std::string tok = spec.substr(pos, comma - pos);
            pos = comma + 1;
            if (!tok.empty()) ws_list.push_back(atol(tok.c_str()));
        }
        if (ws_list.empty()) ws_list.push_back(0);
    }

    CSRMatrix* Dp = new CSRMatrix(argv[1], true);
    CSRMatrix Q(argv[2], true);
    printf("base nrow=%ld nnz=%ld avg_nnz=%.1f  data=%.0f MB\n", (long)Dp->nrow, (long)Dp->nnz,
           (double)Dp->nnz / Dp->nrow, Dp->nnz * 4.0 / 1e6);

    // Prune as the index does, before timing; free the unpruned copy.
    if (alpha < 1.0f) {
        const int64_t nnz_before = Dp->nnz;
        auto p0 = std::chrono::steady_clock::now();
        CSRMatrix* pruned = sparse_hnsw::pruneMatrixWithAlpha(Dp, alpha);
        delete Dp;
        Dp = pruned;
        auto p1 = std::chrono::steady_clock::now();
        printf("pruned alpha=%.3f in %.1f s: nnz %ld -> %ld (keep_frac=%.4f), "
               "avg_row %.0f -> %.0f B, data=%.0f MB\n",
               alpha, std::chrono::duration<double>(p1 - p0).count(), (long)nnz_before, (long)Dp->nnz,
               (double)Dp->nnz / nnz_before, (double)nnz_before / Dp->nrow * 4.0, (double)Dp->nnz / Dp->nrow * 4.0,
               Dp->nnz * 4.0 / 1e6);
    } else {
        printf("alpha=1.0: no pruning (NOTE: the real search streams PRUNED rows "
               "-- pass the index's alpha to compare)\n");
    }
    CSRMatrix& D = *Dp;

    // One query row, resident across all calls.
    const IndiceDataPair* qv = Q.indices_data + Q.indptr[qid];
    const uint32_t qn = static_cast<uint32_t>(Q.indptr[qid + 1] - Q.indptr[qid]);

    // Scatter it as SearchScratch::scatterQuery does. q_dense misses L1, fits L2; the real L2 size is printed.
    const int dim = static_cast<int>(D.ncol);
    std::vector<float> q_dense(static_cast<size_t>(dim), 0.0f);
    for (uint32_t i = 0; i < qn; ++i) q_dense[qv[i].indice] = static_cast<float>(qv[i].data);

    sparse_hnsw::QuantCSR QC;
    QC.build(D);
    printf("quantized copy: %.0f MB (%.1f B/row) vs fp16 %.0f MB (%.1f B/row) "
           "-> %.3fx fewer row bytes\n",
           QC.blob.size() / 1e6, (double)QC.blob.size() / D.nrow, D.nnz * 4.0 / 1e6, (double)D.nnz * 4.0 / D.nrow,
           (D.nnz * 4.0 / D.nrow) / ((double)QC.blob.size() / D.nrow));
    sparse_hnsw::QuantSlots QS;
    if (slot_size > 0) {
        QS.build(D, slot_size);
        printf("slotted copy: %u B slots, %ld overflow rows, %.0f MB\n", slot_size, (long)QS.overflow_rows,
               QS.bytes() / 1e6);
    }
    // gate<K> / inline<K>: slots with the K heaviest IDs first (line 0), as in the engine.
    std::map<uint32_t, sparse_hnsw::QuantSlots> topk;
    for (uint32_t K : overlap_ks) {
        if (slot_size > 0 && K >= 1 && K <= 30 && !topk.count(K)) topk[K].build(D, slot_size, K);
    }
    long l1b = sysconf(_SC_LEVEL1_DCACHE_SIZE);
    long l2b = sysconf(_SC_LEVEL2_CACHE_SIZE);
    printf("query nnz=%u  dim=%d  q_dense=%.0f KB (L1=%ld KB, L2=%ld KB)\n", qn, dim, dim * 4.0 / 1024,
           l1b > 0 ? l1b / 1024 : 32, l2b > 0 ? l2b / 1024 : 512);

    auto bytes_of = [&](const std::vector<uint32_t>& v, uint64_t n) {
        double b = 0;
        for (uint64_t i = 0; i < n; ++i) {
            uint32_t id = v[i % v.size()];
            b += (D.indptr[id + 1] - D.indptr[id]) * 4.0;
        }
        return b;
    };

    perf_ctl::init();
    const float* qd = q_dense.data();

    // Scratch for dense-fp16-stage.
    uint32_t maxnnz = 0;
    for (int64_t r = 0; r < D.nrow; ++r) {
        uint32_t n = static_cast<uint32_t>(D.indptr[r + 1] - D.indptr[r]);
        if (n > maxnnz) maxnnz = n;
    }
    std::vector<IndiceDataPair> gbuf(static_cast<size_t>(HOPS_BATCH) * maxnnz);
    memset(gbuf.data(), 0, gbuf.size() * sizeof(IndiceDataPair)); // pre-fault pages

    for (long maxrow : ws_list) {
        // Fixed seed: working sets differ only in how far the ids spread.
        std::mt19937 rng(1234);
        long nr = (maxrow > 0 && maxrow < D.nrow) ? maxrow : D.nrow;
        std::uniform_int_distribution<uint32_t> pick(0, nr - 1);
        printf("working set: %ld rows = %.1f MB\n\n", nr, (D.indptr[nr] - D.indptr[0]) * 4.0 / 1e6);

        // Random ids, read in HOPS_BATCH-row batches.
        std::vector<uint32_t> ids(NCALL);
        for (auto& x : ids) x = pick(rng);

        // Hot set: 16 rows (~8 KB) -> resident in the 32 KiB L1d.
        std::vector<uint32_t> hot(16);
        for (auto& x : hot) x = pick(rng);

        double cold_bytes = bytes_of(ids, NCALL);
        double hot_bytes = bytes_of(hot, NCALL);

        for (int rep = 0; rep < reps; ++rep) {
            if (reps > 1) printf("--- rep %d/%d ---\n", rep + 1, reps);

            // floor-alu: ALU + q_dense gather, rows in L1.
            if (on("floor-alu"))
                timeit("floor-alu", NCALL, hot_bytes, [&] {
                    double s = 0;
                    for (uint64_t i = 0; i < NCALL; ++i) {
                        uint32_t id = hot[i & 15];
                        s += dense(qd, D.indices_data + D.indptr[id], D.indptr[id + 1] - D.indptr[id]);
                    }
                    return s;
                });

            // floor-mem: same bytes, no ALU.
            if (on("floor-mem"))
                timeit("floor-mem", NCALL, cold_bytes, [&] {
                    uint64_t s = 0;
                    for (uint64_t i = 0; i < NCALL; ++i) {
                        uint32_t id = ids[i];
                        s += stream_row(D.indices_data + D.indptr[id], D.indptr[id + 1] - D.indptr[id]);
                    }
                    return (double)s;
                });

            // dense-fp16: cold rows.
            if (on("dense-fp16"))
                timeit("dense-fp16", NCALL, cold_bytes, [&] {
                    double s = 0;
                    for (uint64_t i = 0; i < NCALL; ++i) {
                        uint32_t id = ids[i];
                        s += dense(qd, D.indices_data + D.indptr[id], D.indptr[id + 1] - D.indptr[id]);
                    }
                    return s;
                });

            // dense-fp16-pf: + batch prefetch (as searchLayer).
            if (on("dense-fp16-pf"))
                timeit("dense-fp16-pf", NCALL, cold_bytes, [&] {
                    double s = 0;
                    for (uint64_t b = 0; b + HOPS_BATCH <= NCALL; b += HOPS_BATCH) {
                        for (int j = 0; j < HOPS_BATCH; ++j) { // prefetch the batch
                            const char* v = (const char*)(D.indices_data + D.indptr[ids[b + j]]);
                            __builtin_prefetch(v, 0, 2);
                            __builtin_prefetch(v + 64, 0, 2);
                            __builtin_prefetch(v + 128, 0, 2);
                            __builtin_prefetch(v + 192, 0, 2);
                            __builtin_prefetch(v + 256, 0, 2);
                            __builtin_prefetch(v + 320, 0, 2);
                            __builtin_prefetch(v + 384, 0, 2);
                            __builtin_prefetch(v + 448, 0, 2);
                        }
                        for (int j = 0; j < HOPS_BATCH; ++j) {
                            uint32_t id = ids[b + j];
                            s += dense(qd, D.indices_data + D.indptr[id], D.indptr[id + 1] - D.indptr[id]);
                        }
                    }
                    return s;
                });

            // dense-fp16-stage: copy the batch's rows to scratch (addresses known up front), then compute.
            if (on("dense-fp16-stage"))
                timeit("dense-fp16-stage", NCALL, cold_bytes, [&] {
                    double s = 0;
                    std::vector<uint32_t> off(HOPS_BATCH + 1);
                    for (uint64_t b = 0; b + HOPS_BATCH <= NCALL; b += HOPS_BATCH) {
                        uint32_t o = 0;
                        for (int j = 0; j < HOPS_BATCH; ++j) { // gather phase
                            uint32_t id = ids[b + j];
                            uint32_t st = static_cast<uint32_t>(D.indptr[id]);
                            uint32_t n = static_cast<uint32_t>(D.indptr[id + 1]) - st;
                            off[j] = o;
                            memcpy(gbuf.data() + o, D.indices_data + st, n * sizeof(IndiceDataPair));
                            o += n;
                        }
                        off[HOPS_BATCH] = o;
                        for (int j = 0; j < HOPS_BATCH; ++j) { // compute phase
                            s += dense(qd, gbuf.data() + off[j], off[j + 1] - off[j]);
                        }
                    }
                    return s;
                });

            // merge: same rows.
            if (on("merge"))
                timeit("merge", NCALL, cold_bytes, [&] {
                    double s = 0;
                    for (uint64_t i = 0; i < NCALL; ++i) {
                        uint32_t id = ids[i];
                        s += merge(qv, qn, D.indices_data + D.indptr[id], D.indptr[id + 1] - D.indptr[id]);
                    }
                    return s;
                });

            // packed: u8 rows; GB/s counts its own (smaller) bytes.
            if (on("packed")) {
                double qbytes = 0;
                for (uint64_t i = 0; i < NCALL; ++i) qbytes += QC.rowBytes(ids[i]);
                timeit("packed", NCALL, qbytes, [&] {
                    double s = 0;
                    for (uint64_t i = 0; i < NCALL; ++i) {
                        s += quant(q_dense.data(), QC.blob.data() + QC.row_off[ids[i]]);
                    }
                    return s;
                });
            }

            // slots: packed's bytes at base + id * slot_size (no offset load); overflow rows via a pointer.
            if (slot_size > 0 && on("slots")) {
                double sbytes = 0;
                for (uint64_t i = 0; i < NCALL; ++i) sbytes += sparse_hnsw::QuantSlots::rowBytes(QS.row(ids[i]));
                timeit("slots", NCALL, sbytes, [&] {
                    double s = 0;
                    for (uint64_t i = 0; i < NCALL; ++i) {
                        s += quant(q_dense.data(), QS.row(ids[i]));
                    }
                    return s;
                });
            }

            // gate<K>: the check alone (line 0, 64 B); inline<K>: + score the rows that pass (+ their bytes).
            for (auto& [K, TS] : topk) {
                uint64_t pass = 0;
                for (uint64_t i = 0; i < NCALL; ++i) pass += overlapCheck(qd, TS.row(ids[i]), K);
                double ibytes = 64.0 * NCALL;
                for (uint64_t i = 0; i < NCALL; ++i)
                    if (overlapCheck(qd, TS.row(ids[i]), K))
                        ibytes += sparse_hnsw::QuantSlots::rowBytes(TS.row(ids[i]));
                const std::string g = "gate" + std::to_string(K), in = "inline" + std::to_string(K);
                if (on(g))
                    timeit(g.c_str(), NCALL, 64.0 * NCALL, [&] {
                        double s = 0;
                        for (uint64_t i = 0; i < NCALL; ++i) s += overlapCheck(qd, TS.row(ids[i]), K);
                        return s;
                    });
                if (on(in))
                    timeit(in.c_str(), NCALL, ibytes, [&] {
                        double s = 0;
                        for (uint64_t i = 0; i < NCALL; ++i) {
                            const uint8_t* row = TS.row(ids[i]);
                            if (overlapCheck(qd, row, K)) s += quant(qd, row);
                        }
                        return s;
                    });
                if (on(g) || on(in))
                    printf("%-24s pass rate %.1f%% (query %u)\n", g.c_str(), 100.0 * pass / NCALL, qid);
            }
        }

        printf("\navg bytes/call: cold=%.0f hot=%.0f  (v5 scratch max=%zu KB, ~%.0f KB avg/batch)\n\n",
               cold_bytes / NCALL, hot_bytes / NCALL, gbuf.size() * sizeof(IndiceDataPair) / 1024,
               HOPS_BATCH * (cold_bytes / NCALL) / 1024);
        fflush(stdout);
    } // working-set sweep
    return 0;
}
