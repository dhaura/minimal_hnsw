// sparse_profile: shows where the search time goes.
//
// It builds one index the same way sparse_hnsw_sweep does, then runs one or more measurement modes on it. The build
// target compiles sparse_hnsw.cpp with -DSPARSE_HNSW_PROFILE, which adds distance and byte counters and lets the
// engine record and replay distances.
//
// Modes are a comma-separated list of <mode>[@threads][:num_queries], for example batch@64,replay@64,replay@1:2000.
//   batch    Runs searchKNNBatch once, counting perf events only during the search. Prints recall, QPS, distance
//            calls, bytes and 64 B lines per query, overlap pruning checks and rejects, and the per-query recall
//            spread. Run it under perf_groups.sh to get hardware counters.
//   replay   Measures how much of the search time the distance kernel takes. It records every distance once, times
//            the normal search, then times it again while replaying the recorded distances, which repeats the same
//            traversal without reading any rows: distance time = full - replay. With overlap pruning, a fourth pass
//            also replays the pruning decisions, which separates the pruning time (gate_s) from the traversal.
//            Replay calls searchKNN, so it leaves out the beta refine.
//
// Usage:
//   sparse_profile <M> <ef_construction> <ef> <alpha> <beta> <base.csr> <queries.csr> <gt>
//                  [modes=batch] [num_queries=all] [unused=cold] [quantize=0] [seed_top_k=0] [seed_terms=0]
//                  [seed_per_term=1] [patience=0] [slot_size=384] [inline_k=0] [stop_gap=-1] [kernel=dense] [rungs]
//   unused     the 11th argument is read and ignored, so the runners' argument positions stay the same.
//   slot_size  0 stores the quantized rows packed instead of in slots.
//   inline_k   K for dimension overlap pruning (0 = off); needs quantize=1 and slots.
//   stop_gap   turns on the distance-gap stop with this gamma (negative = off).
//   kernel     merge scores fp16 rows with the sorted-list merge; needs quantize=0.
//   rungs      runs the modes once per kernel step on the same graph: merge, dense-fp16, packed, slots, inline<K>.
//              Write a step as name[@ef][/b<beta>][/g<gap>] to override ef, beta or the gap for it; its output
//              starts with "PROF rung=". Needs quantize=1, slots, inline_k=0 and kernel=dense.
//
// Environment:
//   PROF_BUILD_THREADS             threads for the index build (default: all OpenMP threads)
//   OMP_NUM_THREADS                threads for modes that do not give @threads
//   PERF_CTL_FIFO, PERF_ACK_FIFO   set by perf_groups.sh

#include "sparse_hnsw.h"
#include "csr_matrix.h"
#include "perf_ctl.h"
#include <atomic>
#include <unordered_set>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <omp.h>

using namespace sparse_hnsw;

static void get_gt(const std::string gt_path, uint32_t*& I, uint32_t& n, uint32_t& d) {
    std::ifstream infile(gt_path, std::ios::binary);
    if (infile.fail()) {
        std::cerr << std::string("Failed to open file ") + gt_path;
        exit(1);
    }
    infile.read((char*)&n, sizeof(uint32_t));
    infile.read((char*)&d, sizeof(uint32_t));
    I = new uint32_t[n * d];
    infile.read((char*)I, n * d * sizeof(uint32_t));
    infile.close();
}

static float calculate_recall(const std::vector<uint32_t>& predicted_labels, uint32_t* I, uint32_t k,
                              uint32_t num_queries) {
    long total_hits = 0;
    for (uint32_t i = 0; i < num_queries; ++i) {
        std::unordered_set<uint32_t> gt_neighbors(I + (size_t)i * k, I + (size_t)(i + 1) * k);
        for (uint32_t j = 0; j < k; ++j) {
            if (gt_neighbors.count(predicted_labels[(size_t)i * k + j])) total_hits++;
        }
    }
    return static_cast<float>(total_hits) / (static_cast<float>(num_queries) * k);
}

// One "mode[@threads][:nq]" token.
struct ModeSpec {
    std::string name;
    int threads;
    int nq;
};

static std::vector<ModeSpec> parse_modes(const std::string& spec, int def_threads, int def_nq) {
    std::vector<ModeSpec> out;
    size_t pos = 0;
    while (pos <= spec.size()) {
        size_t comma = spec.find(',', pos);
        if (comma == std::string::npos) comma = spec.size();
        std::string tok = spec.substr(pos, comma - pos);
        pos = comma + 1;
        if (tok.empty()) continue;

        ModeSpec m{tok, def_threads, def_nq};
        size_t colon = m.name.find(':');
        if (colon != std::string::npos) {
            m.nq = std::stoi(m.name.substr(colon + 1));
            m.name = m.name.substr(0, colon);
        }
        size_t at = m.name.find('@');
        if (at != std::string::npos) {
            m.threads = std::stoi(m.name.substr(at + 1));
            m.name = m.name.substr(0, at);
        }
        out.push_back(m);
    }
    return out;
}

// ---- batch ----
static void run_batch(const SPARSE_HNSW& index, CSRMatrix* querymatrix, int query_count, uint32_t k, int beta, int ef,
                      uint32_t* I, int threads) {
    index.profReset();
    std::vector<uint32_t> pred_labels;

    perf_ctl::enable();
    auto t0 = std::chrono::steady_clock::now();
    index.searchKNNBatch(querymatrix, query_count, k, ef, pred_labels);
    auto t1 = std::chrono::steady_clock::now();
    perf_ctl::disable();

    double sec = std::chrono::duration<double>(t1 - t0).count();
    uint64_t ndist = index.profNDist();
    uint64_t bytes = index.profBytes();
    uint64_t gbytes = index.profGraphBytes();
    uint64_t rdist = index.profRefineNDist();
    uint64_t rbytes = index.profRefineBytes();
    float recall = calculate_recall(pred_labels, I, k, query_count) * 100.0f;

    std::cout << "PROF search_s=" << sec << " qps=" << query_count / sec << " recall=" << recall << "\n";
    std::cout << "PROF ndist=" << ndist << " bytes=" << bytes << " ndist_per_query=" << (double)ndist / query_count
              << " bytes_per_query=" << (double)bytes / query_count << "\n";
    std::cout << "PROF ns_per_dist=" << sec * 1e9 / ndist << " achieved_GBps=" << bytes / sec / 1e9
              << " GBps_per_thread=" << bytes / sec / 1e9 / threads << "\n";
    std::cout << "PROF graph_bytes=" << gbytes << " graph_frac_of_bytes=" << (double)gbytes / (bytes + gbytes) << "\n";
    // Beta refine: k*beta candidates re-scored on the unpruned rows (distanceDenseRefine, its own symbol for perf;
    // distance() with kernel=merge). Counts only; its time is inside search_s.
    std::cout << "PROF refine_ndist=" << rdist << " refine_bytes=" << rbytes
              << " refine_frac_of_ndist=" << (double)rdist / (ndist + rdist)
              << " refine_frac_of_bytes=" << (double)rbytes / (bytes + rbytes) << "\n";
    // All bytes moved: rows, graph and refine.
    std::cout << "PROF total_bytes=" << (bytes + gbytes + rbytes)
              << " total_GBps=" << (bytes + gbytes + rbytes) / sec / 1e9 << "\n";
    // 64 B row lines: scored rows + the lines the pruning check read for rejected neighbors.
    const double nq = query_count;
    std::cout << "PROF lines_per_query=" << index.profLines() / nq
              << " gate_checks_per_query=" << index.profOverlapChecks() / nq
              << " gate_rejects_per_query=" << index.profOverlapRejects() / nq << "\n";
    // Per-query recall spread.
    std::vector<double> rq(query_count);
    for (int i = 0; i < query_count; ++i) {
        std::unordered_set<uint32_t> gt(I + (size_t)i * k, I + (size_t)(i + 1) * k);
        int hits = 0;
        for (uint32_t j = 0; j < k; ++j) hits += gt.count(pred_labels[(size_t)i * k + j]) ? 1 : 0;
        rq[i] = static_cast<double>(hits) / k;
    }
    std::vector<double> s = rq;
    std::sort(s.begin(), s.end());
    auto pct = [&](double p) { return s[std::min<size_t>(s.size() - 1, static_cast<size_t>(p * s.size()))]; };
    std::cout << "PROF perq_recall_min=" << s.front() << " p5=" << pct(0.05) << " p10=" << pct(0.10)
              << " share_eq1=" << (s.end() - std::lower_bound(s.begin(), s.end(), 1.0)) / nq
              << " share_ge09=" << (s.end() - std::lower_bound(s.begin(), s.end(), 0.9 - 1e-9)) / nq << "\n";
}

// ---- replay ----
static void run_replay(const SPARSE_HNSW& index, CSRMatrix* querymatrix, int query_count, int num_points,
                       uint32_t k_hat, int ef, int threads) {
    // searchLayer is deterministic given the distance values. Sweeps: A records them (untimed), B times the normal
    // search (T_full), C replays A (T_overhead: same traversal, no row reads or prefetches).
    //   distance share = (T_full - T_overhead) / T_full
    // threads > 1: queries in parallel as in searchKNNBatch, so the split includes memory-bandwidth contention.
    std::vector<SearchScratch> scr(threads);
    for (SearchScratch& s : scr) s.prepare(num_points);
    auto sum = [&](uint64_t SearchScratch::* f) {
        uint64_t t = 0;
        for (const SearchScratch& s : scr) t += s.*f;
        return t;
    };
    std::atomic<uint64_t> sink{0};
    // body(query, scratch) for every query on `threads` threads; returns the wall time.
    auto sweep = [&](auto&& body) {
        auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel num_threads(threads)
        {
            SearchScratch& s = scr[omp_get_thread_num()];
#pragma omp for schedule(dynamic, 4)
            for (int i = 0; i < query_count; ++i) {
                body(i, s);
            }
        }
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    // --- sweep A: record distances and pruning decisions ---
    std::vector<std::vector<float>> rec(query_count);
    std::vector<std::vector<uint8_t>> grec(query_count);
    sweep([&](int i, SearchScratch& s) {
        s.record = &rec[i];
        s.overlap_record = &grec[i];
        sink += index.searchKNNProf(i, querymatrix, k_hat, ef, s).size();
        s.record = nullptr;
        s.overlap_record = nullptr;
    });
    size_t recorded = 0, overlap_decisions = 0;
    for (int i = 0; i < query_count; ++i) {
        recorded += rec[i].size();
        overlap_decisions += grec[i].size();
    }
    std::cout << "PROF recorded=" << recorded << "\n";

    // --- sweep B: full search ---
    uint64_t nd_a = sum(&SearchScratch::prof_ndist);
    uint64_t by_a = sum(&SearchScratch::prof_bytes);
    uint64_t gb_a = sum(&SearchScratch::prof_graph_bytes);
    perf_ctl::enable();
    double full_s =
        sweep([&](int i, SearchScratch& s) { sink += index.searchKNNProf(i, querymatrix, k_hat, ef, s).size(); });
    perf_ctl::disable();
    uint64_t ndist = sum(&SearchScratch::prof_ndist) - nd_a;
    uint64_t vec_bytes = sum(&SearchScratch::prof_bytes) - by_a;
    uint64_t graph_bytes = sum(&SearchScratch::prof_graph_bytes) - gb_a;

    // --- sweep C: replay ---
    uint64_t nd_before = sum(&SearchScratch::prof_ndist);
    double ovh_s = sweep([&](int i, SearchScratch& s) {
        s.replay = rec[i].data();
        s.replay_idx = 0;
        sink += index.searchKNNProf(i, querymatrix, k_hat, ef, s).size();
        s.replay = nullptr;
    });
    uint64_t replay_ndist = sum(&SearchScratch::prof_ndist) - nd_before;

    double dist_s = full_s - ovh_s;
    double share = dist_s / full_s;

    // --- sweep D: replay distances AND pruning decisions (only when pruning ran) ---
    double trav_s = ovh_s;
    uint64_t overlap_ndist = ndist;
    if (overlap_decisions > 0) {
        uint64_t nd_d = sum(&SearchScratch::prof_ndist);
        trav_s = sweep([&](int i, SearchScratch& s) {
            s.replay = rec[i].data();
            s.replay_idx = 0;
            s.overlap_replay = grec[i].data();
            s.overlap_replay_idx = 0;
            sink += index.searchKNNProf(i, querymatrix, k_hat, ef, s).size();
            s.replay = nullptr;
            s.overlap_replay = nullptr;
        });
        overlap_ndist = sum(&SearchScratch::prof_ndist) - nd_d;
    }

    std::cout << "PROF full_s=" << full_s << " overhead_s=" << ovh_s << " distance_s=" << dist_s << "\n";
    std::cout << "PROF distance_share=" << share << " overhead_share=" << (1.0 - share) << "\n";
    // Three-way split; gate_s = pruning time (0 without pruning).
    std::cout << "PROF split distance_s=" << dist_s << " gate_s=" << ovh_s - trav_s << " traversal_s=" << trav_s
              << " gate_decisions=" << overlap_decisions
              << " gate_replay_ndist_match=" << (overlap_ndist == ndist ? 1 : 0) << "\n";
    std::cout << "PROF ndist=" << ndist << " ns_per_dist_true=" << dist_s * 1e9 / ndist
              << " ns_per_dist_naive=" << full_s * 1e9 / ndist << "\n";
    // prof_bytes counts doc rows only; graph bytes are not the kernel's.
    std::cout << "PROF vec_bytes=" << vec_bytes << " graph_bytes=" << graph_bytes
              << " graph_frac_of_bytes=" << (double)graph_bytes / (vec_bytes + graph_bytes) << "\n";
    // Validity: the replay must reproduce the traversal exactly.
    std::cout << "PROF replay_ndist=" << replay_ndist << " ndist_match=" << (replay_ndist == ndist ? 1 : 0) << "\n";
    if (replay_ndist != ndist) {
        std::cout << "PROF WARNING: replay diverged from the recorded path; "
                     "distance_share is invalid\n";
    }
    // Replay still scatters q_dense per query: setup, charged to overhead.
    std::cout << "PROF note=replay_includes_query_scatter_in_overhead\n";
}

int main(int argc, char* argv[]) {
    if (argc < 9) {
        std::cerr << "Usage: " << argv[0]
                  << " <M> <ef_construction> <ef> <alpha> <beta>"
                     " <input_filepath> <query_filepath> <gt_filepath>"
                     " [modes=batch] [num_queries=all] [unused=cold] [quantize=0]"
                     " [seed_top_k=0] [seed_terms=0] [seed_per_term=1] [patience=0]"
                     " [slot_size=384] [inline_k=0] [stop_gap=-1] [kernel=dense] [rungs]\n"
                     "   modes: comma-separated <mode>[@threads][:nq] with mode batch or replay, e.g.\n"
                     "          batch@64,replay@64,replay@1:2000\n";
        return 1;
    }

    int M = std::stoi(argv[1]);
    int ef_construction = std::stoi(argv[2]);
    int ef = std::stoi(argv[3]);
    double alpha = std::stod(argv[4]);
    int beta = std::stoi(argv[5]);
    std::string input_filepath = argv[6];
    std::string query_filepath = argv[7];
    std::string gt_filepath = argv[8];
    std::string modes_arg = (argc > 9) ? argv[9] : "batch";
    long nq_arg = (argc > 10) ? std::stol(argv[10]) : 0;
    // argv[11] is ignored (see the header).
    bool quantize = (argc > 12) && (std::stoi(argv[12]) != 0);
    const int seed_top_k = (argc > 13) ? std::stoi(argv[13]) : 0;
    const int seed_terms = (argc > 14) ? std::stoi(argv[14]) : 0;
    const int seed_per_term = (argc > 15) ? std::stoi(argv[15]) : 1;
    const int patience = (argc > 16) ? std::stoi(argv[16]) : 0;
    const int slot_size = (argc > 17) ? std::stoi(argv[17]) : static_cast<int>(SPARSE_HNSW::kDefaultSlotSize);
    const int inline_k = (argc > 18) ? std::stoi(argv[18]) : 0;
    const double stop_gap = (argc > 19) ? std::stod(argv[19]) : -1.0;
    const std::string kernel = (argc > 20) ? argv[20] : "dense";
    const std::string rungs_arg = (argc > 21) ? argv[21] : "";
    if (!rungs_arg.empty() && (!quantize || slot_size == 0 || inline_k > 0 || kernel != "dense")) {
        std::cerr << "rungs needs quantize=1, slot_size > 0, inline_k=0 and kernel=dense\n";
        return 1;
    }
    if (kernel != "dense" && (kernel != "merge" || quantize)) {
        std::cerr << "kernel must be dense or merge (merge needs quantize=0)\n";
        return 1;
    }
    if (slot_size < 0 || slot_size % 64 != 0 || (inline_k > 0 && (!quantize || slot_size == 0))) {
        std::cerr << "slot_size must be 0 or a multiple of 64; inline_k needs quantize=1 and slot_size > 0\n";
        return 1;
    }

    if (alpha > 1.0 || alpha <= 0.0) {
        std::cerr << "Invalid alpha " << alpha << "; expected (0, 1].\n";
        return 1;
    }

    perf_ctl::init();

    CSRMatrix* datamatrix = new CSRMatrix(input_filepath, true);
    CSRMatrix* querymatrix = new CSRMatrix(query_filepath, true);
    int dim = datamatrix->ncol;
    int num_points = datamatrix->nrow;
    int all_queries = querymatrix->nrow;
    if (nq_arg > 0 && nq_arg < all_queries) all_queries = static_cast<int>(nq_arg);

    uint32_t* I = nullptr;
    uint32_t gt_n, k;
    get_gt(gt_filepath, I, gt_n, k);

    int default_threads = omp_get_max_threads();
    int build_threads = default_threads;
    if (const char* bt = getenv("PROF_BUILD_THREADS")) build_threads = std::max(1, atoi(bt));

    std::vector<ModeSpec> modes = parse_modes(modes_arg, default_threads, all_queries);

    std::cout << "PROF config M=" << M << " efC=" << ef_construction << " ef=" << ef << " alpha=" << alpha
              << " beta=" << beta << " k=" << k << " nq=" << all_queries << " build_threads=" << build_threads
              << " dim=" << dim << " npoints=" << num_points << "\n";
    std::cout << "PROF q_dense_KB=" << dim * 4.0 / 1024
              << " avg_row_bytes=" << (double)datamatrix->nnz / num_points * 4.0 << "\n";

    // ---- Index (same recipe as sparse_hnsw_demo) ----
    SPARSE_HNSW index(dim, datamatrix, M, ef_construction, num_points, static_cast<float>(alpha), beta);

    CSRMatrix* pruned_datamatrix = nullptr;
    if (alpha < 1.0) {
        auto p0 = std::chrono::steady_clock::now();
        pruned_datamatrix = index.pruneMatrix(datamatrix);
        index.setPrunedDataMatrix(pruned_datamatrix);
        auto p1 = std::chrono::steady_clock::now();
        std::cout << "PROF prune_s=" << std::chrono::duration<double>(p1 - p0).count()
                  << " nnz_before=" << datamatrix->nnz << " nnz_after=" << pruned_datamatrix->nnz
                  << " keep_frac=" << (double)pruned_datamatrix->nnz / datamatrix->nnz
                  << " avg_row_bytes_pruned=" << (double)pruned_datamatrix->nnz / num_points * 4.0 << "\n";
    } else {
        std::cout << "PROF prune_s=0 keep_frac=1 (alpha=1, no pruning)\n";
    }

    omp_set_num_threads(build_threads);
    auto b0 = std::chrono::steady_clock::now();
    index.addPointsBatch(num_points);
    auto b1 = std::chrono::steady_clock::now();
    std::cout << "PROF build_s=" << std::chrono::duration<double>(b1 - b0).count() << "\n";

    if (quantize) {
        auto q0 = std::chrono::steady_clock::now();
        index.enableQuantizedTraversal(static_cast<uint32_t>(slot_size));
        if (inline_k > 0) {
            index.enableOverlapPruning(static_cast<uint32_t>(inline_k)); // rows rebuilt top-K first
        }
        auto q1 = std::chrono::steady_clock::now();
        const double fp16_row =
            (alpha < 1.0 ? (double)pruned_datamatrix->nnz : (double)datamatrix->nnz) / num_points * 4.0;
        const double u8_row = (double)(index.quantizedBytes() - (size_t)(num_points + 1) * 8) / num_points;
        std::cout << "PROF quantize_s=" << std::chrono::duration<double>(q1 - q0).count()
                  << " quant_MiB=" << index.quantizedBytes() / (1024.0 * 1024.0) << " fp16_row_bytes=" << fp16_row
                  << " u8_row_bytes=" << u8_row << " row_byte_ratio=" << fp16_row / u8_row << "\n";
    }
    if (seed_top_k > 0 && seed_terms > 0) {
        auto s0 = std::chrono::steady_clock::now();
        index.buildSeedTable(static_cast<uint32_t>(seed_top_k));
        index.setSeedParams(seed_terms, seed_per_term);
        auto s1 = std::chrono::steady_clock::now();
        std::cout << "PROF seed_s=" << std::chrono::duration<double>(s1 - s0).count()
                  << " seed_KiB=" << index.seedTableBytes() / 1024.0 << " seed_top_k=" << seed_top_k
                  << " seed_terms=" << seed_terms << " seed_per_term=" << seed_per_term << "\n";
    }
    index.setPatience(patience);
    index.setStopGap(stop_gap);
    index.setMergeKernel(kernel == "merge");
    std::cout << "PROF quantized=" << (index.quantized() ? 1 : 0) << " seeding=" << (index.seedingEnabled() ? 1 : 0)
              << " patience=" << index.patience() << " slot_size=" << (quantize ? slot_size : 0)
              << " inline_k=" << inline_k << " stop_gap=" << stop_gap << " kernel=" << kernel << "\n";
    std::cout.flush();

    // ---- Kernel steps (rungs): the modes once per step, same graph; b / g default to beta / stop_gap ----
    struct Rung {
        std::string name;
        int ef, beta;
        double gap;
    };
    std::vector<Rung> rungs; // "" = the single configuration above
    for (size_t pos = 0; pos < rungs_arg.size();) {
        size_t comma = rungs_arg.find(',', pos);
        if (comma == std::string::npos) comma = rungs_arg.size();
        std::string tok = rungs_arg.substr(pos, comma - pos);
        pos = comma + 1;
        if (tok.empty()) continue;
        Rung r{"", ef, beta, stop_gap};
        for (size_t sl; (sl = tok.rfind('/')) != std::string::npos; tok.resize(sl)) {
            const std::string opt = tok.substr(sl + 1);
            if (opt.size() > 1 && opt[0] == 'b')
                r.beta = std::stoi(opt.substr(1));
            else if (opt.size() > 1 && opt[0] == 'g')
                r.gap = std::stod(opt.substr(1));
            else {
                std::cerr << "bad rung option '" << opt << "' (want b<beta> or g<gap>)\n";
                return 1;
            }
        }
        const size_t at = tok.find('@');
        r.name = tok.substr(0, at);
        if (at != std::string::npos) r.ef = std::stoi(tok.substr(at + 1));
        rungs.push_back(r);
    }
    if (rungs.empty()) rungs.push_back({"", ef, beta, stop_gap});
    for (const auto& r : rungs) {
        if (r.name == "packed") { // packed u8 copy beside the slots
            index.buildPackedRows();
            break;
        }
    }

    for (const auto& [rung, rung_ef, beta, rung_gap] : rungs) {
        // The traversal finds k*beta candidates (refined to k); replay asks for the same.
        const uint32_t k_hat = (alpha < 1.0) ? k * static_cast<uint32_t>(beta) : k;
        index.setStopGap(rung_gap);
        index.setBeta(beta); // search-time only (the build does not read it)
        if (!rung.empty()) {
            const int rk = rung.rfind("inline", 0) == 0 ? std::stoi(rung.substr(6)) : 0;
            const bool merge = rung == "merge";
            const bool fp16 = merge || rung == "dense-fp16";
            const bool packed = rung == "packed";
            if (rk <= 0 && !fp16 && !packed && rung != "slots") {
                std::cerr << "unknown rung '" << rung << "' (want merge, dense-fp16, packed, slots or inline<K>)\n";
                return 1;
            }
            index.setMergeKernel(merge);
            index.setFp16Rows(fp16);
            index.setSlottedRows(!packed);
            if (!fp16 && !packed && static_cast<uint32_t>(rk) != index.slotsTopK()) {
                // top-K first, or back to dimension order
                index.buildRowSlots(index.slotSize(), static_cast<uint32_t>(rk));
            }
            index.setOverlapPruning(rk);
            std::cout << "\nPROF rung=" << rung << " ef=" << rung_ef << " beta=" << beta << " stop_gap=" << rung_gap
                      << " slotted=" << index.slottedRows() << " slots_top_k=" << index.slotsTopK() << "\n";
        }
        const int ef = rung_ef;

        // ---- Run each requested mode against this one index ----
        for (const ModeSpec& m : modes) {
            int nq = std::min(m.nq, all_queries);
            omp_set_num_threads(m.threads);
            std::cout << "\nPROF mode=" << m.name << " search_threads=" << m.threads << " nq=" << nq << " k=" << k
                      << " k_hat=" << k_hat << " ef=" << ef << " alpha=" << alpha << " beta=" << beta << "\n";

            if (m.name == "batch") {
                run_batch(index, querymatrix, nq, k, beta, ef, I, m.threads);
            } else if (m.name == "replay") {
                run_replay(index, querymatrix, nq, num_points, k_hat, ef, m.threads);
            } else {
                std::cerr << "unknown mode '" << m.name << "'\n";
                return 1;
            }
            std::cout.flush();
        }
    } // rungs

    return 0;
}
