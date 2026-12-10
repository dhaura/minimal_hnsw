// sparse_hnsw_sweep: builds one index, then searches it with every combination of ef, beta, seed setting, stop rule
// and layout, and appends one CSV row per combination. Each point is timed `repeats` times after `warmup` untimed
// runs, and its QPS comes from the median time.
//
// The list arguments are comma separated:
//   seed_spec   <terms>:<per_term>, e.g. 8:4 (needs seed_top_k > 0)
//   stop_list   0 for no stop, P for a patience stop, gG for the distance-gap stop with gap G
//   slot_size   negative: slots only, |slot_size| bytes each; 0: packed rows only; positive: packed rows and slots
//               of that size, timed in alternating runs
//   layouts     off (no overlap pruning), inline<K> (dimension overlap pruning with the top K terms), or one of the
//               ablation's kernel steps: merge, dense-fp16, packed. off@<B> and inline<K>@<B> rebuild the slots at
//               B bytes on the same graph.
//
// Example with the paper's settings:
//   sparse_hnsw_sweep 32 200 <ef_list> 0.85 2,3,4,8 base queries gt out.csv SparseHNSW 5 1 1 8 8:4 \
//                     0,g0.1 -384 off,inline16

#include "sparse_hnsw.h"
#include "csr_matrix.h"
#include "bench_common.h"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <omp.h>
#ifdef SPARSE_HNSW_OUTCOME
#include <cstdlib>
#include <fstream>
#endif

using namespace sparse_hnsw;

int main(int argc, char* argv[]) {
    if (argc < 10) {
        std::cerr << "Usage: " << argv[0]
                  << " <M> <ef_construction> <ef_list> <alpha> <beta_list>"
                     " <input_filepath> <query_filepath> <gt_filepath>"
                     " <results_csv_path> [model_name=SparseHNSW]"
                     " [repeats=5] [warmup=1] [quantize=0]"
                     " [seed_top_k=0] [seed_spec=off] [stop_list=0]"
                     " [slot_size=-384] [layouts=off]"
                  << std::endl;
        return 1;
    }

    int M = std::stoi(argv[1]);
    int ef_construction = std::stoi(argv[2]);
    std::vector<int> ef_list = bench::parseList<int>(argv[3], bench::toInt);
    double alpha = std::stod(argv[4]);
    std::vector<int> beta_list = bench::parseList<int>(argv[5], bench::toInt);
    std::string input_filepath = argv[6];
    std::string query_filepath = argv[7];
    std::string gt_filepath = argv[8];
    std::string results_csv_path = argv[9];
    std::string model_name = (argc > 10) ? argv[10] : "SparseHNSW";
    int repeats = (argc > 11) ? std::stoi(argv[11]) : 5;
    int warmup = (argc > 12) ? std::stoi(argv[12]) : 1;
    bool quantize = (argc > 13) && (std::stoi(argv[13]) != 0);
    const int seed_top_k = (argc > 14) ? std::stoi(argv[14]) : 0;
    const std::string seed_spec = (argc > 15) ? argv[15] : "off";
    struct StopCfg {
        std::string spec;
        int P = 0;
        double gamma = -1.0;
    };
    std::vector<StopCfg> stop_list;
    for (const std::string& spec :
         bench::parseList<std::string>((argc > 16) ? argv[16] : "0", [](const std::string& v) { return v; })) {
        StopCfg c;
        c.spec = spec;
        if (spec[0] == 'g') {
            c.gamma = std::stod(spec.substr(1));
        } else {
            c.P = std::stoi(spec);
        }
        stop_list.push_back(c);
    }
    const int slot_arg = (argc > 17) ? std::stoi(argv[17]) : -static_cast<int>(SPARSE_HNSW::kDefaultSlotSize);
    const bool slots_only = slot_arg < 0;
    const int slot_size = slots_only ? 0 : slot_arg;
    // Every layout runs over the whole grid (see the top of the file). inline<K> rebuilds the slots with each row's
    // K heaviest terms first; merge, dense-fp16 and packed run without overlap pruning.
    const std::vector<std::string> layout_list =
        bench::parseList<std::string>((argc > 18) ? argv[18] : "off", [](const std::string& v) { return v; });
    const auto base_of = [](const std::string& l) { return l.substr(0, l.find('@')); };
    const auto slot_of = [&](const std::string& l) {
        return l.find('@') == std::string::npos ? -slot_arg : std::stoi(l.substr(l.find('@') + 1));
    };
    for (const std::string& full : layout_list) {
        const std::string layout = base_of(full);
        if (full != layout && !(quantize && slots_only && (layout == "off" || layout.rfind("inline", 0) == 0) &&
                                slot_of(full) >= 64 && slot_of(full) % 64 == 0)) {
            std::cerr << "layout '" << full << "': @<bytes> needs off or inline<K>, quantize=1, slots only and a "
                      << "multiple of 64\n";
            return 1;
        }
        if (layout.rfind("inline", 0) == 0) {
            if (!(quantize && slots_only) || layout.size() == 6 || std::stoi(layout.substr(6)) <= 0) {
                std::cerr << "dimension overlap pruning layout '" << layout
                          << "' needs K >= 1, quantize=1 and slots only (slot_size < 0)\n";
                return 1;
            }
            continue;
        }
        if (layout == "packed" && !(quantize && slots_only)) {
            std::cerr << "layout 'packed' needs quantize=1 and slots only (slot_size < 0)\n";
            return 1;
        }
        if (layout != "off" && layout != "merge" && layout != "dense-fp16" && layout != "packed") {
            std::cerr << "unknown layout '" << layout << "' (want off, inline<K>, merge, dense-fp16 or packed)\n";
            return 1;
        }
    }

    std::vector<std::pair<int, int>> seed_cfgs;
    if (seed_spec == "off" || seed_top_k <= 0) {
        seed_cfgs.push_back({0, 0});
    } else {
        std::stringstream ss(seed_spec);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (tok.empty()) continue;
            const size_t colon = tok.find(':');
            if (colon == std::string::npos) {
                std::cerr << "seed_spec entry '" << tok << "' must be <terms>:<per_term>\n";
                return 1;
            }
            seed_cfgs.push_back({std::stoi(tok.substr(0, colon)), std::stoi(tok.substr(colon + 1))});
        }
    }

    if (ef_list.empty()) {
        std::cerr << "ef_list is empty." << std::endl;
        return 1;
    }
    if (beta_list.empty()) {
        std::cerr << "beta_list is empty." << std::endl;
        return 1;
    }

    std::ostringstream beta_str;
    for (size_t i = 0; i < beta_list.size(); ++i) {
        beta_str << (i ? "," : "") << beta_list[i];
    }

    int num_omp_threads = omp_get_max_threads();
    std::cout << "SPARSE_HNSW ef sweep\n====================\n"
              << "M=" << M << " ef_construction=" << ef_construction << " alpha=" << alpha << " beta=" << beta_str.str()
              << " threads=" << num_omp_threads << "\n";

    auto start_load_time = std::chrono::steady_clock::now();
    CSRMatrix* datamatrix = new CSRMatrix(input_filepath, true);
    auto end_load_time = std::chrono::steady_clock::now();
    double load_time_sec =
        std::chrono::duration_cast<std::chrono::microseconds>(end_load_time - start_load_time).count() / 1e6;
    std::cout << "Loaded base vectors in " << load_time_sec << " seconds.\n";

    int dim = datamatrix->ncol;
    int num_points = datamatrix->nrow;

    auto start_index_time = std::chrono::steady_clock::now();

    SPARSE_HNSW index(dim, datamatrix, M, ef_construction, num_points, alpha, beta_list.front());

    CSRMatrix* pruned_datamatrix = nullptr;
    if (alpha < 1.0) {
        std::cout << "Pruning dataset with alpha = " << alpha << "...\n";
        auto start_prune = std::chrono::steady_clock::now();
        pruned_datamatrix = index.pruneMatrix(datamatrix);
        index.setPrunedDataMatrix(pruned_datamatrix);
        auto end_prune = std::chrono::steady_clock::now();
        std::cout << "Pruning completed in "
                  << std::chrono::duration_cast<std::chrono::microseconds>(end_prune - start_prune).count() / 1e6
                  << " seconds\n";
    } else if (alpha > 1.0) {
        std::cerr << "Invalid alpha " << alpha << "; expected (0, 1].\n";
        return 1;
    }

    std::cout << "Adding points to the index...\n";
    index.addPointsBatch(num_points);

    auto end_index_time = std::chrono::steady_clock::now();
    // IndexSec is all the work before the first query, counted as for the baselines: pruning, the graph and, added
    // below, the quantized rows and the seed table. Loading the base matrix is not included (that is LoadSec).
    double indexing_time_sec =
        std::chrono::duration_cast<std::chrono::microseconds>(end_index_time - start_index_time).count() / 1e6;
    std::cout << "Built a searchable index over " << num_points << " points in " << indexing_time_sec
              << " seconds (pruning + graph build).\n";

    index.printInfo();

    double slot_sec = 0.0; // inline<K> rows count their own slot rebuild instead
    if (quantize && slots_only) {
        auto start_q = std::chrono::steady_clock::now();
        index.enableSlottedTraversal(static_cast<uint32_t>(-slot_arg));
        std::cout << "Slots-only quantized traversal: slot_size=" << -slot_arg
                  << " B, overflow rows=" << index.slotOverflowRows() << ", " << index.slotBytes() / (1024.0 * 1024.0)
                  << " MiB in " << std::chrono::duration<double>(std::chrono::steady_clock::now() - start_q).count()
                  << " s\n";
        slot_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_q).count();
        indexing_time_sec += slot_sec;
    } else if (quantize) {
        std::cout << "Building uint8-quantized traversal copy...\n";
        auto start_q = std::chrono::steady_clock::now();
        index.enableQuantizedTraversal(0); // 0 = packed rows, no slots
        auto end_q = std::chrono::steady_clock::now();
        indexing_time_sec += std::chrono::duration<double>(end_q - start_q).count();
        std::cout << "Quantization completed in "
                  << std::chrono::duration_cast<std::chrono::microseconds>(end_q - start_q).count() / 1e6
                  << " seconds (" << index.quantizedBytes() / (1024.0 * 1024.0) << " MiB)\n";
    }

    if (seed_top_k > 0) {
        std::cout << "Building inverted seed table (top-" << seed_top_k << " per column)...\n";
        auto start_seed = std::chrono::steady_clock::now();
        index.buildSeedTable(static_cast<uint32_t>(seed_top_k));
        auto end_seed = std::chrono::steady_clock::now();
        indexing_time_sec += std::chrono::duration<double>(end_seed - start_seed).count();
        std::cout << "Seed table built in "
                  << std::chrono::duration_cast<std::chrono::microseconds>(end_seed - start_seed).count() / 1e6
                  << " s (" << index.seedTableBytes() / 1024.0 << " KiB)\n";
    }

    std::cout << "IndexSec (pruning + graph + quantized rows + seed table, loading excluded): " << indexing_time_sec
              << " s\n";

    if (slot_size > 0) {
        if (!quantize) {
            std::cerr << "slot_size needs quantize=1.\n";
            return 1;
        }
        index.buildRowSlots(static_cast<uint32_t>(slot_size));
        std::cout << "Row slots: slot_size=" << slot_size << " B, overflow rows=" << index.slotOverflowRows() << ", "
                  << index.slotBytes() / (1024.0 * 1024.0) << " MiB\n";
    }

    // packed needs its own copy of the 8-bit rows, and its CSV rows count that build time instead of the slots'.
    const bool want_packed = std::find(layout_list.begin(), layout_list.end(), "packed") != layout_list.end();
    double packed_sec = 0.0;
    if (want_packed) {
        const auto t0 = std::chrono::steady_clock::now();
        index.buildPackedRows();
        packed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "Packed u8 rows built in " << packed_sec << " s\n";
    }

    CSRMatrix* querymatrix = new CSRMatrix(query_filepath, true);
    int query_count = querymatrix->nrow;

    std::vector<uint32_t> I;
    uint32_t n_gt, k;
    bench::get_gt(gt_filepath, I, n_gt, k);
    if (static_cast<int>(n_gt) != query_count) {
        std::cerr << "Ground truth has " << n_gt << " rows but query file has " << query_count << ".\n";
        return 1;
    }

    std::cout << "\nSweeping ef over " << ef_list.size() << " values x beta over " << beta_list.size() << " values ("
              << query_count << " queries, k=" << k << ")\n";

    std::cout << "  " << repeats << " timed passes per point after " << warmup
              << " warm-up pass(es); the median is reported.\n";

    const bool multi_beta = beta_list.size() > 1;

    const bool multi_seed = seed_cfgs.size() > 1;

    const bool multi_pat = stop_list.size() > 1;

    double inline_sec = 0.0;
    for (const std::string& layout : layout_list) {
        const std::string base = base_of(layout);
        const int slot_bytes = slot_of(layout);
        const bool resized = base != layout;
        const int inline_k = base.rfind("inline", 0) == 0 ? std::stoi(base.substr(6)) : 0;
        const bool inline_on = inline_k > 0;
        const bool merge = base == "merge";
        const bool fp16 = merge || base == "dense-fp16";
        const bool packed = base == "packed";
        index.setMergeKernel(merge);
        index.setFp16Rows(fp16);
        if (want_packed) {
            index.setSlottedRows(!packed);
        }
        // merge, dense-fp16 and packed do not read the slots.
        const bool rung = fp16 || packed;
        if (slots_only && !rung &&
            (static_cast<uint32_t>(inline_k) != index.slotsTopK() ||
             static_cast<uint32_t>(slot_bytes) != index.slotSize())) {
            const auto t0 = std::chrono::steady_clock::now(); // rebuild the slots for this layout
            index.buildRowSlots(static_cast<uint32_t>(slot_bytes), static_cast<uint32_t>(inline_k));
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (inline_on || resized) {
                inline_sec = sec;
            }
            if (resized) {
                std::cout << "Slot layout " << layout << ": slot_size=" << slot_bytes
                          << " B, overflow rows=" << index.slotOverflowRows() << ", "
                          << index.slotBytes() / (1024.0 * 1024.0) << " MiB\n";
            }
            std::cout << "Row slots rebuilt "
                      << (inline_on ? "top-" + std::to_string(inline_k) + " first" : std::string("in dimension order"))
                      << " in " << sec << " s\n";
        }
        index.setOverlapPruning(inline_k);
        const double row_index_sec = indexing_time_sec + (inline_on || resized ? inline_sec - slot_sec : 0.0) +
                                     (rung ? (packed ? packed_sec : 0.0) - slot_sec : 0.0);
        for (const StopCfg& stop : stop_list) {
            const int patience = stop.P;
            index.setPatience(patience);
            index.setStopGap(stop.gamma);
            for (const auto& sc : seed_cfgs) {
                index.setSeedParams(sc.first, sc.second);
                for (int beta : beta_list) {
                    index.setBeta(beta);
                    // beta only affects the search, so nothing is rebuilt.
                    std::string row_model = multi_beta ? model_name + "_b" + std::to_string(beta) : model_name;
                    if (multi_seed) {
                        row_model += "_s" + std::to_string(sc.first) + "x" + std::to_string(sc.second);
                    }
                    if (multi_pat) {
                        row_model += "_p" + stop.spec;
                    }
                    if (inline_on || rung || resized) {
                        row_model += "_" + layout;
                    }

                    for (int ef : ef_list) {
                        if (ef < static_cast<int>(k)) {
                            std::cerr << "  skipping ef=" << ef << " (< k=" << k << ")\n";
                            continue;
                        }

                        std::vector<uint32_t> pred_labels;
                        std::vector<double> times, slot_times;
                        if (slot_size > 0) {
                            // Alternate packed and slotted runs, so any drift affects both equally.
                            std::vector<uint32_t> slot_labels;
                            for (int w = 0; w < warmup; ++w) {
                                index.setSlottedRows(false);
                                index.searchKNNBatch(querymatrix, query_count, k, ef, pred_labels);
                                index.setSlottedRows(true);
                                index.searchKNNBatch(querymatrix, query_count, k, ef, slot_labels);
                            }
                            for (int r = 0; r < 2 * std::max(1, repeats); ++r) {
                                const bool slotted = (r + r / 2) % 2 == 1;
                                index.setSlottedRows(slotted);
                                auto t0 = std::chrono::steady_clock::now();
                                index.searchKNNBatch(querymatrix, query_count, k, ef,
                                                     slotted ? slot_labels : pred_labels);
                                (slotted ? slot_times : times)
                                    .push_back(
                                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                            }
                            index.setSlottedRows(false);
                            if (slot_labels != pred_labels) {
                                std::cerr << "Slotted predictions differ from the original layout.\n";
                                return 1;
                            }
                        } else {
                            times = bench::timedRuns(
                                [&] { index.searchKNNBatch(querymatrix, query_count, k, ef, pred_labels); }, repeats,
                                warmup);
                        }

                        double recall = bench::calculate_recall(pred_labels, I, k, query_count);
                        double rr = bench::calculate_rr(pred_labels, I, k, query_count);

                        std::ostringstream params;
                        params << "M=" << M << " efC=" << ef_construction << " ef=" << ef << " alpha=" << alpha
                               << " beta=" << beta;
                        if (quantize && !fp16) {
                            params << " q=u8";
                        }
                        if (index.seedingEnabled()) {
                            params << " seedT=" << seed_top_k << " seedH=" << sc.first << " seedS=" << sc.second;
                        }
                        if (patience > 0) {
                            params << " pat=" << patience;
                        }
                        if (stop.gamma >= 0.0) {
                            params << " gap=" << stop.gamma;
                        }
                        if (slots_only && !rung) {
                            params << " slots=" << slot_bytes;
                        }
                        if (inline_on || rung || resized) {
                            params << " layout=" << layout;
                        }

                        bench::printPoint(params.str(), recall, bench::median(times), query_count, rr);
                        bench::appendRow(results_csv_path, row_model, params.str(), num_omp_threads, recall, rr,
                                         row_index_sec, load_time_sec, 0.0, times, query_count, k);
                        if (slot_size > 0) {
                            const std::string slot_params = params.str() + " slots=" + std::to_string(slot_size);
                            bench::printPoint(slot_params, recall, bench::median(slot_times), query_count, rr);
                            bench::appendRow(results_csv_path, row_model + "_slots", slot_params, num_omp_threads,
                                             recall, rr, row_index_sec, load_time_sec, 0.0, slot_times, query_count, k);
                        }
#ifdef SPARSE_HNSW_OUTCOME
                        { // One extra untimed pass fills the outcome counters, written to <csv>.outcome.csv.
                            index.outcomeStats();
                            index.searchKNNBatch(querymatrix, query_count, k, ef, pred_labels);
                            const std::vector<uint64_t> oc = index.outcomeStats();
                            const std::string path = results_csv_path + ".outcome.csv";
                            const bool fresh = !std::ifstream(path).good();
                            std::ofstream f(path, std::ios::app);
                            const char* classes[] = {"notadded", "unexpanded", "expanded", "returned"};
                            if (fresh) {
                                f << "Model,Params,JobID,queries,recall,calls,lines,checks,skips";
                                for (const char* c : classes) {
                                    f << ',' << c;
                                    for (const int t : SPARSE_HNSW::kIdealT) f << ',' << c << "_T" << t;
                                }
                                f << ",expansions";
                                // Checked neighbors by the number of query terms among their top 16 / top 32 terms.
                                for (const char* c : classes) {
                                    for (int h = 0; h <= 16; ++h) f << ',' << c << "_h16_" << h;
                                    for (int h = 0; h <= 32; ++h) f << ',' << c << "_h32_" << h;
                                }
                                // Layer-0 distance calls by the number of terms shared with the query:
                                // ov_ on the full rows, ovt_ on the pruned rows.
                                for (const char* m : {"ov", "ovt"})
                                    for (uint32_t o = 0; o <= SPARSE_HNSW::kOcHistMax; ++o) f << ',' << m << '_' << o;
                                // Checked neighbors by the rank of their first query term (32 = none in the top 32).
                                for (const char* c : classes)
                                    for (int r = 0; r <= 32; ++r) f << ',' << c << "_first_" << r;
                                f << '\n';
                            }
                            const char* job = std::getenv("SLURM_JOB_ID");
                            f << row_model << ",\"" << params.str() << "\"," << (job ? job : "") << ',' << query_count
                              << ',' << recall;
                            for (const uint64_t v : oc) f << ',' << v;
                            f << '\n';
                        }
#endif
                    }
                }
            }
        }
    }

    std::cout << "\nResults appended to " << results_csv_path << "\n";
    return 0;
}
