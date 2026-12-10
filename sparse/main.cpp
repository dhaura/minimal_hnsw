// sparse_hnsw_demo: an end-to-end example of the index. It builds one index (with optional mass-ratio pruning,
// 8-bit rows and seeds), searches every query once with one ef and beta, prints recall and timing, and appends a row
// to the results CSV.

#include "sparse_hnsw.h"
#include "csr_matrix.h"
#include <unordered_set>
#include <algorithm>
#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <chrono>
#include <omp.h>

using namespace sparse_hnsw;

void appendResultsRow(const std::string &csv_path, double alpha, int beta, int64_t dataset_size, int threads,
                      double pruning_time_sec, double indexing_time_sec, double searching_time_sec, float recall) {
    bool write_header = true;
    {
        std::ifstream check(csv_path);
        write_header = !(check.good() && check.peek() != std::ifstream::traits_type::eof());
    }

    std::ofstream csv(csv_path, std::ios::app);
    if (!csv) {
        std::cerr << "Failed to open results CSV '" << csv_path << "' for writing.\n";
        return;
    }

    if (write_header) {
        csv << "alpha,beta,dataset_size,threads,pruning_time_sec,indexing_time_sec,searching_time_sec,recall\n";
    }
    csv << alpha << "," << beta << "," << dataset_size << "," << threads << "," << std::fixed << std::setprecision(6)
        << pruning_time_sec << "," << indexing_time_sec << "," << searching_time_sec << "," << std::setprecision(4)
        << recall << "\n";
}

void get_gt(const std::string gt_path, uint32_t *&I, uint32_t &n, uint32_t &d) {
    std::ifstream infile(gt_path, std::ios::binary);

    if (infile.fail()) {
        std::cerr << std::string("Failed to open file ") + gt_path;
        exit(1);
    }
    infile.read((char *)&n, sizeof(uint32_t));
    infile.read((char *)&d, sizeof(uint32_t));
    I = new uint32_t[n * d];
    infile.read((char *)I, n * d * sizeof(uint32_t));
    infile.close();
}

float calculate_recall(const std::vector<uint32_t> &predicted_labels, uint32_t *&I, uint32_t k, uint32_t num_queries) {

    int total_hits = 0;
    for (int i = 0; i < num_queries; ++i) {
        int query_label = i;
        std::vector<uint32_t> pred_ids =
            std::vector<uint32_t>(predicted_labels.begin() + i * k, predicted_labels.begin() + (i + 1) * k);
        std::unordered_set<uint32_t> gt_neighbors(I + query_label * k, I + (query_label + 1) * k);

        int hit_count = 0;
        for (int pid : pred_ids) {
            if (gt_neighbors.count(pid)) hit_count++;
        }

        total_hits += hit_count;
    }

    return static_cast<double>(total_hits) / (static_cast<double>(num_queries) * k);
}

int main(int argc, char *argv[]) {
    std::cout << "Minimal SPARSE_HNSW Demo\n";
    std::cout << "=================\n\n";

    if (argc < 10) {
        std::cerr << "Usage: " << argv[0]
                  << " <M> <ef_construction> <ef> <alpha> <beta> <input_filepath> <query_filepath> <gt_filepath>"
                     " <results_csv_path> [quantize=0] [seed_top_k=0] [seed_terms=0] [seed_per_term=1]"
                     " [slot_size=384] [layout_ab=0]"
                  << std::endl;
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
    std::string results_csv_path = argv[9];
    bool quantize = (argc > 10) && (std::stoi(argv[10]) != 0);
    int seed_top_k = (argc > 11) ? std::stoi(argv[11]) : 0;
    int seed_terms = (argc > 12) ? std::stoi(argv[12]) : 0;
    int seed_per_term = (argc > 13) ? std::stoi(argv[13]) : 1;
    const int slot_size = (argc > 14) ? std::stoi(argv[14]) : static_cast<int>(SPARSE_HNSW::kDefaultSlotSize);
    // layout_ab=1 also times packed rows against slots on the same graph and checks that both give the same results.
    const bool layout_ab = (argc > 15) && (std::stoi(argv[15]) != 0);
    if (slot_size < 0 || slot_size % 64 != 0 || (layout_ab && (!quantize || slot_size == 0))) {
        std::cerr << "slot_size must be 0 or a multiple of 64; layout_ab needs quantize=1 and slot_size>0\n";
        return 1;
    }

    int num_omp_threads = omp_get_max_threads();
    std::cout << "Number of OpenMP threads: " << num_omp_threads << "\n";

    CSRMatrix *datamatrix = new CSRMatrix(input_filepath, true);
    int dim = datamatrix->ncol;
    int num_points = datamatrix->nrow;

    auto start_index_time = std::chrono::steady_clock::now();

    SPARSE_HNSW index(dim, datamatrix, M, ef_construction, num_points, alpha, beta);

    CSRMatrix *pruned_datamatrix = nullptr;
    std::chrono::microseconds prune_time{0};
    if (alpha < 1.0) {
        std::cout << "Pruning dataset using mass ratio pruning with alpha = " << alpha << "...\n";

        auto start_prune_time = std::chrono::steady_clock::now();
        pruned_datamatrix = index.pruneMatrix(datamatrix);
        index.setPrunedDataMatrix(pruned_datamatrix);
        auto end_prune_time = std::chrono::steady_clock::now();
        prune_time = std::chrono::duration_cast<std::chrono::microseconds>(end_prune_time - start_prune_time);

        std::cout << "Pruning completed in " << prune_time.count() << " microseconds\n";
    } else if (alpha > 1.0) {
        std::cout << "Invalid alpha value: " << alpha << ". Alpha should be in the range (0, 1]. No pruning applied.\n";
        return 1;
    } else {
        std::cout << "No pruning applied (alpha = 1.0)\n";
    }

    std::cout << "Adding points to the index...\n";

    index.addPointsBatch(num_points);

    auto end_index_time = std::chrono::steady_clock::now();
    // Indexing time is all the work before the first query which includes pruning, building the graph, the 8-bit rows and the
    // seed table below. Loading the data is not included.
    auto index_time = std::chrono::duration_cast<std::chrono::microseconds>(end_index_time - start_index_time);

    std::cout << "Added " << num_points << " points to the index in " << index_time.count() << " microseconds.\n";
    std::cout << "Average insertion time: " << index_time.count() / num_points << " microseconds\n";

    if (quantize) {
        std::cout << "Building uint8-quantized traversal copy...\n";
        auto start_q = std::chrono::steady_clock::now();
        index.enableQuantizedTraversal(layout_ab ? 0 : static_cast<uint32_t>(slot_size));
        auto end_q = std::chrono::steady_clock::now();
        auto q_time = std::chrono::duration_cast<std::chrono::microseconds>(end_q - start_q);
        index_time += q_time; // the A/B comparison copy below is not part of the index
        if (layout_ab) {
            index.buildRowSlots(static_cast<uint32_t>(slot_size));
        }
        std::cout << "Quantization completed in " << q_time.count() << " microseconds ("
                  << index.quantizedBytes() / (1024.0 * 1024.0) << " MiB)\n";
        if (slot_size > 0) {
            std::cout << "Row slots: slot_size=" << slot_size << " B, overflow rows=" << index.slotOverflowRows()
                      << (layout_ab ? " (A/B with packed rows)" : "") << "\n";
        }
    }

    if (seed_top_k > 0 && seed_terms > 0) {
        std::cout << "Building inverted seed table (top-" << seed_top_k << " per column)...\n";
        auto start_seed = std::chrono::steady_clock::now();
        index.buildSeedTable(static_cast<uint32_t>(seed_top_k));
        index.setSeedParams(seed_terms, seed_per_term);
        auto end_seed = std::chrono::steady_clock::now();
        index_time += std::chrono::duration_cast<std::chrono::microseconds>(end_seed - start_seed);
        std::cout << "Seed table built in "
                  << std::chrono::duration_cast<std::chrono::microseconds>(end_seed - start_seed).count() << " us ("
                  << index.seedTableBytes() / 1024.0 << " KiB); seeding with " << seed_terms << " terms x "
                  << seed_per_term << " docs\n";
    }

    std::cout << "\nSearching for k-nearest neighbors...\n";

    CSRMatrix *querymatrix = new CSRMatrix(query_filepath, true);
    int dim_query = datamatrix->ncol;
    int query_count = querymatrix->nrow;

    uint32_t *I = nullptr;
    uint32_t n, k;
    get_gt(gt_filepath, I, n, k);

    auto start_query_time = std::chrono::steady_clock::now();

    std::vector<uint32_t> pred_lables;
    index.setSlottedRows(slot_size > 0); // the timed run below uses the default layout
    index.searchKNNBatch(querymatrix, query_count, k, ef, pred_lables);

    if (layout_ab) {
        // Alternate the two layouts so any drift affects both equally; the last run uses slots.
        std::vector<uint32_t> labels[2];
        std::vector<double> secs[2];
        for (int r = 0; r < 10; ++r) {
            const int slotted = (r + r / 2) % 2;
            index.setSlottedRows(slotted == 1);
            const auto t0 = std::chrono::steady_clock::now();
            index.searchKNNBatch(querymatrix, query_count, k, ef, labels[slotted]);
            secs[slotted].push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            if (labels[slotted] != pred_lables) {
                std::cerr << "Layout A/B: predictions differ between layouts\n";
                return 1;
            }
        }
        for (int l = 0; l < 2; ++l) {
            std::sort(secs[l].begin(), secs[l].end());
            std::cout << "Layout A/B " << (l ? "slotted" : "packed ") << ": median " << secs[l][2] << " s, "
                      << query_count / secs[l][2] << " QPS\n";
        }
        std::cout << "Layout A/B speedup (slotted / packed): " << secs[0][2] / secs[1][2] << "x\n";
        index.setSlottedRows(true);
    }

    auto end_query_time = std::chrono::steady_clock::now();
    auto query_time = std::chrono::duration_cast<std::chrono::microseconds>(end_query_time - start_query_time);

    float recall = calculate_recall(pred_lables, I, k, query_count) * 100.0f;
    std::cout << "Recall@k: " << std::fixed << std::setprecision(2) << recall << "%\n";
    std::cout << "Total Query time: " << query_time.count() << " microseconds\n";
    std::cout << "Average Query time: " << query_time.count() / query_count << " microseconds\n";

    index.printInfo();

    std::cout << "Indexing time (pruning + graph + quantized rows + seed table, loading excluded): "
              << index_time.count() << " microseconds\n";
    appendResultsRow(results_csv_path, alpha, beta, num_points, num_omp_threads, prune_time.count() / 1e6,
                     index_time.count() / 1e6, query_time.count() / 1e6, recall);
    std::cout << "Appended results row to " << results_csv_path << "\n";

    std::cout << "\nDemo completed successfully!\n";

    return 0;
}
