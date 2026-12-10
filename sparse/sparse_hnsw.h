// sparse_hnsw.h: SPARSE_HNSW, a parallel HNSW index for learned sparse vectors (SPLADE) that ranks by inner product.
//
// Two compile-time flags add measurements and cost nothing when off: SPARSE_HNSW_PROFILE (counters and
// distance record/replay) and SPARSE_HNSW_OUTCOME (what happens to every scored neighbor).

#ifndef SPARSE_HNSW_H
#define SPARSE_HNSW_H

#include "csr_matrix.h"
#include "prune.h"
#include "quant_csr.h"
#include "inverted_seed.h"
#include <vector>
#include <queue>
#include <random>
#include <cmath>
#include <algorithm>
#include <limits>
#include <cstdint>
#include <string>
#include <utility>
#include <memory>
#include <mutex>

#ifdef SPARSE_HNSW_PROFILE
#include <atomic>
#endif
#ifdef SPARSE_HNSW_OUTCOME
#include <array>
#include <unordered_map>
#endif

namespace sparse_hnsw {
    using MinPQ = std::priority_queue<std::pair<float, uint32_t>, std::vector<std::pair<float, uint32_t>>,
                                      std::greater<std::pair<float, uint32_t>>>;

    // Per-thread search state. It is reused across queries, so a search does not allocate memory.
    struct SearchScratch {
        // Visited bits, plus the list of visited IDs, so clear() only resets the bits that were set.
        std::vector<uint8_t> visited_bits;
        std::vector<uint32_t> visited_list;
        std::vector<uint32_t> filtered_neighbors;

        // The query as a dense array (scatterQuery), so a distance is a gather.
        std::vector<float> q_dense;
        bool dense_query = false;
        // A query search with the merge kernel: there is no dense query, but the stops still apply.
        bool merge_query = false;

        std::vector<std::pair<float, uint32_t>> seed_terms;
        std::vector<uint32_t> seed_ids;

        // The best patience_k layer-0 distances so far, as a max-heap (front = k-th best), for the early stops.
        std::vector<float> kbest;
        int patience_k = 0;

        void scatterQuery(int dim, const IndiceDataPair* q_indices, uint32_t q_num) {
            if (q_dense.size() < static_cast<size_t>(dim)) {
                q_dense.assign(static_cast<size_t>(dim), 0.0f);
            }
            for (uint32_t i = 0; i < q_num; ++i) {
                q_dense[q_indices[i].indice] = static_cast<float>(q_indices[i].data);
            }
            dense_query = true;
        }

        void unscatterQuery(const IndiceDataPair* q_indices, uint32_t q_num) {
            for (uint32_t i = 0; i < q_num; ++i) {
                q_dense[q_indices[i].indice] = 0.0f;
            }
            dense_query = false;
        }

#ifdef SPARSE_HNSW_PROFILE
        // Counters that add up over searches (prepare() does not reset them). prof_bytes counts the row bytes the
        // distances read (not the query); prof_graph_bytes counts the neighbor lists read.
        uint64_t prof_ndist = 0;
        uint64_t prof_bytes = 0;
        uint64_t prof_graph_bytes = 0;

        // The same for the beta re-scoring on the full rows (in searchKNNBatch), counted apart from the search.
        uint64_t prof_refine_ndist = 0;
        uint64_t prof_refine_bytes = 0;

        // Overlap pruning checks and rejections, and the 64 B row lines read: all lines of every scored row, plus the
        // lines the check read for each rejected neighbor.
        uint64_t prof_overlap_checks = 0;
        uint64_t prof_overlap_rejects = 0;
        uint64_t prof_lines = 0;

        // Record/replay, to measure how much of the search time goes to distances. Given the same distance values,
        // the search makes the same moves, so a replay repeats it exactly without reading any row. The time saved
        // is the cost of the distances.
        std::vector<float>* record = nullptr; // if set, every computed distance is appended here
        const float* replay = nullptr;        // if set, distances are read from here instead
        size_t replay_idx = 0;
        // The same for the overlap pruning decisions (1 = scored), so a replay can skip the slot reads too.
        std::vector<uint8_t>* overlap_record = nullptr;
        const uint8_t* overlap_replay = nullptr;
        size_t overlap_replay_idx = 0;
#endif

#ifdef SPARSE_HNSW_OUTCOME
        // For each neighbor scored on layer 0 once the result list is full: its overlap with the query, its flags
        // (1 added to the candidate list, 2 expanded, 4 returned), how many of its top 16 / 32 terms are query terms
        // and the rank of its first query term. oc_stats adds up over searches.
        std::vector<uint32_t> oc_id;
        std::vector<uint16_t> oc_ov;
        std::vector<uint8_t> oc_flag, oc_h16, oc_h32, oc_first;
        std::unordered_map<uint32_t, uint32_t> oc_at; // id -> index in the oc_ vectors
        std::vector<uint64_t> oc_stats;
        uint32_t oc_qnnz = 0;
#endif

        void prepare(int max_elements) {
            const size_t num_words = (static_cast<size_t>(max_elements) + 7) / 8;
            if (visited_bits.size() < num_words) {
                visited_bits.assign(num_words, 0);
            }
            visited_list.clear();
            filtered_neighbors.clear();
        }

        bool isVisited(uint32_t id) const {
            return (visited_bits[static_cast<size_t>(id) >> 3] & (1U << (id & 7U))) != 0;
        }

        void markVisited(uint32_t id) {
            const size_t word = static_cast<size_t>(id) >> 3;
            const uint8_t mask = 1U << (id & 7U);
            if ((visited_bits[word] & mask) == 0) {
                visited_bits[word] |= mask;
                visited_list.push_back(id);
            }
        }

        void clear() {
            for (uint32_t id : visited_list) {
                visited_bits[static_cast<size_t>(id) >> 3] &= ~(1U << (id & 7U));
            }
            visited_list.clear();
        }
    };

    class SPARSE_HNSW {
    public:
        SPARSE_HNSW(int dim, CSRMatrix* data_matrix, int M = 16, int ef_construction = 200, int max_elements = 1000,
                    float alpha = 1.0, int beta = 1);

        // A profile build keeps the distance functions out of line, so perf can report their time separately. The
        // block is left unformatted because clang-format would put each attribute and declaration on one line.
        // clang-format off
#ifdef SPARSE_HNSW_PROFILE
        __attribute__((noinline))
#endif
        float distance(const void* pVect1, const void* pVect2, const void* qty_ptr, const void* other_ptr) const;

#ifdef SPARSE_HNSW_PROFILE
        __attribute__((noinline))
#endif
        float distanceDense(const CSRMatrix* m, uint32_t p_idx, const std::vector<float>& q_dense) const;

#ifdef SPARSE_HNSW_PROFILE
        __attribute__((noinline))
        float distanceDenseRefine(const CSRMatrix* m, uint32_t p_idx, const std::vector<float>& q_dense) const;
#endif

#ifdef SPARSE_HNSW_PROFILE
        __attribute__((noinline))
#endif
        float distanceQuant(uint32_t p_idx, const std::vector<float>& q_dense) const;
        // clang-format on

        // 8-bit rows for the search: fixed-size slots by default, or packed rows with slot_size = 0.
        static constexpr uint32_t kDefaultSlotSize = 384;
        void enableQuantizedTraversal(uint32_t slot_size = kDefaultSlotSize);
        bool quantized() const { return quantized_; }
        size_t quantizedBytes() const { return quant_.bytes() + qslots_.bytes(); }
        // Bytes that a distance on 8-bit row id reads, in either layout.
        uint32_t quantRowBytes(uint32_t id) const {
            return slotted_ ? QuantSlots::rowBytes(qslots_.row(id)) : quant_.rowBytes(id);
        }

        void buildRowSlots(uint32_t slot_size, uint32_t top_k = 0) { qslots_.build(*data_matrix_, slot_size, top_k); }
        uint32_t slotSize() const { return qslots_.slot_size; }
        uint32_t slotsTopK() const { return qslots_.top_k; }

        // Dimension overlap pruning with the top k terms. It needs slots built with the same k, which puts each row's
        // k heaviest terms first (in the slot's first 64 B line for k <= 30). k = 0, or any other k, turns it off.
        void setOverlapPruning(int k) {
            inline_k_ = k > 0 && qslots_.top_k == static_cast<uint32_t>(k) ? qslots_.top_k : 0;
        }
        // Rebuilds the slots with each row's top k terms first and turns overlap pruning on (k = 0 turns it off).
        // It needs slots from enableQuantizedTraversal or enableSlottedTraversal.
        void enableOverlapPruning(uint32_t k) {
            buildRowSlots(qslots_.slot_size, k);
            setOverlapPruning(static_cast<int>(k));
        }

        // Picks slots or packed rows when both exist; a slots-only index always uses slots.
        void setSlottedRows(bool on) { slotted_ = slots_only_ || (on && quantized_ && !qslots_.empty()); }
        // Builds the 8-bit rows in slots only, with no packed copy.
        void enableSlottedTraversal(uint32_t slot_size) {
            buildRowSlots(slot_size);
            quantized_ = true;
            slots_only_ = true;
            slotted_ = true;
        }
        bool slottedRows() const { return slotted_; }
        // For comparison: adds a packed copy next to the slots; setSlottedRows(false) switches to it.
        void buildPackedRows() {
            quant_.build(*data_matrix_);
            slots_only_ = false;
        }
        // For comparison: searches the fp16 rows even when 8-bit rows exist, which also turns overlap pruning off.
        void setFp16Rows(bool on) { fp16_rows_ = on; }
        int64_t slotOverflowRows() const { return qslots_.overflow_rows; }
        size_t slotBytes() const { return qslots_.bytes(); }

        void buildSeedTable(uint32_t top_k);
        void setSeedParams(int terms, int per_term);

        // Patience stop: the layer-0 search stops after `patience` expansions in a row that improve none of the best
        // k results (0 turns it off).
        void setPatience(int patience) { patience_ = std::max(0, patience); }
        int patience() const { return patience_; }
        // Distance-gap stop: the layer-0 search stops before expanding a node that scores below (1 - gamma) times the
        // k-th best score so far (k * beta when results are re-scored). gamma < 0 turns it off.
        void setStopGap(double gamma) { stop_gap_ = gamma; }
        // For comparison: computes distances by merging the query's and the row's sorted term lists, as the graph
        // build does, instead of using the dense query. It reads the fp16 rows. Seeds and stops still apply, but
        // overlap pruning does not.
        void setMergeKernel(bool on) { merge_kernel_ = on; }
        bool mergeKernel() const { return merge_kernel_; }
        bool seedingEnabled() const { return seed_terms_ > 0 && !seed_table_.empty(); }
        size_t seedTableBytes() const { return seed_table_.bytes(); }
        uint32_t seedTableTopK() const { return seed_table_.top_k; }

        void addPoint(uint32_t node_id, uint32_t label);
        void addPointsBatch(int num_points);
        std::priority_queue<std::pair<float, uint32_t>> searchKNN(uint32_t query_id, CSRMatrix* query_matrix, int k,
                                                                  int ef = 50) const;
        void searchKNNBatch(CSRMatrix* query_matrix, int num_queries, int k, int ef,
                            std::vector<uint32_t>& out_labels) const;
        CSRMatrix* pruneMatrix(const CSRMatrix* m);
        void setPrunedDataMatrix(CSRMatrix* pruned_data_matrix);
        void setSearchMatrix(CSRMatrix* search_matrix);

        void setAlpha(float alpha) { alpha_ = alpha; }
        float getAlpha() const { return alpha_; }

        void setBeta(int beta) { beta_ = beta; }
        int getBeta() const { return beta_; }
        void printInfo() const;

#ifdef SPARSE_HNSW_PROFILE
        std::priority_queue<std::pair<float, uint32_t>> searchKNNProf(uint32_t query_id, CSRMatrix* query_matrix, int k,
                                                                      int ef, SearchScratch& scratch) const {
            return searchKNN(query_id, query_matrix, k, ef, scratch);
        }

        // Totals that searchKNNBatch adds up over all threads.
        uint64_t profNDist() const { return prof_ndist_.load(std::memory_order_relaxed); }
        uint64_t profBytes() const { return prof_bytes_.load(std::memory_order_relaxed); }
        uint64_t profGraphBytes() const { return prof_graph_bytes_.load(std::memory_order_relaxed); }
        uint64_t profRefineNDist() const { return prof_refine_ndist_.load(std::memory_order_relaxed); }
        uint64_t profRefineBytes() const { return prof_refine_bytes_.load(std::memory_order_relaxed); }
        uint64_t profOverlapChecks() const { return prof_overlap_checks_.load(std::memory_order_relaxed); }
        uint64_t profOverlapRejects() const { return prof_overlap_rejects_.load(std::memory_order_relaxed); }
        uint64_t profLines() const { return prof_lines_.load(std::memory_order_relaxed); }
        void profReset() const {
            prof_ndist_.store(0);
            prof_bytes_.store(0);
            prof_graph_bytes_.store(0);
            prof_refine_ndist_.store(0);
            prof_refine_bytes_.store(0);
            prof_overlap_checks_.store(0);
            prof_overlap_rejects_.store(0);
            prof_lines_.store(0);
        }
#endif

#ifdef SPARSE_HNSW_OUTCOME
        // Totals since the last call, which resets them. Checked neighbors fall into 4 classes: 0 not added,
        // 1 added but never expanded, 2 expanded, 3 returned. The layout:
        //   [0..3]    distance calls on 8-bit rows, the row lines they read, overlap checks and rejections
        //   [4..]     per class: its count, then its count with overlap <= T% of the query terms, for each kIdealT
        //   kOcTop    layer-0 expansions, then per class: counts by query terms among the top 16 (0..16) and the
        //             top 32 (0..32) terms
        //   kOcHist   layer-0 distance calls by terms shared with the query (0..kOcHistMax, the last bin includes
        //             more), first on the full rows, then on the rows the search reads
        //   kOcFirst  per class: counts by the rank (0..31) of the first query term among the top 32 terms
        //             (32 = none); overlap pruning with K keeps exactly the ranks below K
        static constexpr std::array<int, 8> kIdealT{0, 2, 5, 10, 15, 20, 25, 30};
        static constexpr size_t kOcTop = 4 + 4 * (1 + kIdealT.size());
        static constexpr size_t kOcHist = kOcTop + 1 + 4 * (17 + 33);
        static constexpr uint32_t kOcHistMax = 255;
        static constexpr size_t kOcFirst = kOcHist + 2 * (kOcHistMax + 1);
        static constexpr size_t kOcStats = kOcFirst + 4 * 33;
        std::vector<uint64_t> outcomeStats() const;
#endif

    private:
        CSRMatrix* data_matrix_;
        CSRMatrix* original_data_matrix_;
        int dim_;
        int M_; // maximum number of connections per layer
        int ef_construction_;
        int max_elements_;
        int max_level_;
        uint32_t entry_point_;

        uint32_t size_neighbor_list_level0_;
        uint32_t size_neighbor_list_per_element_;
        std::vector<uint32_t> level0_neighbor_lists_; // [count, n1, n2, ...] per node, fixed-size block
        std::vector<uint32_t> neighbor_lists_;        // upper layers only: one contiguous buffer
        std::vector<uint32_t> neighbor_list_offsets_; // per-node start offset into neighbor_lists_
        std::vector<int> element_levels_;

        // Scratch for inserts done one at a time (addPoint and the first node).
        SearchScratch insert_scratch_;

        // 8-bit copies of the rows for the search: packed (quant_) or in slots (qslots_, the default).
        QuantCSR quant_;
        bool quantized_ = false;

        QuantSlots qslots_;
        bool slotted_ = false;
        bool slots_only_ = false; // no packed copy exists

        // Seed and stop settings (setSeedParams, setPatience, setStopGap).
        InvertedSeedTable seed_table_;
        int seed_terms_ = 0;
        int seed_per_term_ = 1;
        int patience_ = 0;
        double stop_gap_ = -1.0;
        bool merge_kernel_ = false; // setMergeKernel
        bool fp16_rows_ = false;    // setFp16Rows
#ifdef SPARSE_HNSW_OUTCOME
        mutable std::mutex oc_mu_;
        mutable std::vector<uint64_t> oc_tot_ = std::vector<uint64_t>(kOcStats, 0);
        uint32_t overlapOf(uint32_t id, const SearchScratch& s, const CSRMatrix& m) const;
        uint32_t rowLines(uint32_t id) const;
        void topHits(uint32_t id, const SearchScratch& s, uint8_t& h16, uint8_t& h32, uint8_t& first) const;
        void outcomeClose(SearchScratch& s, std::priority_queue<std::pair<float, uint32_t>> top) const;
#endif

        // Parallel build: one lock per node for its neighbor lists, and one for entry_point_ and max_level_.
        mutable std::vector<std::mutex> link_locks_;
        std::mutex global_lock_;

        uint32_t inline_k_ = 0; // setOverlapPruning
        bool inlinePasses(uint32_t id, const float* q) const;

#ifdef SPARSE_HNSW_PROFILE
        mutable std::atomic<uint64_t> prof_ndist_{0};
        mutable std::atomic<uint64_t> prof_bytes_{0};
        mutable std::atomic<uint64_t> prof_graph_bytes_{0};
        mutable std::atomic<uint64_t> prof_refine_ndist_{0};
        mutable std::atomic<uint64_t> prof_refine_bytes_{0};
        mutable std::atomic<uint64_t> prof_overlap_checks_{0};
        mutable std::atomic<uint64_t> prof_overlap_rejects_{0};
        mutable std::atomic<uint64_t> prof_lines_{0};

        // Number of 64 B lines that n bytes at p span.
        static uint64_t profSpan(const void* p, uint64_t n) {
            const uintptr_t a = reinterpret_cast<uintptr_t>(p);
            return n ? ((a + n - 1) >> 6) - (a >> 6) + 1 : 1;
        }
        // Lines a distance on row id reads; an overflowed row also counts its slot's line.
        uint64_t profRowLines(uint32_t id, bool quant) const {
            if (!quant) {
                const int64_t s = data_matrix_->indptr[id];
                return profSpan(data_matrix_->indices_data + s,
                                (data_matrix_->indptr[id + 1] - s) * sizeof(IndiceDataPair));
            }
            if (!slotted_) return profSpan(quant_.blob.data() + quant_.row_off[id], quant_.rowBytes(id));
            const uint8_t* p = qslots_.row(id);
            return profSpan(p, QuantSlots::rowBytes(p)) + (p != qslots_.base + size_t(id) * qslots_.slot_size);
        }
        // Lines the overlap check reads: the header and the first inline_k_ IDs (plus the slot's line if overflowed).
        uint64_t profOverlapLines(uint32_t id) const {
            const uint8_t* p = qslots_.row(id);
            uint16_t n;
            std::memcpy(&n, p, sizeof(n));
            return profSpan(p, QuantCSR::kHeader + 2u * std::min<uint32_t>(n, inline_k_)) +
                   (p != qslots_.base + size_t(id) * qslots_.slot_size);
        }

        float profDistance(uint32_t q, uint32_t p, const void* qty, SearchScratch& s) const {
            if (s.replay) {
                return s.replay[s.replay_idx++];
            }
            float d = distance(&q, &p, data_matrix_, qty);
            if (s.record) {
                s.record->push_back(d);
            }
            return d;
        }

        float profDistanceDense(uint32_t p, SearchScratch& s) const {
            if (s.replay) {
                return s.replay[s.replay_idx++];
            }
            float d = distanceDense(data_matrix_, p, s.q_dense);
            if (s.record) {
                s.record->push_back(d);
            }
            return d;
        }

        float profDistanceQuant(uint32_t p, SearchScratch& s) const {
            if (s.replay) {
                return s.replay[s.replay_idx++];
            }
            float d = distanceQuant(p, s.q_dense);
            if (s.record) {
                s.record->push_back(d);
            }
            return d;
        }
#endif

        float alpha_;
        int beta_;

        std::mt19937 rng_;
        std::uniform_real_distribution<double> level_generator_;

        int getRandomLevel();
        uint32_t* get_neighbor_list0(uint32_t node_id);
        const uint32_t* get_neighbor_list0(uint32_t node_id) const;
        uint32_t* get_neighbor_list(uint32_t node_id, int level);
        const uint32_t* get_neighbor_list(uint32_t node_id, int level) const;
        uint32_t* get_neighbor_list_at_level(uint32_t node_id, int level);
        const uint32_t* get_neighbor_list_at_level(uint32_t node_id, int level) const;
        uint32_t getListCount(const uint32_t* ptr) const;
        void setListCount(uint32_t* ptr, uint32_t size);
        std::vector<uint32_t> getNeighborsAtLevel(uint32_t node_id, int level) const;
        void setNeighborsAtLevel(uint32_t node_id, int level, const std::vector<uint32_t>& neighbors, int max_degree);
        std::priority_queue<std::pair<float, uint32_t>> searchLayer(uint32_t query_id, const void* qty_ptr,
                                                                    std::vector<uint32_t> entry_points, int ef,
                                                                    int layer, SearchScratch& scratch,
                                                                    bool lock_links = false) const;
        std::priority_queue<std::pair<float, uint32_t>> searchKNN(uint32_t query_id, CSRMatrix* query_matrix, int k,
                                                                  int ef, SearchScratch& scratch) const;
        void collectSeeds(CSRMatrix* query_matrix, uint32_t query_id, SearchScratch& scratch) const;
        void addPointInternal(uint32_t node_id, uint32_t label, SearchScratch& scratch);
        void connectNeighbors(uint32_t node_id, std::priority_queue<std::pair<float, uint32_t>> candidates, int level,
                              int M);
        std::vector<uint32_t>
        selectNeighborsHeuristic(uint32_t node_id, std::priority_queue<std::pair<float, uint32_t>> candidates, int M);
    };
} // namespace sparse_hnsw

#endif // SPARSE_HNSW_H
