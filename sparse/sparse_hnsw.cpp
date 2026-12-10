#include "sparse_hnsw.h"
#include <iostream>
#include <cstring>

using namespace sparse_hnsw;

// Distance calls. A profile build goes through the record/replay wrappers and a normal build calls the kernels.
#ifdef SPARSE_HNSW_PROFILE
#define SPARSE_HNSW_DISTANCE(q, p) profDistance((q), (p), qty_ptr, scratch)
#define SPARSE_HNSW_DISTANCE_DENSE(p) profDistanceDense((p), scratch)
#define SPARSE_HNSW_DISTANCE_QUANT(p) profDistanceQuant((p), scratch)
#define SPARSE_HNSW_DISTANCE_DENSE_REFINE(m, p) distanceDenseRefine((m), (p), scratch.q_dense)
#define SPARSE_HNSW_REPLAYING (scratch.replay != nullptr)
#define SPARSE_HNSW_OVERLAP_REPLAYING (scratch.overlap_replay != nullptr)
#else
#define SPARSE_HNSW_DISTANCE(q, p) distance(&(q), &(p), data_matrix_, qty_ptr)
#define SPARSE_HNSW_DISTANCE_DENSE(p) distanceDense(data_matrix_, (p), scratch.q_dense)
#define SPARSE_HNSW_DISTANCE_QUANT(p) distanceQuant((p), scratch.q_dense)
#define SPARSE_HNSW_DISTANCE_DENSE_REFINE(m, p) distanceDense((m), (p), scratch.q_dense)
#define SPARSE_HNSW_REPLAYING false
#define SPARSE_HNSW_OVERLAP_REPLAYING false
#endif

// The search's distance: on the 8-bit row if there is one, else on the fp16 row with the dense query, else (merge
// kernel) by merging the fp16 row with the query.
#define SPARSE_HNSW_TRAVERSAL_DISTANCE(p)                                                                              \
    (use_quant ? SPARSE_HNSW_DISTANCE_QUANT(p)                                                                         \
               : (scratch.dense_query ? SPARSE_HNSW_DISTANCE_DENSE(p) : SPARSE_HNSW_DISTANCE(query_id, p)))

SPARSE_HNSW::SPARSE_HNSW(int dim, CSRMatrix* data_matrix, int M, int ef_construction, int max_elements, float alpha,
                         int beta)
    : data_matrix_(data_matrix), original_data_matrix_(nullptr), dim_(dim), M_(M), ef_construction_(ef_construction),
      max_elements_(max_elements), alpha_(alpha), beta_(beta), max_level_(0), entry_point_(-1), rng_(42),
      level_generator_(0.0, 1.0), link_locks_(max_elements) {
    size_neighbor_list_level0_ = static_cast<uint32_t>(2 * M_ + 1);  // count + 2M neighbors
    size_neighbor_list_per_element_ = static_cast<uint32_t>(M_ + 1); // count + M neighbors
    level0_neighbor_lists_.assign(static_cast<size_t>(max_elements_) * size_neighbor_list_level0_, 0);
    neighbor_list_offsets_.assign(max_elements_, std::numeric_limits<uint32_t>::max());
    element_levels_.assign(max_elements_, 0);

    // Draw every node's level up front, so all upper-layer lists fit in one preallocated buffer. The seed is fixed,
    // so a single-threaded build is deterministic.
    size_t upper_words = 0;
    for (int i = 0; i < max_elements_; ++i) {
        int level = getRandomLevel();
        element_levels_[i] = level;
        if (level > 0) {
            neighbor_list_offsets_[i] = static_cast<uint32_t>(upper_words);
            upper_words += static_cast<size_t>(level) * size_neighbor_list_per_element_;
        }
    }
    neighbor_lists_.assign(upper_words, 0);

    insert_scratch_.prepare(max_elements_);
    insert_scratch_.visited_list.reserve(static_cast<size_t>(max_elements_));
}

uint32_t* SPARSE_HNSW::get_neighbor_list0(uint32_t node_id) {
    return level0_neighbor_lists_.data() + static_cast<size_t>(node_id) * size_neighbor_list_level0_;
}

const uint32_t* SPARSE_HNSW::get_neighbor_list0(uint32_t node_id) const {
    return level0_neighbor_lists_.data() + static_cast<size_t>(node_id) * size_neighbor_list_level0_;
}

uint32_t* SPARSE_HNSW::get_neighbor_list(uint32_t node_id, int level) {
    if (level <= 0 || level > element_levels_[node_id]) {
        return nullptr;
    }
    uint32_t base = neighbor_list_offsets_[node_id];
    if (base == std::numeric_limits<uint32_t>::max()) {
        return nullptr;
    }
    return neighbor_lists_.data() + static_cast<size_t>(base) +
           static_cast<size_t>(level - 1) * size_neighbor_list_per_element_;
}

const uint32_t* SPARSE_HNSW::get_neighbor_list(uint32_t node_id, int level) const {
    if (level <= 0 || level > element_levels_[node_id]) {
        return nullptr;
    }
    uint32_t base = neighbor_list_offsets_[node_id];
    if (base == std::numeric_limits<uint32_t>::max()) {
        return nullptr;
    }
    return neighbor_lists_.data() + static_cast<size_t>(base) +
           static_cast<size_t>(level - 1) * size_neighbor_list_per_element_;
}

uint32_t* SPARSE_HNSW::get_neighbor_list_at_level(uint32_t node_id, int level) {
    return level == 0 ? get_neighbor_list0(node_id) : get_neighbor_list(node_id, level);
}

const uint32_t* SPARSE_HNSW::get_neighbor_list_at_level(uint32_t node_id, int level) const {
    return level == 0 ? get_neighbor_list0(node_id) : get_neighbor_list(node_id, level);
}

uint32_t SPARSE_HNSW::getListCount(const uint32_t* ptr) const {
    return ptr ? ptr[0] : 0;
}

void SPARSE_HNSW::setListCount(uint32_t* ptr, uint32_t size) {
    if (ptr) {
        ptr[0] = size;
    }
}

std::vector<uint32_t> SPARSE_HNSW::getNeighborsAtLevel(uint32_t node_id, int level) const {
    const uint32_t* ll = get_neighbor_list_at_level(node_id, level);
    if (!ll) {
        return {};
    }
    uint32_t count = getListCount(ll);
    std::vector<uint32_t> neighbors;
    neighbors.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        neighbors.push_back(ll[1 + i]);
    }
    return neighbors;
}

void SPARSE_HNSW::setNeighborsAtLevel(uint32_t node_id, int level, const std::vector<uint32_t>& neighbors,
                                      int max_degree) {
    uint32_t* ll = get_neighbor_list_at_level(node_id, level);
    if (!ll) {
        return;
    }
    uint32_t block_size = (level == 0) ? size_neighbor_list_level0_ : size_neighbor_list_per_element_;
    uint32_t capped = std::min<uint32_t>(static_cast<uint32_t>(neighbors.size()), static_cast<uint32_t>(max_degree));
    setListCount(ll, capped);
    for (uint32_t i = 0; i < capped; ++i) {
        ll[1 + i] = neighbors[i];
    }
    for (uint32_t i = capped + 1; i < block_size; ++i) {
        ll[i] = 0;
    }
}

// Sum of q * p over the term IDs that two sorted fp16 rows share.
static inline float mergeRunFp16(const IndiceDataPair* q, const IndiceDataPair* q_end, const IndiceDataPair* p,
                                 const IndiceDataPair* p_end) {
    float res = 0;
    while (q < q_end && p < p_end) {
        const int32_t q_col = q->indice;
        const int32_t p_col = p->indice;
        // Convert to fp32 first, so the product and the sum are not rounded to fp16.
        res += (q_col == p_col) ? static_cast<float>(q->data) * static_cast<float>(p->data) : 0.0f;
        q += (q_col <= p_col);
        p += (p_col <= q_col);
    }
    return res;
}

// 1 - <q, p> by merging two sorted rows. qty_ptr is p's matrix, other_ptr is q's (nullptr: the same matrix).
float SPARSE_HNSW::distance(const void* pVect1, const void* pVect2, const void* qty_ptr, const void* other_ptr) const {
    CSRMatrix* csr_matrix = reinterpret_cast<CSRMatrix*>(const_cast<void*>(qty_ptr));

    const uint32_t q_idx = *((uint32_t*)pVect1);
    const uint32_t p_idx = *((uint32_t*)pVect2);

    const int64_t p_start = csr_matrix->indptr[p_idx];
    const int64_t p_end = csr_matrix->indptr[p_idx + 1];
    IndiceDataPair* p_indices = csr_matrix->indices_data + p_start;

    int64_t q_end, q_start = 0;
    IndiceDataPair* q_indices;
    if (other_ptr == nullptr) {
        q_start = csr_matrix->indptr[q_idx];
        q_end = csr_matrix->indptr[q_idx + 1];
        q_indices = csr_matrix->indices_data + q_start;
    } else {
        CSRMatrix* csr_matrix_query = reinterpret_cast<CSRMatrix*>(const_cast<void*>(other_ptr));
        q_start = csr_matrix_query->indptr[q_idx];
        q_end = csr_matrix_query->indptr[q_idx + 1];
        q_indices = csr_matrix_query->indices_data + q_start;
    }

    uint32_t p_num = static_cast<uint32_t>(p_end - p_start);
    uint32_t q_num = static_cast<uint32_t>(q_end - q_start);

    IndiceDataPair* q_indices_end = q_indices + q_num;
    IndiceDataPair* p_indices_end = p_indices + p_num;
    return 1.0f - mergeRunFp16(q_indices, q_indices_end, p_indices, p_indices_end);
}

// 1 - <q, p> by gathering the dense query at the row's term IDs (fp16 row).
__attribute__((always_inline)) static inline float denseDotRow(const CSRMatrix* m, uint32_t p_idx,
                                                               const std::vector<float>& q_dense) {
    const int64_t p_start = m->indptr[p_idx];
    const int64_t p_end = m->indptr[p_idx + 1];
    const IndiceDataPair* p = m->indices_data + p_start;
    const uint32_t p_num = static_cast<uint32_t>(p_end - p_start);

    float res = 0.0f;
#pragma omp simd reduction(+ : res)
    for (uint32_t i = 0; i < p_num; ++i) {
        res += static_cast<float>(p[i].data) * q_dense[p[i].indice];
    }
    return 1.0f - res;
}

float SPARSE_HNSW::distanceDense(const CSRMatrix* m, uint32_t p_idx, const std::vector<float>& q_dense) const {
    return denseDotRow(m, p_idx, q_dense);
}

#ifdef SPARSE_HNSW_PROFILE
float SPARSE_HNSW::distanceDenseRefine(const CSRMatrix* m, uint32_t p_idx, const std::vector<float>& q_dense) const {
    return denseDotRow(m, p_idx, q_dense);
}
#endif

// 1 - <q, p> on an 8-bit row, where <q, p> = scale * sum(code * q[id]) (row layout in quant_csr.h).
float SPARSE_HNSW::distanceQuant(uint32_t p_idx, const std::vector<float>& q_dense) const {
    const uint8_t* p = slotted_ ? qslots_.row(p_idx) : quant_.blob.data() + quant_.row_off[p_idx];

    uint16_t n16;
    _Float16 scale16;
    std::memcpy(&n16, p, sizeof(n16));
    std::memcpy(&scale16, p + 2, sizeof(scale16));
    const uint32_t p_num = n16;

    const uint16_t* idx = reinterpret_cast<const uint16_t*>(p + QuantCSR::kHeader);
    const uint8_t* code = p + QuantCSR::kHeader + 2 * static_cast<size_t>(p_num);
    const float* q = q_dense.data();

    float res = 0.0f;
#pragma omp simd reduction(+ : res)
    for (uint32_t i = 0; i < p_num; ++i) {
        res += static_cast<float>(code[i]) * q[idx[i]];
    }

    return 1.0f - res * static_cast<float>(scale16);
}

void SPARSE_HNSW::enableQuantizedTraversal(uint32_t slot_size) {
    if (slot_size > 0) {
        enableSlottedTraversal(slot_size);
        return;
    }
    quant_.build(*data_matrix_);
    quantized_ = true;
}

void SPARSE_HNSW::buildSeedTable(uint32_t top_k) {
    const CSRMatrix* src = original_data_matrix_ ? original_data_matrix_ : data_matrix_;
    seed_table_.build(*src, top_k);
}

void SPARSE_HNSW::setSeedParams(int terms, int per_term) {
    seed_terms_ = std::max(0, terms);
    seed_per_term_ = std::max(1, per_term);
}

// Seeds: the top seed_per_term_ documents of each of the query's seed_terms_ heaviest terms.
void SPARSE_HNSW::collectSeeds(CSRMatrix* query_matrix, uint32_t query_id, SearchScratch& scratch) const {
    scratch.seed_ids.clear();
    if (!seedingEnabled()) {
        return;
    }

    const int64_t q_start = query_matrix->indptr[query_id];
    const int64_t q_end = query_matrix->indptr[query_id + 1];
    scratch.seed_terms.clear();
    scratch.seed_terms.reserve(static_cast<size_t>(q_end - q_start));
    for (int64_t i = q_start; i < q_end; ++i) {
        scratch.seed_terms.push_back(
            {static_cast<float>(query_matrix->indices_data[i].data), query_matrix->indices_data[i].indice});
    }

    const size_t h = std::min<size_t>(static_cast<size_t>(seed_terms_), scratch.seed_terms.size());
    std::partial_sort(scratch.seed_terms.begin(), scratch.seed_terms.begin() + h, scratch.seed_terms.end(),
                      std::greater<std::pair<float, uint32_t>>());

    const uint32_t take = std::min<uint32_t>(static_cast<uint32_t>(seed_per_term_), seed_table_.top_k);
    for (size_t t = 0; t < h; ++t) {
        const uint32_t* col = seed_table_.column(scratch.seed_terms[t].second);
        for (uint32_t u = 0; u < take; ++u) {
            if (col[u] != InvertedSeedTable::kNone) {
                scratch.seed_ids.push_back(col[u]);
            }
        }
    }
}

int SPARSE_HNSW::getRandomLevel() {
    // The standard HNSW level, floor(-ln(r) / ln(M)), with r kept above 0.
    double r = level_generator_(rng_);
    r = std::max(r, std::numeric_limits<double>::min());
    return static_cast<int>(-log(r) * (1.0 / log(M_)));
}

// Best-first search of one layer that keeps the ef best results. Each expansion of a node takes three passes:
//   1. scan its neighbor list, mark the unvisited neighbors and prefetch their rows.
//   2. on layer 0, once the result list is full, drop the neighbors that dimension overlap pruning rejects.
//   3. score the rest.
// The search ends at the usual HNSW bound or at an early stop. lock_links is set during the build, when other
// threads may be changing the neighbor lists.
std::priority_queue<std::pair<float, uint32_t>> SPARSE_HNSW::searchLayer(uint32_t query_id, const void* qty_ptr,
                                                                         std::vector<uint32_t> entry_points, int ef,
                                                                         int layer, SearchScratch& scratch,
                                                                         bool lock_links) const {
    scratch.prepare(max_elements_);

    MinPQ candidates;
    std::priority_queue<std::pair<float, uint32_t>> top_candidates;

    // 8-bit rows need the dense query, so the merge kernel (which has none) reads the fp16 rows.
    const bool use_quant = quantized_ && !fp16_rows_ && scratch.dense_query;
    const bool stop_rules = layer == 0 && (scratch.dense_query || scratch.merge_query) && scratch.patience_k > 0;
    const bool use_patience = patience_ > 0 && stop_rules;
    const bool use_gap = stop_gap_ >= 0.0 && stop_rules;
    const float gap_scale = static_cast<float>(1.0 - stop_gap_);
    uint32_t stale_expansions = 0;
    if (use_patience || use_gap) {
        scratch.kbest.clear();
        scratch.kbest.reserve(static_cast<size_t>(scratch.patience_k));
    }

    // Adds d to the best patience_k distances (kbest) and returns true if it got in.
    auto touchTopK = [&](float d) -> bool {
        if (!use_patience && !use_gap) {
            return false;
        }
        if (static_cast<int>(scratch.kbest.size()) < scratch.patience_k) {
            scratch.kbest.push_back(d);
            std::push_heap(scratch.kbest.begin(), scratch.kbest.end());
            return true;
        }
        if (d < scratch.kbest.front()) {
            std::pop_heap(scratch.kbest.begin(), scratch.kbest.end());
            scratch.kbest.back() = d;
            std::push_heap(scratch.kbest.begin(), scratch.kbest.end());
            return true;
        }
        return false;
    };
    const int64_t* qrow_off = quant_.row_off.empty() ? nullptr : quant_.row_off.data();
    const uint8_t* qblob = quant_.blob.empty() ? nullptr : quant_.blob.data();

    // With slots, row id starts at sbase + id * slot_size.
    const bool use_slots = use_quant && slotted_;
    const uint8_t* sbase = qslots_.base;
    const size_t slot_size = qslots_.slot_size;
    const uint32_t pf_end = use_slots ? static_cast<uint32_t>(slot_size) : 256; // bytes of a row to prefetch, at most
#ifdef SPARSE_HNSW_OUTCOME
    const bool oc_on = layer == 0 && !lock_links && use_quant;
    if (scratch.oc_stats.empty()) scratch.oc_stats.assign(kOcStats, 0);
    if (oc_on) {
        scratch.oc_id.clear(), scratch.oc_ov.clear(), scratch.oc_flag.clear(), scratch.oc_at.clear();
        scratch.oc_h16.clear(), scratch.oc_h32.clear(), scratch.oc_first.clear();
    }
    // Counts a distance call and the row lines it reads; on layer 0 also the row's overlap with the query, on the
    // full rows and on the rows the search reads.
    auto ocCall = [&](uint32_t id) {
        if (use_quant) scratch.oc_stats[0]++, scratch.oc_stats[1] += rowLines(id);
        if (oc_on) {
            const CSRMatrix& orig = original_data_matrix_ ? *original_data_matrix_ : *data_matrix_;
            scratch.oc_stats[kOcHist + std::min(overlapOf(id, scratch, orig), kOcHistMax)]++;
            scratch.oc_stats[kOcHist + kOcHistMax + 1 + std::min(overlapOf(id, scratch, *data_matrix_), kOcHistMax)]++;
        }
    };
#endif

    for (uint32_t entry_point : entry_points) {
#ifdef SPARSE_HNSW_PROFILE
        scratch.prof_ndist++;
        scratch.prof_bytes +=
            use_quant
                ? static_cast<uint64_t>(quantRowBytes(entry_point))
                : static_cast<uint64_t>(data_matrix_->indptr[entry_point + 1] - data_matrix_->indptr[entry_point]) *
                      sizeof(IndiceDataPair);
        scratch.prof_lines += profRowLines(entry_point, use_quant);
#endif
        float d = SPARSE_HNSW_TRAVERSAL_DISTANCE(entry_point);
#ifdef SPARSE_HNSW_OUTCOME
        ocCall(entry_point);
#endif
        touchTopK(d);
        candidates.push({d, entry_point});
        top_candidates.push({d, entry_point});
        scratch.markVisited(entry_point);
    }

    while (!candidates.empty()) {
        auto current = candidates.top();
        candidates.pop();

        // The typical HNSW stop: the nearest candidate left is farther than the ef-th result.
        if (top_candidates.size() >= static_cast<size_t>(ef) && current.first > top_candidates.top().first) {
            break;
        }
        // Distance-gap stop: this node scores below (1 - gamma) times the k-th best so far.
        if (use_gap && scratch.kbest.size() >= static_cast<size_t>(scratch.patience_k) &&
            1.0f - current.first < gap_scale * (1.0f - scratch.kbest.front())) {
            break;
        }

        uint32_t current_node = current.second;
#ifdef SPARSE_HNSW_OUTCOME
        if (oc_on) {
            scratch.oc_stats[kOcTop]++;
            const auto it = scratch.oc_at.find(current_node);
            if (it != scratch.oc_at.end()) scratch.oc_flag[it->second] |= 2;
        }
#endif

        const uint32_t* ll = get_neighbor_list_at_level(current_node, layer);
        if (!ll) {
            continue;
        }
        const uint32_t* neighbors = ll + 1;
        const int64_t* indptr = data_matrix_->indptr;
        const IndiceDataPair* vec_base = data_matrix_->indices_data;
        const uint8_t* visited_bytes = scratch.visited_bits.data();

        scratch.filtered_neighbors.clear();

        // Overlap pruning starts with the first expansion that begins with a full result list.
        const bool full = top_candidates.size() >= static_cast<size_t>(ef);
        const bool overlap_on = use_slots && inline_k_ > 0 && scratch.dense_query && layer == 0 && !lock_links && full;
        // The scan prefetches each neighbor's first slot line, unless a replay means nothing will read it.
        const bool touch_slots = overlap_on ? !SPARSE_HNSW_OVERLAP_REPLAYING : !SPARSE_HNSW_REPLAYING;

        // Pass 1: scan.
        {
            std::unique_lock<std::mutex> link_guard(link_locks_[current_node], std::defer_lock);
            if (lock_links) {
                link_guard.lock();
            }
            uint32_t count = getListCount(ll);
            scratch.filtered_neighbors.reserve(count);
#ifdef SPARSE_HNSW_PROFILE
            scratch.prof_graph_bytes += static_cast<uint64_t>(count + 1) * sizeof(uint32_t);
#endif

            // Prefetch the visited bits 4 neighbors ahead.
            for (uint32_t i = 0; i < count && i < 4; ++i) {
                __builtin_prefetch(visited_bytes + (neighbors[i] >> 3), 0, 3);
            }

            for (uint32_t i = 0; i < count; ++i) {
                if (i + 4 < count) {
                    __builtin_prefetch(visited_bytes + (neighbors[i + 4] >> 3), 0, 3);
                }
                uint32_t neighbor_id = neighbors[i];
                if (!scratch.isVisited(neighbor_id)) {
                    scratch.markVisited(neighbor_id);
                    scratch.filtered_neighbors.push_back(neighbor_id);
                    if (use_slots) {
                        if (touch_slots) {
                            __builtin_prefetch(sbase + neighbor_id * slot_size, 0, 3);
                        }
                    } else if (!SPARSE_HNSW_REPLAYING) {
                        __builtin_prefetch(use_quant ? static_cast<const void*>(qrow_off + neighbor_id)
                                                     : static_cast<const void*>(indptr + neighbor_id),
                                           0, 3);
                    }
                }
            }
        }

        // Pass 2: dimension overlap pruning.
        if (overlap_on) {
            // The slot lines are already on their way from the scan. Keep the neighbors that pass, in place, and
            // start fetching their rows.
            uint32_t* ids = scratch.filtered_neighbors.data();
            const uint32_t n = static_cast<uint32_t>(scratch.filtered_neighbors.size());
            uint32_t kept = 0;
            for (uint32_t j = 0; j < n; ++j) {
                const uint32_t neighbor_id = ids[j];
#ifdef SPARSE_HNSW_PROFILE
                scratch.prof_overlap_checks++;
#endif
#ifdef SPARSE_HNSW_PROFILE
                bool pass;
                if (scratch.overlap_replay) {
                    pass = scratch.overlap_replay[scratch.overlap_replay_idx++] != 0;
                } else {
                    pass = inlinePasses(neighbor_id, scratch.q_dense.data());
                    if (scratch.overlap_record) scratch.overlap_record->push_back(pass ? 1 : 0);
                }
#else
                const bool pass = inlinePasses(neighbor_id, scratch.q_dense.data());
#endif
#ifdef SPARSE_HNSW_OUTCOME
                if (oc_on) scratch.oc_stats[2]++, scratch.oc_stats[3] += !pass;
#endif
                if (!pass) {
#ifdef SPARSE_HNSW_PROFILE
                    scratch.prof_overlap_rejects++;
                    if (!scratch.replay) scratch.prof_lines += profOverlapLines(neighbor_id);
#endif
                    continue;
                }
                if (!SPARSE_HNSW_REPLAYING) {
                    __builtin_prefetch(sbase + neighbor_id * slot_size, 0, 3);
                }
                ids[kept++] = neighbor_id;
            }
            scratch.filtered_neighbors.resize(kept);
        }

        const uint32_t nfilter = static_cast<uint32_t>(scratch.filtered_neighbors.size());
        const uint32_t* filtered = scratch.filtered_neighbors.data();

        bool improved = false;

        // Pass 3: distance calculation. Prefetch the first two lines of every row now, then up to four lines of the next row.
        if (!SPARSE_HNSW_REPLAYING) {
            for (uint32_t j = 0; j < nfilter; ++j) {
                const char* vec = use_slots   ? reinterpret_cast<const char*>(sbase + filtered[j] * slot_size)
                                  : use_quant ? reinterpret_cast<const char*>(qblob + qrow_off[filtered[j]])
                                              : reinterpret_cast<const char*>(vec_base + indptr[filtered[j]]);
                __builtin_prefetch(vec, 0, 2);
                __builtin_prefetch(vec + 64, 0, 2);
            }
        }

        for (uint32_t j = 0; j < nfilter; ++j) {
            uint32_t neighbor_id = filtered[j];

            if (j + 1 < nfilter && !SPARSE_HNSW_REPLAYING) {
                const char* next_vec = use_slots   ? reinterpret_cast<const char*>(sbase + filtered[j + 1] * slot_size)
                                       : use_quant ? reinterpret_cast<const char*>(qblob + qrow_off[filtered[j + 1]])
                                                   : reinterpret_cast<const char*>(vec_base + indptr[filtered[j + 1]]);
                // pf_end keeps these prefetches inside the slot.
                __builtin_prefetch(next_vec, 0, 3);
                __builtin_prefetch(next_vec + 64, 0, 3);
                if (128 < pf_end) {
                    __builtin_prefetch(next_vec + 128, 0, 3);
                }
                if (192 < pf_end) {
                    __builtin_prefetch(next_vec + 192, 0, 3);
                }
            }

#ifdef SPARSE_HNSW_PROFILE
            scratch.prof_ndist++;
            if (!scratch.replay) {
                scratch.prof_bytes += use_quant ? static_cast<uint64_t>(quantRowBytes(neighbor_id))
                                                : static_cast<uint64_t>(indptr[neighbor_id + 1] - indptr[neighbor_id]) *
                                                      sizeof(IndiceDataPair);
                scratch.prof_lines += profRowLines(neighbor_id, use_quant);
            }
#endif
            float dist = SPARSE_HNSW_TRAVERSAL_DISTANCE(neighbor_id);

            if (touchTopK(dist)) {
                improved = true;
            }

            const bool added_to_candidate_list =
                top_candidates.size() < static_cast<size_t>(ef) || dist < top_candidates.top().first;
#ifdef SPARSE_HNSW_OUTCOME
            ocCall(neighbor_id);
            if (oc_on && full) {
                uint8_t h16 = 0, h32 = 0, first = 32;
                topHits(neighbor_id, scratch, h16, h32, first);
                scratch.oc_at.emplace(neighbor_id, static_cast<uint32_t>(scratch.oc_id.size()));
                scratch.oc_id.push_back(neighbor_id);
                scratch.oc_ov.push_back(static_cast<uint16_t>(overlapOf(neighbor_id, scratch, *data_matrix_)));
                scratch.oc_flag.push_back(added_to_candidate_list ? 1 : 0);
                scratch.oc_h16.push_back(h16), scratch.oc_h32.push_back(h32), scratch.oc_first.push_back(first);
            }
#endif
            if (added_to_candidate_list) {
                candidates.push({dist, neighbor_id});
                // Prefetch the neighbor list of the node most likely to be expanded next.
                __builtin_prefetch(get_neighbor_list_at_level(candidates.top().second, layer), 0, 3);
                top_candidates.push({dist, neighbor_id});

                if (top_candidates.size() > static_cast<size_t>(ef)) {
                    top_candidates.pop();
                }
            }
        }

        // Patience stop: patience_ expansions in a row improved none of the best patience_k results.
        if (use_patience) {
            if (improved) {
                stale_expansions = 0;
            } else if (++stale_expansions >= static_cast<uint32_t>(patience_)) {
                break;
            }
        }
    }

#ifdef SPARSE_HNSW_OUTCOME
    if (oc_on) outcomeClose(scratch, top_candidates);
#endif
    scratch.clear();
    return top_candidates;
}

// The HNSW neighbor heuristic: go through the candidates nearest first and keep one only if it is closer to the node
// than to every neighbor kept so far. With M or fewer candidates, keep them all.
std::vector<uint32_t> SPARSE_HNSW::selectNeighborsHeuristic(uint32_t node_id,
                                                            std::priority_queue<std::pair<float, uint32_t>> candidates,
                                                            int M) {
    if (candidates.size() <= static_cast<size_t>(M)) {
        std::priority_queue<std::pair<float, uint32_t>> temp = candidates;
        std::vector<uint32_t> result;
        while (!temp.empty()) {
            result.push_back(temp.top().second);
            temp.pop();
        }
        return result;
    }

    MinPQ working_set;
    while (!candidates.empty()) {
        working_set.push(candidates.top());
        candidates.pop();
    }
    std::vector<uint32_t> results_set;

    while (!working_set.empty() && static_cast<int>(results_set.size()) < M) {
        auto current = working_set.top();
        working_set.pop();

        bool good = true;
        for (int result : results_set) {
            float dist = distance(&current.second, &result, data_matrix_, nullptr);
            if (dist < current.first) {
                good = false;
                break;
            }
        }

        if (good) {
            results_set.push_back(current.second);
        }
    }

    return results_set;
}

// Links node_id to the neighbors the heuristic picks, then links each of them back. When a neighbor's list is full
// (2M on layer 0, M above), the heuristic picks its new list from its old links plus node_id.
void SPARSE_HNSW::connectNeighbors(uint32_t node_id, std::priority_queue<std::pair<float, uint32_t>> candidates,
                                   int level, int M) {
    std::vector<uint32_t> selected_neighbors = selectNeighborsHeuristic(node_id, std::move(candidates), M);

    {
        std::lock_guard<std::mutex> link_guard(link_locks_[node_id]);
        setNeighborsAtLevel(node_id, level, selected_neighbors, M);
    }

    const int neighbor_max_degree = (level == 0) ? (2 * M_) : M_;

    for (uint32_t neighbor : selected_neighbors) {
        uint32_t* ll = get_neighbor_list_at_level(neighbor, level);
        if (!ll) {
            continue;
        }
        std::lock_guard<std::mutex> link_guard(link_locks_[neighbor]);
        uint32_t cnt = getListCount(ll);

        bool present = false;
        for (uint32_t i = 0; i < cnt; ++i) {
            if (ll[1 + i] == node_id) {
                present = true;
                break;
            }
        }
        if (present) {
            continue;
        }

        if (static_cast<int>(cnt) < neighbor_max_degree) {
            ll[1 + cnt] = node_id;
            setListCount(ll, cnt + 1);
        } else {
            std::priority_queue<std::pair<float, uint32_t>> econn_candidates;
            econn_candidates.push({distance(&neighbor, &node_id, data_matrix_, nullptr), node_id});
            for (uint32_t i = 0; i < cnt; ++i) {
                uint32_t other = ll[1 + i];
                econn_candidates.push({distance(&neighbor, &other, data_matrix_, nullptr), other});
            }
            std::vector<uint32_t> reduced_neighbors =
                selectNeighborsHeuristic(neighbor, std::move(econn_candidates), neighbor_max_degree);
            setNeighborsAtLevel(neighbor, level, reduced_neighbors, neighbor_max_degree);
        }
    }
}

void SPARSE_HNSW::addPoint(uint32_t node_id, uint32_t label) {
    addPointInternal(node_id, label, insert_scratch_);
}

// HNSW insert: a greedy descent (ef = 1) to the node's level, then on each layer down to 0 a search with
// ef_construction and connectNeighbors. global_lock_ stays held only if the node becomes the new top level.
void SPARSE_HNSW::addPointInternal(uint32_t node_id, uint32_t label, SearchScratch& scratch) {
    int level = element_levels_[label];

    std::unique_lock<std::mutex> global_guard(global_lock_);
    if (entry_point_ == -1) {
        entry_point_ = label;
        max_level_ = level;
        return;
    }
    int max_level_copy = max_level_;
    uint32_t entry_point_copy = entry_point_;
    if (level <= max_level_copy) {
        global_guard.unlock();
    }

    std::vector<uint32_t> entry_points = {entry_point_copy};

    for (int lc = max_level_copy; lc > level; --lc) {
        std::priority_queue<std::pair<float, uint32_t>> nearest =
            searchLayer(node_id, data_matrix_, entry_points, 1, lc, scratch, true);
        if (!nearest.empty()) {
            entry_points.clear();
            while (!nearest.empty()) {
                entry_points.push_back(nearest.top().second);
                nearest.pop();
            }
        }
    }

    for (int lc = level; lc >= 0; --lc) {
        std::priority_queue<std::pair<float, uint32_t>> candidates =
            searchLayer(node_id, data_matrix_, entry_points, ef_construction_, lc, scratch, true);
        if (!candidates.empty()) {
            entry_points.clear();
            std::priority_queue<std::pair<float, uint32_t>> temp = candidates;
            while (!temp.empty()) {
                entry_points.push_back(temp.top().second);
                temp.pop();
            }
        }

        connectNeighbors(label, std::move(candidates), lc, M_);
    }

    if (level > max_level_copy) {
        max_level_ = level;
        entry_point_ = label;
    }
}

void SPARSE_HNSW::addPointsBatch(int num_points) {
    int start = 0;
    if (entry_point_ == -1 && num_points > 0) {
        // Insert the first node alone, so every parallel insert has an entry point.
        addPointInternal(0, 0, insert_scratch_);
        start = 1;
    }

#pragma omp parallel
    {
        SearchScratch scratch;
        scratch.prepare(max_elements_);

#pragma omp for schedule(dynamic, 16)
        for (int i = start; i < num_points; ++i) {
            addPointInternal(static_cast<uint32_t>(i), static_cast<uint32_t>(i), scratch);
        }
    }
}

// One query: make the dense query (not with the merge kernel), descend the upper layers greedily, add the seeds,
// then search layer 0. The stops track the k-th best result, where k is k * beta when searchKNNBatch re-scores.
std::priority_queue<std::pair<float, uint32_t>> SPARSE_HNSW::searchKNN(uint32_t query_id, CSRMatrix* query_matrix,
                                                                       int k, int ef, SearchScratch& scratch) const {
    if (entry_point_ == -1) {
        return {};
    }

    const int64_t q_start = query_matrix->indptr[query_id];
    const int64_t q_end = query_matrix->indptr[query_id + 1];
    const IndiceDataPair* q_indices = query_matrix->indices_data + q_start;
    const uint32_t q_num = static_cast<uint32_t>(q_end - q_start);
    if (merge_kernel_) {
        scratch.merge_query = true;
    } else {
        scratch.scatterQuery(dim_, q_indices, q_num);
    }
#ifdef SPARSE_HNSW_OUTCOME
    scratch.oc_qnnz = q_num;
#endif

    std::vector<uint32_t> entry_points = {entry_point_};

    for (int lc = max_level_; lc > 0; --lc) {
        std::priority_queue<std::pair<float, uint32_t>> nearest =
            searchLayer(query_id, query_matrix, entry_points, 1, lc, scratch);
        if (!nearest.empty()) {
            entry_points.clear();
            while (!nearest.empty()) {
                entry_points.push_back(nearest.top().second);
                nearest.pop();
            }
        }
    }

    collectSeeds(query_matrix, query_id, scratch);
    if (!scratch.seed_ids.empty()) {
        entry_points.insert(entry_points.end(), scratch.seed_ids.begin(), scratch.seed_ids.end());
        std::sort(entry_points.begin(), entry_points.end());
        entry_points.erase(std::unique(entry_points.begin(), entry_points.end()), entry_points.end());
    }
    scratch.patience_k = k;
    std::priority_queue<std::pair<float, uint32_t>> result =
        searchLayer(query_id, query_matrix, entry_points, std::max(ef, k), 0, scratch);

    if (merge_kernel_) {
        scratch.merge_query = false;
    } else {
        scratch.unscatterQuery(q_indices, q_num);
    }

    // Drop the farthest results until k remain.
    while (static_cast<int>(result.size()) > k) {
        result.pop();
    }
    return result;
}

std::priority_queue<std::pair<float, uint32_t>> SPARSE_HNSW::searchKNN(uint32_t query_id, CSRMatrix* query_matrix,
                                                                       int k, int ef) const {
    SearchScratch scratch;
    return searchKNN(query_id, query_matrix, k, ef, scratch);
}

// Searches all queries in parallel. With pruned rows (alpha < 1), each search returns k * beta results; with
// beta > 1, they are re-scored on the full rows and the best k are kept.
void SPARSE_HNSW::searchKNNBatch(CSRMatrix* query_matrix, int num_queries, int k, int ef,
                                 std::vector<uint32_t>& out_labels) const {
    int k_hat = k;
    if (alpha_ < 1.0f) {
        k_hat = k * beta_;
    }
    out_labels.assign(static_cast<size_t>(num_queries) * static_cast<size_t>(k), 0);

    const bool refine = (alpha_ < 1.0f && beta_ > 1);
    std::vector<uint32_t> approx_labels(static_cast<size_t>(num_queries) * static_cast<size_t>(k_hat), 0);
#pragma omp parallel
    {
        SearchScratch scratch;
        scratch.prepare(max_elements_);

        std::vector<std::pair<float, uint32_t>> heap;
        if (refine) heap.reserve(static_cast<size_t>(k));

#pragma omp for schedule(dynamic, 4)
        for (int i = 0; i < num_queries; ++i) {
            std::priority_queue<std::pair<float, uint32_t>> nns =
                searchKNN(static_cast<uint32_t>(i), query_matrix, k_hat, ef, scratch);
            const size_t base = static_cast<size_t>(i) * static_cast<size_t>(k_hat);
            while (!nns.empty()) {
                approx_labels[base + (static_cast<size_t>(k_hat) - nns.size())] = nns.top().second;
                nns.pop();
            }
        }

        // Re-score on the full rows, prefetching the next candidate's row (4 lines).
        if (refine) {
#pragma omp for schedule(dynamic, 4)
            for (int i = 0; i < num_queries; ++i) {
                const size_t base = static_cast<size_t>(i) * static_cast<size_t>(k_hat);
                const uint32_t query_id = static_cast<uint32_t>(i);

                const int64_t q_start = query_matrix->indptr[query_id];
                const int64_t q_end = query_matrix->indptr[query_id + 1];
                const IndiceDataPair* q_indices = query_matrix->indices_data + q_start;
                const uint32_t q_num = static_cast<uint32_t>(q_end - q_start);
                if (!merge_kernel_) {
                    scratch.scatterQuery(dim_, q_indices, q_num);
                }

                const int64_t* refine_indptr = original_data_matrix_->indptr;
                const IndiceDataPair* refine_base = original_data_matrix_->indices_data;
                {
                    const char* vec = reinterpret_cast<const char*>(refine_base + refine_indptr[approx_labels[base]]);
                    __builtin_prefetch(vec, 0, 3);
                    __builtin_prefetch(vec + 64, 0, 3);
                    __builtin_prefetch(vec + 128, 0, 3);
                    __builtin_prefetch(vec + 192, 0, 3);
                }

                heap.clear();
                for (int j = 0; j < k_hat; ++j) {
                    const uint32_t label = approx_labels[base + j];
                    if (j + 1 < k_hat) {
                        const char* next_vec =
                            reinterpret_cast<const char*>(refine_base + refine_indptr[approx_labels[base + j + 1]]);
                        __builtin_prefetch(next_vec, 0, 3);
                        __builtin_prefetch(next_vec + 64, 0, 3);
                        __builtin_prefetch(next_vec + 128, 0, 3);
                        __builtin_prefetch(next_vec + 192, 0, 3);
                    }
#ifdef SPARSE_HNSW_PROFILE
                    scratch.prof_refine_ndist++;
                    scratch.prof_refine_bytes += static_cast<uint64_t>(original_data_matrix_->indptr[label + 1] -
                                                                       original_data_matrix_->indptr[label]) *
                                                 sizeof(IndiceDataPair);
#endif
                    const float d = merge_kernel_ ? distance(&query_id, &label, original_data_matrix_, query_matrix)
                                                  : SPARSE_HNSW_DISTANCE_DENSE_REFINE(original_data_matrix_, label);
                    if (static_cast<int>(heap.size()) < k) {
                        heap.emplace_back(d, label);
                        std::push_heap(heap.begin(), heap.end());
                    } else if (d < heap.front().first) {
                        std::pop_heap(heap.begin(), heap.end());
                        heap.back() = {d, label};
                        std::push_heap(heap.begin(), heap.end());
                    }
                }
                if (!merge_kernel_) {
                    scratch.unscatterQuery(q_indices, q_num);
                }
                const size_t out_base = static_cast<size_t>(i) * static_cast<size_t>(k);
                while (!heap.empty()) {
                    std::pop_heap(heap.begin(), heap.end());
                    out_labels[out_base + heap.size() - 1] = heap.back().second;
                    heap.pop_back();
                }
            }
        } else {
#pragma omp single
            { out_labels = std::move(approx_labels); }
        }

#ifdef SPARSE_HNSW_OUTCOME
        {
            std::lock_guard<std::mutex> guard(oc_mu_);
            for (size_t i = 0; i < scratch.oc_stats.size(); ++i) oc_tot_[i] += scratch.oc_stats[i];
        }
#endif

#ifdef SPARSE_HNSW_PROFILE
        prof_ndist_.fetch_add(scratch.prof_ndist, std::memory_order_relaxed);
        prof_bytes_.fetch_add(scratch.prof_bytes, std::memory_order_relaxed);
        prof_graph_bytes_.fetch_add(scratch.prof_graph_bytes, std::memory_order_relaxed);
        prof_refine_ndist_.fetch_add(scratch.prof_refine_ndist, std::memory_order_relaxed);
        prof_refine_bytes_.fetch_add(scratch.prof_refine_bytes, std::memory_order_relaxed);
        prof_overlap_checks_.fetch_add(scratch.prof_overlap_checks, std::memory_order_relaxed);
        prof_overlap_rejects_.fetch_add(scratch.prof_overlap_rejects, std::memory_order_relaxed);
        prof_lines_.fetch_add(scratch.prof_lines, std::memory_order_relaxed);
#endif
    }
}

#ifdef SPARSE_HNSW_OUTCOME
// Number of terms that row id of m shares with the query.
uint32_t SPARSE_HNSW::overlapOf(uint32_t id, const SearchScratch& s, const CSRMatrix& m) const {
    uint32_t overlap = 0;
    for (int64_t p = m.indptr[id]; p < m.indptr[id + 1]; ++p) {
        const IndiceDataPair& e = m.indices_data[p];
        overlap += static_cast<float>(e.data) != 0.0f && s.q_dense[e.indice] != 0.0f;
    }
    return overlap;
}

// Lines a distance on 8-bit row id reads, plus the slot's line for an overflowed row.
uint32_t SPARSE_HNSW::rowLines(uint32_t id) const {
    const uint32_t bytes = quantRowBytes(id);
    return (bytes + 63) / 64 + (slotted_ && bytes > qslots_.slot_size ? 1 : 0);
}

// How many of row id's top 16 and top 32 terms are query terms (ties broken as in the slots), and the rank of the
// first query term among them (32 = none).
void SPARSE_HNSW::topHits(uint32_t id, const SearchScratch& s, uint8_t& h16, uint8_t& h32, uint8_t& first) const {
    std::array<std::pair<float, uint16_t>, 32> best{};
    int kept = 0;
    for (int64_t p = data_matrix_->indptr[id]; p < data_matrix_->indptr[id + 1]; ++p) {
        const IndiceDataPair& e = data_matrix_->indices_data[p];
        const std::pair<float, uint16_t> c{static_cast<float>(e.data), static_cast<uint16_t>(e.indice)};
        if (kept == 32 && c.first <= best[31].first) continue;
        int j = std::min(kept, 31);
        for (; j > 0 && best[j - 1].first < c.first; --j) best[j] = best[j - 1];
        best[j] = c;
        kept = std::min(kept + 1, 32);
    }
    h16 = h32 = 0, first = 32;
    for (int j = 0; j < kept; ++j) {
        const bool hit = s.q_dense[best[j].second] != 0.0f;
        h32 += hit, h16 += hit && j < 16;
        if (hit && first == 32) first = static_cast<uint8_t>(j);
    }
}

// Marks the neighbors the search returns (the top k * beta), then adds every checked neighbor to the counts.
void SPARSE_HNSW::outcomeClose(SearchScratch& s, std::priority_queue<std::pair<float, uint32_t>> top) const {
    while (static_cast<int>(top.size()) > s.patience_k) top.pop();
    for (; !top.empty(); top.pop()) {
        const auto it = s.oc_at.find(top.top().second);
        if (it != s.oc_at.end()) s.oc_flag[it->second] |= 4;
    }
    const size_t width = 1 + kIdealT.size();
    for (size_t i = 0; i < s.oc_id.size(); ++i) {
        const uint8_t f = s.oc_flag[i];
        const size_t cls = !(f & 1) ? 0 : (f & 4) ? 3 : (f & 2) ? 2 : 1, c = 4 + width * cls;
        s.oc_stats[c]++;
        s.oc_stats[kOcTop + 1 + cls * 50 + s.oc_h16[i]]++;
        s.oc_stats[kOcTop + 1 + cls * 50 + 17 + s.oc_h32[i]]++;
        s.oc_stats[kOcFirst + cls * 33 + s.oc_first[i]]++;
        for (size_t t = 0; t < kIdealT.size(); ++t)
            s.oc_stats[c + 1 + t] += 100u * s.oc_ov[i] <= static_cast<uint32_t>(kIdealT[t]) * s.oc_qnnz;
    }
}

std::vector<uint64_t> SPARSE_HNSW::outcomeStats() const {
    std::lock_guard<std::mutex> guard(oc_mu_);
    std::vector<uint64_t> out(kOcStats, 0);
    out.swap(oc_tot_);
    return out;
}
#endif

// Dimension overlap pruning check: true if one of the row's first inline_k_ IDs (its top-k terms) is a query term.
bool SPARSE_HNSW::inlinePasses(uint32_t id, const float* q) const {
    const uint8_t* p = qslots_.row(id);
    uint16_t n;
    std::memcpy(&n, p, sizeof(n));
    const uint16_t* idx = reinterpret_cast<const uint16_t*>(p + QuantCSR::kHeader);
    for (uint32_t j = 0, k = std::min<uint32_t>(n, inline_k_); j < k; ++j) {
        if (q[idx[j]] != 0.0f) {
            return true;
        }
    }
    return false;
}

// The index reads search_matrix from now on (for example, the pruned rows). The matrix given to the constructor
// is kept for the re-scoring and the seed table.
void SPARSE_HNSW::setSearchMatrix(CSRMatrix* search_matrix) {
    if (!original_data_matrix_) {
        original_data_matrix_ = data_matrix_;
    }
    data_matrix_ = search_matrix;
}

void SPARSE_HNSW::setPrunedDataMatrix(CSRMatrix* pruned_data_matrix) {
    setSearchMatrix(pruned_data_matrix);
}

CSRMatrix* SPARSE_HNSW::pruneMatrix(const CSRMatrix* m) {
    return sparse_hnsw::pruneMatrixWithAlpha(m, alpha_);
}

void SPARSE_HNSW::printInfo() const {
    std::cout << "\nSPARSE_HNSW Index Info:\n";
    std::cout << "Dimension: " << dim_ << "\n";
    std::cout << "M (max connections per layer): " << M_ << "\n";
    std::cout << "ef_construction: " << ef_construction_ << "\n";
    std::cout << "Max elements: " << max_elements_ << "\n";
    std::cout << "Current number of nodes: " << data_matrix_->nrow << "\n";
    std::cout << "Max level: " << max_level_ << "\n";
    std::cout << "Entry point ID: " << entry_point_ << "\n";

    std::vector<int> layer_counts;
    for (int level_id = 0; level_id <= max_level_; ++level_id) {
        int count = 0;
        size_t num_nodes = static_cast<size_t>(data_matrix_->nrow);
        for (size_t node_id = 0; node_id < num_nodes; ++node_id) {
            if (!getNeighborsAtLevel(static_cast<uint32_t>(node_id), level_id).empty()) {
                count++;
            }
        }
        layer_counts.push_back(count);
    }
    for (size_t i = 0; i < layer_counts.size(); ++i) {
        std::cout << "Layer " << i << " has " << layer_counts[i] << " nodes\n";
    }
}
