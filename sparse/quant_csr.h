// quant_csr.h: 8-bit copies of the document rows, which the search reads instead of the fp16 matrix.
//
// Each row is [u16 n][fp16 scale][n x u16 term ID][n x u8 code], where scale is the row's largest weight / 255 and
// code = round(weight / scale), so weights must not be negative. QuantCSR stores the rows back to back, so finding a
// row needs an offset lookup. QuantSlots gives every row a fixed 64 B-aligned slot instead.

#pragma once
#ifndef QUANT_CSR_H_
#define QUANT_CSR_H_

#include "csr_matrix.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

namespace sparse_hnsw {
    struct QuantCSR {
        std::vector<uint8_t> blob;
        std::vector<int64_t> row_off; // where each row starts in blob (nrow + 1 entries)
        int64_t nrow{0}, ncol{0}, nnz{0};

        static constexpr uint32_t kHeader = 4; // u16 count + fp16 scale

        bool empty() const { return blob.empty(); }

        size_t bytes() const { return blob.size() + row_off.size() * sizeof(int64_t); }

        // Bytes that a distance on row r reads, padding included.
        uint32_t rowBytes(uint32_t r) const { return static_cast<uint32_t>(row_off[r + 1] - row_off[r]); }

        void build(const CSRMatrix &m);

        // Size of row r: the header plus 3 B per entry, rounded up to 4 B.
        static int64_t rowSize(const CSRMatrix &m, int64_t r) {
            const int64_t sz = static_cast<int64_t>(kHeader) + 3 * (m.indptr[r + 1] - m.indptr[r]);
            return (sz + 3) & ~static_cast<int64_t>(3);
        }

        // Writes row r of m to p and returns its number of negative entries. With top_k > 0, the row's top_k
        // heaviest entries come first and the rest follow, each part in ID order, so the first top_k IDs are the
        // row's top terms. The distance does not depend on the order.
        static int64_t writeRow(const CSRMatrix &m, int64_t r, uint8_t *p, uint32_t top_k = 0);
    };

    inline void QuantCSR::build(const CSRMatrix &m) {
        nrow = m.nrow;
        ncol = m.ncol;
        nnz = m.nnz;

        // First pass: the size of every row. Rounding up to 4 B keeps the next row's 16-bit IDs aligned.
        row_off.assign(static_cast<size_t>(nrow) + 1, 0);
        for (int64_t r = 0; r < nrow; ++r) {
            const int64_t n = m.indptr[r + 1] - m.indptr[r];
            // 65535 is reserved to mark an overflowed slot in QuantSlots.
            if (n >= 65535) {
                std::cerr << "QuantCSR: row " << r << " has " << n
                          << " entries, which does not fit the u16 row header (max 65534)." << std::endl;
                std::exit(1);
            }
            row_off[r + 1] = rowSize(m, r);
        }
        for (int64_t r = 0; r < nrow; ++r) {
            row_off[r + 1] += row_off[r];
        }
        blob.assign(static_cast<size_t>(row_off[nrow]), 0);

        // Second pass: write the rows.
        int64_t neg_entries = 0;
#pragma omp parallel for schedule(static) reduction(+ : neg_entries)
        for (int64_t r = 0; r < nrow; ++r) {
            neg_entries += writeRow(m, r, blob.data() + row_off[r]);
        }

        if (neg_entries > 0) {
            std::cerr << "QuantCSR: matrix has " << neg_entries
                      << " negative values; the unsigned u8 layout cannot represent "
                         "them. Use the fp16 path for this dataset."
                      << std::endl;
            std::exit(1);
        }
    }

    inline int64_t QuantCSR::writeRow(const CSRMatrix &m, int64_t r, uint8_t *p, uint32_t top_k) {
        const int64_t s = m.indptr[r];
        const int64_t e = m.indptr[r + 1];
        const uint32_t n = static_cast<uint32_t>(e - s);
        int64_t neg = 0;
        float rmax = 0.0f;
        for (int64_t i = s; i < e; ++i) {
            const float v = static_cast<float>(m.indices_data[i].data);
            neg += v < 0.0f;
            rmax = std::max(rmax, v);
        }
        const _Float16 scale16 = static_cast<_Float16>(rmax > 0.0f ? rmax / 255.0f : 0.0f);
        const float scale = static_cast<float>(scale16);
        const float inv = (scale > 0.0f) ? 1.0f / scale : 0.0f;
        const uint16_t n16 = static_cast<uint16_t>(n);
        std::memcpy(p, &n16, sizeof(n16));
        std::memcpy(p + 2, &scale16, sizeof(scale16));
        uint16_t *idx = reinterpret_cast<uint16_t *>(p + kHeader);
        uint8_t *code = p + kHeader + 2 * static_cast<size_t>(n);
        thread_local std::vector<uint32_t> ord;
        ord.resize(n);
        for (uint32_t i = 0; i < n; ++i) ord[i] = i;
        if (top_k > 0 && top_k < n) {
            std::stable_sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
                return static_cast<float>(m.indices_data[s + a].data) > static_cast<float>(m.indices_data[s + b].data);
            });
            std::sort(ord.begin(), ord.begin() + top_k); // each part back in ID order
            std::sort(ord.begin() + top_k, ord.end());
        }
        for (uint32_t i = 0; i < n; ++i) {
            const IndiceDataPair &src = m.indices_data[s + ord[i]];
            idx[i] = src.indice;
            const int q = static_cast<int>(static_cast<float>(src.data) * inv + 0.5f);
            code[i] = static_cast<uint8_t>(std::min(255, std::max(0, q)));
        }
        return neg;
    }

    // Quantized rows in fixed-size, 64 B-aligned slots. Row r starts at base + r * slot_size, so finding it needs no
    // lookup. A row too long for its slot goes to the overflow blob, and the slot holds kOverflow as its count and
    // the row's offset in the blob at byte 8.
    struct QuantSlots {
        static constexpr uint16_t kOverflow = 0xFFFF;
        uint32_t slot_size{0};
        uint32_t top_k{0}; // > 0: each row's top_k terms come first; 0: ID order
        int64_t overflow_rows{0};
        std::vector<uint8_t> storage;
        std::vector<uint8_t> overflow;
        uint8_t *base{nullptr};

        bool empty() const { return base == nullptr; }
        size_t bytes() const { return storage.size() + overflow.size(); }

        // Writes m straight into the slots, with no QuantCSR copy in between.
        void build(const CSRMatrix &m, uint32_t size_bytes, uint32_t k = 0) {
            top_k = k;
            if (size_bytes < 64 || size_bytes % 64 != 0) {
                std::cerr << "QuantSlots: slot_size must be a positive multiple of 64." << std::endl;
                std::exit(1);
            }
            slot_size = size_bytes;
            std::vector<int64_t> over_off(static_cast<size_t>(m.nrow), -1);
            int64_t total = 0;
            for (int64_t r = 0; r < m.nrow; ++r) {
                if (m.indptr[r + 1] - m.indptr[r] >= 65535) {
                    std::cerr << "QuantSlots: row " << r << " exceeds the u16 row header." << std::endl;
                    std::exit(1);
                }
                const int64_t sz = QuantCSR::rowSize(m, r);
                if (sz > static_cast<int64_t>(slot_size)) {
                    over_off[r] = total;
                    total += sz;
                }
            }
            storage.assign(static_cast<size_t>(m.nrow) * slot_size + 64, 0);
            overflow.assign(static_cast<size_t>(total), 0);
            const uintptr_t raw = reinterpret_cast<uintptr_t>(storage.data());
            base = storage.data() + ((64 - raw % 64) % 64);
            int64_t over = 0, neg = 0;
#pragma omp parallel for schedule(static) reduction(+ : over, neg)
            for (int64_t r = 0; r < m.nrow; ++r) {
                uint8_t *slot = base + static_cast<size_t>(r) * slot_size;
                if (over_off[r] < 0) {
                    neg += QuantCSR::writeRow(m, r, slot, k);
                } else {
                    neg += QuantCSR::writeRow(m, r, overflow.data() + over_off[r], k);
                    std::memcpy(slot, &kOverflow, sizeof(kOverflow));
                    std::memcpy(slot + 8, &over_off[r], sizeof(int64_t));
                    over++;
                }
            }
            overflow_rows = over;
            if (neg > 0) {
                std::cerr << "QuantSlots: matrix has negative values; u8 layout cannot hold them." << std::endl;
                std::exit(1);
            }
        }

        // Size of the row at p, as in QuantCSR::rowSize.
        static uint32_t rowBytes(const uint8_t *p) {
            uint16_t n;
            std::memcpy(&n, p, sizeof(n));
            return (QuantCSR::kHeader + 3u * n + 3u) & ~3u;
        }

        // Returns row r, following an overflowed slot into the overflow blob.
        const uint8_t *row(uint32_t r) const {
            const uint8_t *s = base + static_cast<size_t>(r) * slot_size;
            uint16_t n;
            std::memcpy(&n, s, sizeof(n));
            if (n != kOverflow) {
                return s;
            }
            int64_t off;
            std::memcpy(&off, s + 8, sizeof(off));
            return overflow.data() + off;
        }
    };

} // namespace sparse_hnsw

#endif // QUANT_CSR_H_
