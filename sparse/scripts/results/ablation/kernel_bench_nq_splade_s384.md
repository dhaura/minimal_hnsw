# Kernel microbenchmark, nq_splade (kernel_bench_nq_splade_61256407.log; one core, local memory, alpha 0.85)

## Whole base, best of 3 reps

| kernel | ns/call | GB/s |
|---|---|---|
| floor-alu | 34.3 | 9.03 |
| floor-mem | 107.6 | 2.82 |
| dense-fp16 | 209.4 | 1.45 |
| dense-fp16-pf | 129.8 | 2.34 |
| merge | 456.2 | 0.67 |
| packed | 197.9 | 1.18 |
| slots | 141.4 | 1.65 |
| gate16 | 91.8 | 0.70 |
| inline16 | 100.6 | 0.81 |
| gate24 | 96.6 | 0.66 |
| inline24 | 111.0 | 0.84 |

| read-out | value |
|---|---|
| merge / dense-fp16 (dense query) | 2.18 |
| dense-fp16 / packed (u8 rows) | 1.06 |
| packed / slots (fixed slots) | 1.40 |
| merge / slots (R0 -> R3 per call) | 3.23 |
| dense-fp16 memory share | 84% |
| dense-fp16 fusion penalty ns (> 0: loads and ALU do not overlap) | 67.5 |
| inline16: check 91.8 ns, random-row pass 8.7%, measured 100.6 ns | |
| inline24: check 96.6 ns, random-row pass 14.9%, measured 111.0 ns | |

## Working-set sweep (ns/call, one rep)

| rows | MB (fp32 pairs) | floor-alu | floor-mem | merge | dense-fp16 | dense-fp16-pf | packed | slots | gate16 | gate24 | inline16 | inline24 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1,000 | 0.3 | 33.2 | 19.0 | 324.5 | 44.0 | 47.5 | 44.3 | 40.8 | 13.3 | 18.0 | 16.1 | 23.1 |
| 4,000 | 1.3 | 35.9 | 23.3 | 328.4 | 54.9 | 50.9 | 52.0 | 49.9 | 16.7 | 21.7 | 20.9 | 28.6 |
| 16,000 | 5.2 | 33.5 | 29.1 | 337.5 | 62.0 | 55.2 | 61.2 | 52.0 | 21.4 | 26.4 | 25.2 | 32.5 |
| 64,000 | 20.3 | 45.5 | 32.7 | 338.7 | 65.3 | 58.2 | 67.6 | 55.8 | 22.6 | 27.5 | 25.9 | 33.2 |
| 250,000 | 78.3 | 39.7 | 62.2 | 391.3 | 134.3 | 109.7 | 123.1 | 117.5 | 32.1 | 36.7 | 44.9 | 56.3 |
| 1,000,000 | 308.0 | 34.1 | 96.3 | 433.5 | 186.3 | 127.0 | 171.4 | 137.5 | 78.9 | 83.4 | 89.3 | 101.2 |
| 2,680,893 | 813.4 | 31.9 | 110.8 | 455.7 | 219.7 | 129.6 | 200.4 | 142.4 | 91.3 | 95.8 | 99.9 | 110.5 |

Random rows, 32 per batch as a neighbor list; floor-alu reads 16 L1-resident rows, floor-mem reads the rows
without arithmetic. GB/s counts row payload bytes (gate<K>: one 64 B line per call; inline<K>: + rows that pass).
