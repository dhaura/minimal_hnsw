# Kernel microbenchmark, msmarco_full (kernel_bench_msmarco_full_61256406.log; one core, local memory, alpha 0.85)

## Whole base, best of 3 reps

| kernel | ns/call | GB/s |
|---|---|---|
| floor-alu | 29.3 | 9.01 |
| floor-mem | 94.4 | 2.63 |
| dense-fp16 | 219.5 | 1.13 |
| dense-fp16-pf | 123.1 | 2.02 |
| merge | 399.2 | 0.62 |
| packed | 209.2 | 0.92 |
| slots | 133.5 | 1.44 |
| gate8 | 49.0 | 1.31 |
| inline8 | 50.9 | 1.37 |
| gate16 | 95.1 | 0.67 |
| inline16 | 101.4 | 0.77 |

| read-out | value |
|---|---|
| merge / dense-fp16 (dense query) | 1.82 |
| dense-fp16 / packed (u8 rows) | 1.05 |
| packed / slots (fixed slots) | 1.57 |
| merge / slots (R0 -> R3 per call) | 2.99 |
| dense-fp16 memory share | 87% |
| dense-fp16 fusion penalty ns (> 0: loads and ALU do not overlap) | 95.8 |
| inline8: check 49.0 ns, random-row pass 3.3%, measured 50.9 ns | |
| inline16: check 95.1 ns, random-row pass 7.6%, measured 101.4 ns | |

## Working-set sweep (ns/call, one rep)

| rows | MB (fp32 pairs) | floor-alu | floor-mem | merge | dense-fp16 | dense-fp16-pf | packed | slots | gate8 | gate16 | inline8 | inline16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1,000 | 0.3 | 26.4 | 18.0 | 231.1 | 38.2 | 40.8 | 37.1 | 35.9 | 7.3 | 12.4 | 8.2 | 15.1 |
| 4,000 | 1.0 | 28.7 | 20.9 | 236.4 | 46.0 | 43.3 | 43.9 | 42.2 | 8.4 | 14.6 | 9.2 | 18.6 |
| 16,000 | 4.0 | 24.3 | 24.8 | 245.9 | 53.7 | 47.6 | 52.6 | 44.9 | 11.1 | 20.4 | 12.1 | 23.9 |
| 64,000 | 16.1 | 26.4 | 27.3 | 252.4 | 58.4 | 50.4 | 60.1 | 49.2 | 11.7 | 21.9 | 12.8 | 25.4 |
| 250,000 | 61.4 | 29.9 | 47.4 | 289.5 | 113.3 | 88.9 | 100.7 | 102.2 | 18.4 | 31.6 | 20.7 | 41.7 |
| 1,000,000 | 247.2 | 28.9 | 74.0 | 333.0 | 167.0 | 116.1 | 151.9 | 125.9 | 39.9 | 76.4 | 42.4 | 83.7 |
| 8,841,823 | 2,195.4 | 29.0 | 93.5 | 401.4 | 219.1 | 122.6 | 207.9 | 133.5 | 48.8 | 94.8 | 50.7 | 101.1 |

Random rows, 32 per batch as a neighbor list; floor-alu reads 16 L1-resident rows, floor-mem reads the rows
without arithmetic. GB/s counts row payload bytes (gate<K>: one 64 B line per call; inline<K>: + rows that pass).
