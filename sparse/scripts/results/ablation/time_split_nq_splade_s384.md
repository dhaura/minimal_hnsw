# Time split per rung, nq_splade (time_split_nq_splade_M32_efc1600_a0.85_61256402.log, time_split_nq_splade_M32_efc200_a0.85_61256402.log)

## Recall 0.95, efC 200, replay on 64 threads

| rung | ef | recall | QPS | us/query | distance | pruning check | traversal | ns/call | replay ok |
|---|---|---|---|---|---|---|---|---|---|
| R0 merge | 63 | 0.9521 | 54,005 | 1165 | 1098 (94%) | 0 | 67 (6%) | 538 | yes |
| R1 dense-fp16 | 63 | 0.9521 | 61,390 | 1038 | 970 (93%) | 0 | 68 (7%) | 475 | yes |
| R2 packed | 63 | 0.9518 | 84,278 | 738 | 672 (91%) | 0 | 66 (9%) | 329 | yes |
| R3 slots | 63 | 0.9518 | 110,613 | 572 | 505 (88%) | 0 | 67 (12%) | 247 | yes |
| R4 inline16 | 70 | 0.9505 | 131,697 | 484 | 348 (72%) | 50 | 86 (18%) | 222 | yes |

## Recall 0.95, efC 200, replay on 1 thread

| rung | ef | recall | QPS | us/query | distance | pruning check | traversal | ns/call | replay ok |
|---|---|---|---|---|---|---|---|---|---|
| R0 merge | 63 | 0.9521 | 54,005 | 900 | 854 (95%) | 0 | 46 (5%) | 417 | yes |
| R1 dense-fp16 | 63 | 0.9521 | 61,390 | 329 | 283 (86%) | 0 | 46 (14%) | 138 | yes |
| R2 packed | 63 | 0.9518 | 84,278 | 284 | 238 (84%) | 0 | 46 (16%) | 116 | yes |
| R3 slots | 63 | 0.9518 | 110,613 | 252 | 205 (81%) | 0 | 47 (19%) | 100 | yes |
| R4 inline16 | 70 | 0.9505 | 131,697 | 259 | 152 (59%) | 51 | 56 (22%) | 96 | yes |

## Recall 0.98, efC 200, replay on 64 threads

| rung | ef | recall | QPS | us/query | distance | pruning check | traversal | ns/call | replay ok |
|---|---|---|---|---|---|---|---|---|---|
| R0 merge | 266 | 0.9801 | 16,140 | 3971 | 3716 (94%) | 0 | 255 (6%) | 538 | yes |
| R1 dense-fp16 | 266 | 0.9801 | 18,538 | 3463 | 3215 (93%) | 0 | 248 (7%) | 466 | yes |
| R2 packed | 266 | 0.9801 | 24,469 | 2617 | 2368 (90%) | 0 | 249 (10%) | 343 | yes |
| R3 slots | 266 | 0.9801 | 31,411 | 2042 | 1800 (88%) | 0 | 242 (12%) | 261 | yes |
| R4 inline16 | 351 | 0.9790 | 34,974 | 1847 | 1263 (68%) | 199 | 385 (21%) | 234 | yes |

## Recall 0.98, efC 200, replay on 1 thread

| rung | ef | recall | QPS | us/query | distance | pruning check | traversal | ns/call | replay ok |
|---|---|---|---|---|---|---|---|---|---|
| R0 merge | 266 | 0.9801 | 16,140 | 2971 | 2799 (94%) | 0 | 172 (6%) | 406 | yes |
| R1 dense-fp16 | 266 | 0.9801 | 18,538 | 1042 | 865 (83%) | 0 | 177 (17%) | 126 | yes |
| R2 packed | 266 | 0.9801 | 24,469 | 915 | 738 (81%) | 0 | 177 (19%) | 107 | yes |
| R3 slots | 266 | 0.9801 | 31,411 | 804 | 628 (78%) | 0 | 176 (22%) | 91 | yes |
| R4 inline16 | 351 | 0.9790 | 34,974 | 872 | 452 (52%) | 171 | 249 (29%) | 84 | yes |

## Recall 0.99, efC 1600, replay on 64 threads

| rung | ef | recall | QPS | us/query | distance | pruning check | traversal | ns/call | replay ok |
|---|---|---|---|---|---|---|---|---|---|
| R0 merge | 191 | 0.9899 | 15,530 | 4086 | 3872 (95%) | 0 | 214 (5%) | 538 | yes |
| R1 dense-fp16 | 190 | 0.9899 | 16,878 | 3796 | 3581 (94%) | 0 | 214 (6%) | 500 | yes |
| R2 packed | 191 | 0.9899 | 22,292 | 2857 | 2646 (93%) | 0 | 212 (7%) | 368 | yes |
| R3 slots | 191 | 0.9899 | 28,729 | 2227 | 2014 (90%) | 0 | 213 (10%) | 280 | yes |
| R4 inline16 | 326 | 0.9900 | 26,179 | 2465 | 1736 (70%) | 296 | 433 (18%) | 257 | yes |

## Recall 0.99, efC 1600, replay on 1 thread

| rung | ef | recall | QPS | us/query | distance | pruning check | traversal | ns/call | replay ok |
|---|---|---|---|---|---|---|---|---|---|
| R0 merge | 191 | 0.9899 | 15,530 | 3073 | 2930 (95%) | 0 | 143 (5%) | 406 | yes |
| R1 dense-fp16 | 190 | 0.9899 | 16,878 | 1084 | 940 (87%) | 0 | 144 (13%) | 131 | yes |
| R2 packed | 191 | 0.9899 | 22,292 | 919 | 774 (84%) | 0 | 145 (16%) | 107 | yes |
| R3 slots | 191 | 0.9899 | 28,729 | 807 | 664 (82%) | 0 | 144 (18%) | 92 | yes |
| R4 inline16 | 326 | 0.9900 | 26,179 | 1070 | 561 (52%) | 238 | 271 (25%) | 83 | yes |

us/query = thread-microseconds per query (wall time x threads / queries); distance = full - replay of the
recorded distances; pruning check = replay - replay of distances and pruning decisions; traversal =
the rest (heaps, visited set, graph reads, query scatter). ns/call = kernel time per traversal distance
call. Recall and QPS: the measured batch@64 pass. replay ok = both replays reproduced the recorded path
exactly.
