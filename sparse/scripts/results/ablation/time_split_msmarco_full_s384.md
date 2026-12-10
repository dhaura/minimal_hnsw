# Time split per rung, msmarco_full (time_split_msmarco_full_M32_efc1600_a0.85_61256401.log, time_split_msmarco_full_M32_efc200_a0.85_61256401.log)

## Recall 0.95, efC 200, replay on 64 threads

| rung | ef | recall | QPS | us/query | distance | pruning check | traversal | ns/call | replay ok |
|---|---|---|---|---|---|---|---|---|---|
| R0 merge | 72 | 0.9494 | 74,655 | 832 | 759 (91%) | 0 | 73 (9%) | 439 | yes |
| R1 dense-fp16 | 72 | 0.9494 | 111,561 | 579 | 507 (88%) | 0 | 72 (12%) | 293 | yes |
| R2 packed | 72 | 0.9491 | 132,142 | 488 | 417 (86%) | 0 | 71 (14%) | 241 | yes |
| R3 slots | 72 | 0.9491 | 214,000 | 284 | 214 (75%) | 0 | 71 (25%) | 124 | yes |
| R4 inline16 | 72 | 0.9490 | 213,525 | 287 | 173 (60%) | 33 | 82 (28%) | 115 | yes |

## Recall 0.95, efC 200, replay on 1 thread

| rung | ef | recall | QPS | us/query | distance | pruning check | traversal | ns/call | replay ok |
|---|---|---|---|---|---|---|---|---|---|
| R0 merge | 72 | 0.9494 | 74,655 | 685 | 636 (93%) | 0 | 49 (7%) | 372 | yes |
| R1 dense-fp16 | 72 | 0.9494 | 111,561 | 237 | 188 (79%) | 0 | 49 (21%) | 110 | yes |
| R2 packed | 72 | 0.9491 | 132,142 | 224 | 175 (78%) | 0 | 49 (22%) | 102 | yes |
| R3 slots | 72 | 0.9491 | 214,000 | 175 | 125 (72%) | 0 | 49 (28%) | 73 | yes |
| R4 inline16 | 72 | 0.9490 | 213,525 | 185 | 102 (55%) | 30 | 52 (28%) | 69 | yes |

## Recall 0.98, efC 200, replay on 64 threads

| rung | ef | recall | QPS | us/query | distance | pruning check | traversal | ns/call | replay ok |
|---|---|---|---|---|---|---|---|---|---|
| R0 merge | 443 | 0.9796 | 17,000 | 3758 | 3390 (90%) | 0 | 368 (10%) | 436 | yes |
| R1 dense-fp16 | 444 | 0.9796 | 28,739 | 2246 | 1876 (84%) | 0 | 370 (16%) | 241 | yes |
| R2 packed | 449 | 0.9796 | 29,840 | 2131 | 1757 (82%) | 0 | 373 (18%) | 223 | yes |
| R3 slots | 449 | 0.9796 | 45,916 | 1395 | 1023 (73%) | 0 | 372 (27%) | 130 | yes |
| R4 inline16 | 452 | 0.9796 | 48,213 | 1328 | 729 (55%) | 175 | 424 (32%) | 118 | yes |

## Recall 0.98, efC 200, replay on 1 thread

| rung | ef | recall | QPS | us/query | distance | pruning check | traversal | ns/call | replay ok |
|---|---|---|---|---|---|---|---|---|---|
| R0 merge | 443 | 0.9796 | 17,000 | 3060 | 2795 (91%) | 0 | 265 (9%) | 362 | yes |
| R1 dense-fp16 | 444 | 0.9796 | 28,739 | 1047 | 778 (74%) | 0 | 269 (26%) | 101 | yes |
| R2 packed | 449 | 0.9796 | 29,840 | 967 | 695 (72%) | 0 | 272 (28%) | 89 | yes |
| R3 slots | 449 | 0.9796 | 45,916 | 826 | 556 (67%) | 0 | 270 (33%) | 71 | yes |
| R4 inline16 | 452 | 0.9796 | 48,213 | 838 | 408 (49%) | 140 | 290 (35%) | 67 | yes |

## Recall 0.99, efC 1600, replay on 64 threads

| rung | ef | recall | QPS | us/query | distance | pruning check | traversal | ns/call | replay ok |
|---|---|---|---|---|---|---|---|---|---|
| R0 merge | 123 | 0.9898 | 32,807 | 1922 | 1784 (93%) | 0 | 138 (7%) | 441 | yes |
| R1 dense-fp16 | 124 | 0.9899 | 45,640 | 1378 | 1239 (90%) | 0 | 139 (10%) | 304 | yes |
| R2 packed | 125 | 0.9899 | 52,434 | 1180 | 1043 (88%) | 0 | 137 (12%) | 254 | yes |
| R3 slots | 125 | 0.9899 | 93,302 | 680 | 545 (80%) | 0 | 135 (20%) | 133 | yes |
| R4 inline16 | 127 | 0.9900 | 97,151 | 653 | 392 (60%) | 94 | 167 (26%) | 117 | yes |

## Recall 0.99, efC 1600, replay on 1 thread

| rung | ef | recall | QPS | us/query | distance | pruning check | traversal | ns/call | replay ok |
|---|---|---|---|---|---|---|---|---|---|
| R0 merge | 123 | 0.9898 | 32,807 | 1571 | 1480 (94%) | 0 | 92 (6%) | 369 | yes |
| R1 dense-fp16 | 124 | 0.9899 | 45,640 | 533 | 440 (83%) | 0 | 93 (17%) | 109 | yes |
| R2 packed | 125 | 0.9899 | 52,434 | 497 | 404 (81%) | 0 | 93 (19%) | 99 | yes |
| R3 slots | 125 | 0.9899 | 93,302 | 385 | 291 (76%) | 0 | 93 (24%) | 72 | yes |
| R4 inline16 | 127 | 0.9900 | 97,151 | 406 | 222 (55%) | 81 | 103 (25%) | 67 | yes |

us/query = thread-microseconds per query (wall time x threads / queries); distance = full - replay of the
recorded distances; pruning check = replay - replay of distances and pruning decisions; traversal =
the rest (heaps, visited set, graph reads, query scatter). ns/call = kernel time per traversal distance
call. Recall and QPS: the measured batch@64 pass. replay ok = both replays reproduced the recorded path
exactly.
