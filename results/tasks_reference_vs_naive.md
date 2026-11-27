# Tasks: reference vs naive (20 test maps each; reached / mean score)

| task | level | role | drive | reference | naive straight | naive potential field |
|---|---|---|---|---|---|---|
| t01_open | 1 | train | holonomic | 20/20 / 1.00 | 20/20 / 1.00 | 20/20 / 1.00 |
| t02_side_obstacles | 1 | train | holonomic | 20/20 / 1.00 | 20/20 / 1.00 | 20/20 / 1.00 |
| t03_small_blocker | 2 | heldout | holonomic | 20/20 / 1.00 | 0/20 / 0.04 | 20/20 / 0.99 |
| t04_blocker | 2 | train | holonomic | 20/20 / 0.99 | 0/20 / 0.03 | 19/20 / 0.93 |
| t05_sparse | 2 | train | holonomic | 20/20 / 1.00 | 13/20 / 0.67 | 19/20 / 0.95 |
| t06_dense | 3 | train | holonomic | 20/20 / 0.98 | 4/20 / 0.23 | 13/20 / 0.67 |
| t07_wide_gap | 3 | train | holonomic | 20/20 / 0.98 | 1/20 / 0.08 | 8/20 / 0.44 |
| t08_narrow_gap | 3 | train | holonomic | 20/20 / 0.97 | 0/20 / 0.04 | 1/20 / 0.12 |
| t09_u_trap | 4 | train | holonomic | 20/20 / 0.97 | 0/20 / 0.06 | 0/20 / 0.12 |
| t10_double_wall | 4 | heldout | holonomic | 20/20 / 0.97 | 0/20 / 0.03 | 0/20 / 0.07 |
| t11_limited_sparse | 3 | train | holonomic | 20/20 / 0.99 | 13/20 / 0.67 | 19/20 / 0.95 |
| t12_limited_dense | 4 | train | holonomic | 20/20 / 0.97 | 4/20 / 0.23 | 13/20 / 0.67 |
| t13_limited_u_trap | 5 | train | holonomic | 20/20 / 0.92 | 0/20 / 0.06 | 0/20 / 0.12 |
| t14_low_accel | 4 | heldout | holonomic | 20/20 / 0.92 | 4/20 / 0.23 | 10/20 / 0.51 |
| t15_tight_time | 3 | train | holonomic | 20/20 / 1.00 | 13/20 / 0.67 | 19/20 / 0.95 |
| t16_diff_open | 2 | train | diff | 20/20 / 0.99 | 20/20 / 1.00 | - |
| t17_diff_dense | 4 | heldout | diff | 20/20 / 0.97 | 5/20 / 0.28 | - |
| t18_diff_u_trap | 5 | train | diff | 20/20 / 0.96 | 0/20 / 0.06 | - |
