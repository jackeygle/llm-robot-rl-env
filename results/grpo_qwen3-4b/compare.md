# Before vs after GRPO

before: see results/  
after: see results/

| subset | metric | before | after | delta [95% CI] |
|---|---|---|---|---|
| all | pass@1 | 0.056 | 0.153 | +0.097 [+0.000, +0.215] |
| all | pass@8 | 0.111 | 0.167 | +0.056 [+0.000, +0.167] |
| all | mean score | 0.132 | 0.332 | +0.199 [+0.102, +0.308] |
| train | pass@1 | 0.071 | 0.196 | +0.125 [+0.000, +0.286] |
| train | pass@8 | 0.143 | 0.214 | +0.071 [+0.000, +0.214] |
| train | mean score | 0.147 | 0.392 | +0.245 [+0.127, +0.376] |
| heldout | pass@1 | 0.000 | 0.000 | +0.000 [+0.000, +0.000] |
| heldout | pass@8 | 0.000 | 0.000 | +0.000 [+0.000, +0.000] |
| heldout | mean score | 0.081 | 0.119 | +0.039 [-0.031, +0.121] |

| task | role | level | pass@1 before | pass@1 after | score before | score after |
|---|---|---|---|---|---|---|
| t01_open | train | 1 | 0.50 | 1.00 | 0.50 | 1.00 |
| t02_side_obstacles | train | 1 | 0.50 | 1.00 | 0.50 | 1.00 |
| t03_small_blocker | heldout | 2 | 0.00 | 0.00 | 0.04 | 0.13 |
| t04_blocker | train | 2 | 0.00 | 0.00 | 0.03 | 0.51 |
| t05_sparse | train | 2 | 0.00 | 0.00 | 0.30 | 0.51 |
| t06_dense | train | 3 | 0.00 | 0.00 | 0.17 | 0.27 |
| t07_wide_gap | train | 3 | 0.00 | 0.00 | 0.03 | 0.04 |
| t08_narrow_gap | train | 3 | 0.00 | 0.00 | 0.02 | 0.03 |
| t09_u_trap | train | 4 | 0.00 | 0.00 | 0.02 | 0.04 |
| t10_double_wall | heldout | 4 | 0.00 | 0.00 | 0.02 | 0.03 |
| t11_limited_sparse | train | 3 | 0.00 | 0.00 | 0.13 | 0.51 |
| t12_limited_dense | train | 4 | 0.00 | 0.00 | 0.14 | 0.27 |
| t13_limited_u_trap | train | 5 | 0.00 | 0.00 | 0.01 | 0.04 |
| t14_low_accel | heldout | 4 | 0.00 | 0.00 | 0.17 | 0.27 |
| t15_tight_time | train | 3 | 0.00 | 0.00 | 0.15 | 0.51 |
| t16_diff_open | train | 2 | 0.00 | 0.75 | 0.05 | 0.72 |
| t17_diff_dense | heldout | 4 | 0.00 | 0.00 | 0.10 | 0.06 |
| t18_diff_u_trap | train | 5 | 0.00 | 0.00 | 0.02 | 0.04 |

| outcome | before | after |
|---|---|---|
| format_error | 2 | 0 |
| no_submission | 13 | 2 |
| pass | 8 | 22 |
| wrong_answer | 121 | 120 |
