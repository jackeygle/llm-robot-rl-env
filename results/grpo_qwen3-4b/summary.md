# Qwen3-4B + LoRA (n=8, T=0.7)

| subset | tasks | completions | pass@1 | pass@8 | mean score |
|---|---|---|---|---|---|
| all | 18 | 144 | 0.153 [0.000, 0.319] | 0.167 [0.000, 0.333] | 0.332 [0.201, 0.483] |
| train | 14 | 112 | 0.196 [0.000, 0.411] | 0.214 [0.000, 0.429] | 0.392 [0.223, 0.573] |
| heldout | 4 | 32 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.119 [0.032, 0.225] |

95% intervals: two-level bootstrap over tasks and samples. Environment errors are excluded (count: 0).

## Outcome categories (all completions)

| pass | wrong_answer | timeout | no_submission | format_error | env_error |
|---|---|---|---|---|---|
| 22 | 120 | 0 | 2 | 0 | 0 |

## Per task

| task | role | level | pass@1 | pass@8 | mean score | passed/n |
|---|---|---|---|---|---|---|
| t01_open | train | 1 | 1.00 | 1.00 | 1.00 | 8/8 |
| t02_side_obstacles | train | 1 | 1.00 | 1.00 | 1.00 | 8/8 |
| t03_small_blocker | heldout | 2 | 0.00 | 0.00 | 0.13 | 0/8 |
| t04_blocker | train | 2 | 0.00 | 0.00 | 0.51 | 0/8 |
| t05_sparse | train | 2 | 0.00 | 0.00 | 0.51 | 0/8 |
| t06_dense | train | 3 | 0.00 | 0.00 | 0.27 | 0/8 |
| t07_wide_gap | train | 3 | 0.00 | 0.00 | 0.04 | 0/8 |
| t08_narrow_gap | train | 3 | 0.00 | 0.00 | 0.03 | 0/8 |
| t09_u_trap | train | 4 | 0.00 | 0.00 | 0.04 | 0/8 |
| t10_double_wall | heldout | 4 | 0.00 | 0.00 | 0.03 | 0/8 |
| t11_limited_sparse | train | 3 | 0.00 | 0.00 | 0.51 | 0/8 |
| t12_limited_dense | train | 4 | 0.00 | 0.00 | 0.27 | 0/8 |
| t13_limited_u_trap | train | 5 | 0.00 | 0.00 | 0.04 | 0/8 |
| t14_low_accel | heldout | 4 | 0.00 | 0.00 | 0.27 | 0/8 |
| t15_tight_time | train | 3 | 0.00 | 0.00 | 0.51 | 0/8 |
| t16_diff_open | train | 2 | 0.75 | 1.00 | 0.72 | 6/8 |
| t17_diff_dense | heldout | 4 | 0.00 | 0.00 | 0.06 | 0/8 |
| t18_diff_u_trap | train | 5 | 0.00 | 0.00 | 0.04 | 0/8 |
