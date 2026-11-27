# Qwen3-4B bug-fixing (n=8)

| split | instances | replies | pass@1 | pass@8 | mean score | map success |
|---|---|---|---|---|---|---|
| all | 136 | 1088 | 0.077 [0.039, 0.124] | 0.132 [0.066, 0.184] | 0.117 [0.076, 0.162] | 0.106 [0.065, 0.152] |
| test | 31 | 248 | 0.089 [0.012, 0.194] | 0.161 [0.032, 0.290] | 0.147 [0.056, 0.264] | 0.132 [0.036, 0.250] |
| test_newbug | 42 | 336 | 0.045 [0.000, 0.107] | 0.095 [0.000, 0.190] | 0.085 [0.033, 0.152] | 0.081 [0.029, 0.149] |
| test_newtask | 63 | 504 | 0.093 [0.034, 0.167] | 0.143 [0.048, 0.206] | 0.122 [0.061, 0.193] | 0.110 [0.046, 0.183] |

Fix rate (pass@1) by group:

| group | value | fixed / replies |
|---|---|---|
| source=astar | 0.05 | 40/816 |
| source=lidar | 0.00 | 0/40 |
| source=potential_field | 0.20 | 42/208 |
| source=straight | 0.25 | 2/8 |
| source=straight_diff | 0.00 | 0/16 |
| n_bugs=1 | 0.14 | 70/512 |
| n_bugs=2 | 0.04 | 13/360 |
| n_bugs=3 | 0.00 | 1/216 |
| bug=arith_op | 0.10 | 29/280 |
| bug=atan2_args | 0.00 | 0/16 |
| bug=bool_op | 0.04 | 18/432 |
| bug=compare_op | 0.08 | 6/72 |
| bug=constant | 0.00 | 0/24 |
| bug=drop_update | 0.25 | 40/160 |
| bug=flip_sign | 0.00 | 0/152 |
| bug=index_swap | 0.02 | 4/248 |
| bug=min_max | 0.00 | 0/136 |

Outcomes: {'no_submission': 5, 'wrong_answer': 752, 'pass': 84, 'format_error': 132, 'timeout': 115}
Answer form: {'block': 5, 'edit(s)': 951, 'controller.py': 132}
Truncated: 9
