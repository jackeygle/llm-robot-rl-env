# Qwen3-4B bug-fixing (n=8)

| split | instances | replies | pass@1 | pass@8 | mean score | map success |
|---|---|---|---|---|---|---|
| all | 136 | 1088 | 0.043 [0.017, 0.074] | 0.074 [0.029, 0.110] | 0.092 [0.061, 0.126] | 0.084 [0.052, 0.119] |
| test | 31 | 248 | 0.077 [0.000, 0.181] | 0.097 [0.000, 0.194] | 0.132 [0.049, 0.241] | 0.119 [0.032, 0.228] |
| test_newbug | 42 | 336 | 0.045 [0.003, 0.104] | 0.095 [0.024, 0.190] | 0.084 [0.035, 0.149] | 0.081 [0.032, 0.148] |
| test_newtask | 63 | 504 | 0.026 [0.000, 0.068] | 0.048 [0.000, 0.095] | 0.078 [0.041, 0.127] | 0.069 [0.031, 0.120] |

Fix rate (pass@1) by group:

| group | value | fixed / replies |
|---|---|---|
| source=astar | 0.04 | 34/816 |
| source=lidar | 0.00 | 0/40 |
| source=potential_field | 0.02 | 5/208 |
| source=straight | 1.00 | 8/8 |
| source=straight_diff | 0.00 | 0/16 |
| n_bugs=1 | 0.06 | 31/512 |
| n_bugs=2 | 0.04 | 16/360 |
| n_bugs=3 | 0.00 | 0/216 |
| bug=arith_op | 0.04 | 11/280 |
| bug=atan2_args | 0.00 | 0/16 |
| bug=bool_op | 0.01 | 4/432 |
| bug=compare_op | 0.00 | 0/72 |
| bug=constant | 0.00 | 0/24 |
| bug=drop_update | 0.12 | 20/160 |
| bug=flip_sign | 0.00 | 0/152 |
| bug=index_swap | 0.06 | 15/248 |
| bug=min_max | 0.02 | 3/136 |

Outcomes: {'pass': 47, 'wrong_answer': 803, 'format_error': 92, 'timeout': 145, 'no_submission': 1}
Answer form: {'edit(s)': 1055, 'controller.py': 32, 'block': 1}
Truncated: 1
