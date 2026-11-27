# Qwen3-4B bug-fixing (n=8)

| split | instances | replies | pass@1 | pass@8 | mean score | map success |
|---|---|---|---|---|---|---|
| all | 136 | 1088 | 0.177 [0.128, 0.233] | 0.301 [0.206, 0.353] | 0.233 [0.182, 0.289] | 0.227 [0.175, 0.283] |
| test | 31 | 248 | 0.214 [0.105, 0.347] | 0.387 [0.194, 0.548] | 0.265 [0.164, 0.392] | 0.259 [0.154, 0.391] |
| test_newbug | 42 | 336 | 0.226 [0.119, 0.339] | 0.333 [0.190, 0.476] | 0.267 [0.158, 0.379] | 0.266 [0.155, 0.381] |
| test_newtask | 63 | 504 | 0.127 [0.062, 0.204] | 0.238 [0.111, 0.333] | 0.196 [0.128, 0.274] | 0.185 [0.114, 0.266] |

Fix rate (pass@1) by group:

| group | value | fixed / replies |
|---|---|---|
| source=astar | 0.13 | 109/816 |
| source=lidar | 0.20 | 8/40 |
| source=potential_field | 0.31 | 64/208 |
| source=straight | 0.62 | 5/8 |
| source=straight_diff | 0.44 | 7/16 |
| n_bugs=1 | 0.23 | 120/512 |
| n_bugs=2 | 0.16 | 58/360 |
| n_bugs=3 | 0.07 | 15/216 |
| bug=arith_op | 0.19 | 52/280 |
| bug=atan2_args | 0.00 | 0/16 |
| bug=bool_op | 0.16 | 67/432 |
| bug=compare_op | 0.01 | 1/72 |
| bug=constant | 0.00 | 0/24 |
| bug=drop_update | 0.17 | 27/160 |
| bug=flip_sign | 0.07 | 10/152 |
| bug=index_swap | 0.26 | 65/248 |
| bug=min_max | 0.15 | 20/136 |

Outcomes: {'wrong_answer': 731, 'pass': 193, 'no_submission': 1, 'format_error': 32, 'timeout': 131}
Answer form: {'edit(s)': 1058, 'block': 1, 'controller.py': 29}
Truncated: 3
