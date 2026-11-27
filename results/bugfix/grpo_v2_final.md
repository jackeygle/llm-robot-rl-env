# Qwen3-8B + LoRA bug-fixing (n=8)

| split | instances | replies | pass@1 | pass@8 | mean score | map success |
|---|---|---|---|---|---|---|
| all | 136 | 1088 | 0.347 [0.268, 0.419] | 0.434 [0.331, 0.493] | 0.395 [0.323, 0.460] | 0.396 [0.320, 0.462] |
| test | 31 | 248 | 0.512 [0.347, 0.702] | 0.516 [0.355, 0.710] | 0.539 [0.379, 0.705] | 0.540 [0.371, 0.714] |
| test_newbug | 42 | 336 | 0.312 [0.193, 0.444] | 0.476 [0.286, 0.571] | 0.350 [0.233, 0.475] | 0.350 [0.230, 0.477] |
| test_newtask | 63 | 504 | 0.290 [0.185, 0.395] | 0.365 [0.238, 0.476] | 0.355 [0.255, 0.458] | 0.356 [0.251, 0.462] |

Fix rate (pass@1) by group:

| group | value | fixed / replies |
|---|---|---|
| source=astar | 0.28 | 228/816 |
| source=lidar | 0.60 | 24/40 |
| source=potential_field | 0.49 | 102/208 |
| source=straight | 1.00 | 8/8 |
| source=straight_diff | 1.00 | 16/16 |
| n_bugs=1 | 0.51 | 259/512 |
| n_bugs=2 | 0.24 | 87/360 |
| n_bugs=3 | 0.15 | 32/216 |
| bug=arith_op | 0.40 | 112/280 |
| bug=atan2_args | 0.50 | 8/16 |
| bug=bool_op | 0.25 | 107/432 |
| bug=compare_op | 0.11 | 8/72 |
| bug=constant | 0.00 | 0/24 |
| bug=drop_update | 0.27 | 43/160 |
| bug=flip_sign | 0.36 | 55/152 |
| bug=index_swap | 0.37 | 92/248 |
| bug=min_max | 0.34 | 46/136 |

Outcomes: {'pass': 378, 'wrong_answer': 574, 'timeout': 127, 'format_error': 9}
Answer form: {'edit(s)': 1079, 'controller.py': 9}
Truncated: 2
