# Qwen3-8B + LoRA bug-fixing (n=8)

| split | instances | replies | pass@1 | pass@8 | mean score | map success |
|---|---|---|---|---|---|---|
| all | 136 | 1088 | 0.324 [0.254, 0.397] | 0.412 [0.316, 0.478] | 0.382 [0.313, 0.452] | 0.384 [0.315, 0.457] |
| test | 31 | 248 | 0.371 [0.218, 0.536] | 0.452 [0.258, 0.613] | 0.414 [0.271, 0.572] | 0.414 [0.267, 0.571] |
| test_newbug | 42 | 336 | 0.333 [0.214, 0.464] | 0.452 [0.286, 0.571] | 0.376 [0.259, 0.497] | 0.379 [0.260, 0.506] |
| test_newtask | 63 | 504 | 0.296 [0.198, 0.403] | 0.365 [0.238, 0.476] | 0.370 [0.278, 0.464] | 0.372 [0.278, 0.468] |

Fix rate (pass@1) by group:

| group | value | fixed / replies |
|---|---|---|
| source=astar | 0.28 | 231/816 |
| source=lidar | 0.03 | 1/40 |
| source=potential_field | 0.47 | 97/208 |
| source=straight | 1.00 | 8/8 |
| source=straight_diff | 1.00 | 16/16 |
| n_bugs=1 | 0.47 | 242/512 |
| n_bugs=2 | 0.25 | 89/360 |
| n_bugs=3 | 0.10 | 22/216 |
| bug=arith_op | 0.29 | 82/280 |
| bug=atan2_args | 0.38 | 6/16 |
| bug=bool_op | 0.30 | 130/432 |
| bug=compare_op | 0.29 | 21/72 |
| bug=constant | 0.00 | 0/24 |
| bug=drop_update | 0.16 | 25/160 |
| bug=flip_sign | 0.27 | 41/152 |
| bug=index_swap | 0.34 | 85/248 |
| bug=min_max | 0.37 | 50/136 |

Outcomes: {'pass': 353, 'wrong_answer': 570, 'format_error': 14, 'timeout': 151}
Answer form: {'edit(s)': 1074, 'controller.py': 14}
Truncated: 2
