# Bug fixing: before vs after GRPO

before: see results/bugfix/  
after: see results/bugfix/

| split | instances | metric | before | after | delta [95% CI] |
|---|---|---|---|---|---|
| all | 136 | fix rate (pass@1) | 0.324 | 0.347 | +0.023 [-0.037, +0.082] |
| all | 136 | pass@n | 0.412 | 0.434 | +0.022 [-0.051, +0.088] |
| all | 136 | mean score | 0.382 | 0.395 | +0.014 [-0.037, +0.065] |
| all | 136 | map success | 0.384 | 0.396 | +0.012 [-0.041, +0.067] |
| test | 31 | fix rate (pass@1) | 0.371 | 0.512 | +0.141 [-0.004, +0.286] |
| test | 31 | pass@n | 0.452 | 0.516 | +0.065 [-0.032, +0.226] |
| test | 31 | mean score | 0.414 | 0.539 | +0.125 [+0.013, +0.245] |
| test | 31 | map success | 0.414 | 0.540 | +0.127 [+0.008, +0.253] |
| test_newbug | 42 | fix rate (pass@1) | 0.333 | 0.312 | -0.021 [-0.092, +0.048] |
| test_newbug | 42 | pass@n | 0.452 | 0.476 | +0.024 [-0.119, +0.119] |
| test_newbug | 42 | mean score | 0.376 | 0.350 | -0.026 [-0.091, +0.034] |
| test_newbug | 42 | map success | 0.379 | 0.350 | -0.029 [-0.094, +0.033] |
| test_newtask | 63 | fix rate (pass@1) | 0.296 | 0.290 | -0.006 [-0.095, +0.087] |
| test_newtask | 63 | pass@n | 0.365 | 0.365 | +0.000 [-0.127, +0.111] |
| test_newtask | 63 | mean score | 0.370 | 0.355 | -0.014 [-0.096, +0.068] |
| test_newtask | 63 | map success | 0.372 | 0.356 | -0.017 [-0.103, +0.069] |

| group | before | after |
|---|---|---|
| source=astar | 0.28 | 0.28 |
| source=lidar | 0.03 | 0.60 |
| source=potential_field | 0.47 | 0.49 |
| source=straight | 1.00 | 1.00 |
| source=straight_diff | 1.00 | 1.00 |
| n_bugs=1 | 0.47 | 0.51 |
| n_bugs=2 | 0.25 | 0.24 |
| n_bugs=3 | 0.10 | 0.15 |

before: outcomes {'timeout': 151, 'pass': 353, 'wrong_answer': 570, 'format_error': 14}, mean reply tokens 235

after: outcomes {'timeout': 127, 'wrong_answer': 574, 'pass': 378, 'format_error': 9}, mean reply tokens 198
before: instances where every sample scored the same: 65%
after: instances where every sample scored the same: 70%
