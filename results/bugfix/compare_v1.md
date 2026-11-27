# Bug fixing: before vs after GRPO

before: see results/bugfix/  
after: see results/bugfix/

| split | instances | metric | before | after | delta [95% CI] |
|---|---|---|---|---|---|
| all | 136 | fix rate (pass@1) | 0.177 | 0.324 | +0.147 [+0.092, +0.205] |
| all | 136 | pass@n | 0.301 | 0.412 | +0.110 [+0.044, +0.184] |
| all | 136 | mean score | 0.233 | 0.382 | +0.148 [+0.100, +0.199] |
| all | 136 | map success | 0.227 | 0.384 | +0.157 [+0.106, +0.210] |
| test | 31 | fix rate (pass@1) | 0.214 | 0.371 | +0.157 [+0.040, +0.286] |
| test | 31 | pass@n | 0.387 | 0.452 | +0.065 [-0.097, +0.226] |
| test | 31 | mean score | 0.265 | 0.414 | +0.149 [+0.053, +0.248] |
| test | 31 | map success | 0.259 | 0.414 | +0.155 [+0.057, +0.256] |
| test_newbug | 42 | fix rate (pass@1) | 0.226 | 0.333 | +0.107 [+0.030, +0.193] |
| test_newbug | 42 | pass@n | 0.333 | 0.452 | +0.119 [+0.000, +0.238] |
| test_newbug | 42 | mean score | 0.267 | 0.376 | +0.109 [+0.036, +0.192] |
| test_newbug | 42 | map success | 0.266 | 0.379 | +0.113 [+0.037, +0.200] |
| test_newtask | 63 | fix rate (pass@1) | 0.127 | 0.296 | +0.169 [+0.081, +0.260] |
| test_newtask | 63 | pass@n | 0.238 | 0.365 | +0.127 [+0.032, +0.270] |
| test_newtask | 63 | mean score | 0.196 | 0.370 | +0.174 [+0.093, +0.260] |
| test_newtask | 63 | map success | 0.185 | 0.372 | +0.187 [+0.101, +0.279] |

| group | before | after |
|---|---|---|
| source=astar | 0.13 | 0.28 |
| source=lidar | 0.20 | 0.03 |
| source=potential_field | 0.31 | 0.47 |
| source=straight | 0.62 | 1.00 |
| source=straight_diff | 0.44 | 1.00 |
| n_bugs=1 | 0.23 | 0.47 |
| n_bugs=2 | 0.16 | 0.25 |
| n_bugs=3 | 0.07 | 0.10 |

before: outcomes {'wrong_answer': 731, 'timeout': 131, 'pass': 193, 'format_error': 32, 'no_submission': 1}, mean reply tokens 211

after: outcomes {'timeout': 151, 'pass': 353, 'wrong_answer': 570, 'format_error': 14}, mean reply tokens 235
before: instances where every sample scored the same: 49%
after: instances where every sample scored the same: 65%
