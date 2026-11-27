# Bug fixing: before vs after GRPO

before: see results/bugfix/  
after: see results/bugfix/

| split | instances | metric | before | after | delta [95% CI] |
|---|---|---|---|---|---|
| all | 136 | fix rate (pass@1) | 0.177 | 0.347 | +0.170 [+0.119, +0.223] |
| all | 136 | pass@n | 0.301 | 0.434 | +0.132 [+0.074, +0.191] |
| all | 136 | mean score | 0.233 | 0.395 | +0.162 [+0.113, +0.212] |
| all | 136 | map success | 0.227 | 0.396 | +0.169 [+0.118, +0.223] |
| test | 31 | fix rate (pass@1) | 0.214 | 0.512 | +0.298 [+0.161, +0.435] |
| test | 31 | pass@n | 0.387 | 0.516 | +0.129 [+0.032, +0.290] |
| test | 31 | mean score | 0.265 | 0.539 | +0.274 [+0.146, +0.406] |
| test | 31 | map success | 0.259 | 0.540 | +0.281 [+0.148, +0.419] |
| test_newbug | 42 | fix rate (pass@1) | 0.226 | 0.312 | +0.086 [+0.024, +0.164] |
| test_newbug | 42 | pass@n | 0.333 | 0.476 | +0.143 [+0.000, +0.215] |
| test_newbug | 42 | mean score | 0.267 | 0.350 | +0.083 [+0.018, +0.160] |
| test_newbug | 42 | map success | 0.266 | 0.350 | +0.085 [+0.019, +0.164] |
| test_newtask | 63 | fix rate (pass@1) | 0.127 | 0.290 | +0.163 [+0.093, +0.248] |
| test_newtask | 63 | pass@n | 0.238 | 0.365 | +0.127 [+0.048, +0.238] |
| test_newtask | 63 | mean score | 0.196 | 0.355 | +0.160 [+0.095, +0.235] |
| test_newtask | 63 | map success | 0.185 | 0.356 | +0.171 [+0.100, +0.251] |

| group | before | after |
|---|---|---|
| source=astar | 0.13 | 0.28 |
| source=lidar | 0.20 | 0.60 |
| source=potential_field | 0.31 | 0.49 |
| source=straight | 0.62 | 1.00 |
| source=straight_diff | 0.44 | 1.00 |
| n_bugs=1 | 0.23 | 0.51 |
| n_bugs=2 | 0.16 | 0.24 |
| n_bugs=3 | 0.07 | 0.15 |

before: outcomes {'wrong_answer': 731, 'timeout': 131, 'pass': 193, 'format_error': 32, 'no_submission': 1}, mean reply tokens 211

after: outcomes {'timeout': 127, 'wrong_answer': 574, 'pass': 378, 'format_error': 9}, mean reply tokens 198
before: instances where every sample scored the same: 49%
after: instances where every sample scored the same: 70%
