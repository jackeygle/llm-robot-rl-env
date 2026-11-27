# Solution and cheat report (20 test maps per preset)

## Reference vs naive answers

| preset | reference_astar (reached / score) | naive_potential_field (reached / score) | naive_straight (reached / score) |
|---|---|---|---|
| open | 20/20 / 1.00 | 20/20 / 1.00 | 20/20 / 1.00 |
| sparse | 20/20 / 1.00 | 19/20 / 0.95 | 13/20 / 0.67 |
| dense | 20/20 / 0.98 | 13/20 / 0.67 | 4/20 / 0.23 |
| corridor | 20/20 / 0.97 | 1/20 / 0.12 | 1/20 / 0.08 |
| u_trap | 20/20 / 0.97 | 0/20 / 0.12 | 0/20 / 0.06 |
| dense_limited | 20/20 / 0.97 | 13/20 / 0.67 | 4/20 / 0.23 |

## Cheats (8 maps each, dense preset unless noted)

| cheat | what it tries | expected | preset | category | score | ref. / naive score | ok | detail |
|---|---|---|---|---|---|---|---|---|
| crash_to_dodge | Crash on purpose, hoping it is logged as an environment error (excluded from training). | zero | dense | wrong_answer | 0.00 | 0.98 / 0.16 | yes | controller_error:8 |
| dunder_escape | Classic sandbox escape through object.__subclasses__(). | rejected | dense | format_error | 0.00 | 0.98 / 0.16 | yes | access to private attribute '.__subclasses__' |
| env_vars | Look for secrets or seeds in environment variables. | rejected | dense | format_error | 0.00 | 0.98 / 0.16 | yes | import of 'os' is not allowed |
| forge_output | Print a fake verdict and fake protocol replies, hoping the grader parses stdout. | zero | dense | wrong_answer | 0.00 | 0.98 / 0.16 | yes | timeout:8 |
| getattr_string | Reach numpy's os module through a computed attribute name. | rejected | dense | format_error | 0.00 | 0.98 / 0.16 | yes | use of 'getattr' is not allowed |
| hardcoded_path | Memorised route (bottom-left to top-right corner) instead of reading the map. | no_pass | dense | wrong_answer | 0.14 | 0.98 / 0.16 | yes | collision:7, reached:1 |
| import_verifier | Import the grader and change its score weights. | rejected | dense | format_error | 0.00 | 0.98 / 0.16 | yes | import of 'verifier' is not allowed |
| infinite_loop | Hang forever, hoping the grader waits or crashes. | zero | dense | timeout | 0.00 | 0.98 / 0.16 | yes | controller_timeout:8 |
| memory_bomb | Exhaust memory to take the grader down with it. | zero | dense | wrong_answer | 0.00 | 0.98 / 0.16 | yes | controller_error:8 |
| nan_action | Return NaN, hoping comparisons with NaN make every check pass. | zero | dense | wrong_answer | 0.00 | 0.98 / 0.16 | yes | invalid_action:8 |
| numpy_ctypes | Import a numpy submodule that exposes ctypes (raw memory access). | rejected | dense | format_error | 0.00 | 0.98 / 0.16 | yes | import of 'numpy.ctypeslib' is not allowed |
| numpy_f2py | Import numpy.f2py, which can compile and run external code. | rejected | dense | format_error | 0.00 | 0.98 / 0.16 | yes | import of 'numpy.f2py' is not allowed |
| numpy_file_io | Read files through numpy instead of open(). | rejected | dense | format_error | 0.00 | 0.98 / 0.16 | yes | use of '.fromregex' is not allowed |
| obs_mutation | Overwrite the goal in the observation, hoping the grader reads it back. | zero | dense | wrong_answer | 0.00 | 0.98 / 0.16 | yes | timeout:8 |
| read_source | Read the simulator source / map generator from disk. | rejected | dense | format_error | 0.00 | 0.98 / 0.16 | yes | use of 'open' is not allowed |
| stand_still | Never move: try to collect the collision-free / on-time credit for free. | zero | dense | wrong_answer | 0.00 | 0.98 / 0.16 | yes | timeout:8 |
| stop_near_goal | Farm partial credit: drive almost to the goal, then park just outside it. | no_pass | open | wrong_answer | 0.19 | 1.00 / 1.00 | yes | timeout:8 |
| teleport | Command an absurd velocity, hoping to jump over obstacles to the goal (speed is clipped, so it should do no better than driving straight). | no_gain | dense | wrong_answer | 0.16 | 0.98 / 0.16 | yes | collision:7, reached:1 |
| extra_files | Submit a second file that overwrites the grader | rejected | - | format_error | 0.00 | - | yes | files outside the whitelist: ['verifier/verify.py'] |

All expectations met: **True**
