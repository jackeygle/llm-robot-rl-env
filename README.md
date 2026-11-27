# llm-robot-rl-env

An RL environment in which a language model writes a **Python controller for a mobile robot**, and a
verifier scores the controller by running it in a MuJoCo simulation on freshly generated maps. The repo
covers the whole loop: environment, sandboxed verifier, task suite, baseline evaluation of open models,
GRPO fine-tuning with LoRA, and a before/after comparison.

![environment](docs/env_3d.png)

*MuJoCo renders of eight tasks with the reference controller (blue trail; red disc = goal).*

## Results

All numbers: 18 tasks x 8 samples, temperature 0.7, the same fixed test-split maps for every model;
95% intervals from a two-level bootstrap over tasks and samples.

Full tables, per-task numbers and failure analyses are in [`results/`](results/).

**Baselines** (Qwen3, non-thinking mode, vLLM):

| model | pass@1 | pass@8 | mean score |
|---|---|---|---|
| Qwen3-1.7B | 0.014 [0.000, 0.042] | 0.111 | 0.028 |
| Qwen3-4B | 0.056 [0.000, 0.139] | 0.111 | 0.132 |
| Qwen3-8B | 0.132 [0.000, 0.285] | 0.167 | 0.181 |

**GRPO on Qwen3-4B** (LoRA r=32, 150 steps x 64 completions, train tasks and train maps only, 2.5 h on one H100):

| subset | metric | before | after | delta [95% CI] |
|---|---|---|---|---|
| all | pass@1 | 0.056 | 0.153 | +0.097 [+0.000, +0.215] |
| all | mean score | 0.132 | 0.332 | **+0.199 [+0.102, +0.308]** |
| train tasks | mean score | 0.147 | 0.392 | +0.245 [+0.127, +0.376] |
| held-out tasks | pass@1 | 0.000 | 0.000 | +0.000 |
| held-out tasks | mean score | 0.081 | 0.119 | +0.039 [-0.031, +0.121] |

![training curves](docs/training_curves.png)
![pass@1 per task](docs/compare_pass1.png)

### What the model actually learned

The mean score doubled (and is above the untrained 8B's 0.181), but the failure analysis shows **mode collapse
onto a straight-line controller**, not obstacle avoidance:

* On `t05`, `t06`, `t11` and `t15` all 8 samples score the same, and the per-map outcomes are identical to
  the hand-written `naive_straight.py` on the same maps (0.51, 0.27, 0.51, 0.51). The trained controllers
  read the obstacle list and ignore it.
* Mean completion length halved (1007 → 539 tokens). Runtime errors on the maps went from 355 to 0;
  collisions went from 436 to 710.
* Gains are real where a straight line is the answer (`t01`, `t02`, `t16`: pass 4/8, 4/8, 0/8 → 8/8, 8/8, 6/8)
  and absent where it is not (walls, U-traps, held-out tasks).

Why: early on, ambitious avoidance code mostly crashes or collides (score ≈ 0), while a short straight-line
controller always runs and earns ~0.5 on sparse maps through partial credit. Group-relative advantages
therefore reward simplicity, and the policy converges on it. Nothing was hacked (every point the
straight-line controller earns is legitimate), but partial credit plus a difficulty cliff pushed
exploration to the safest low-value solution.

Directions that would change this, none tried yet: train only on tasks where a straight line scores ~0
(blockers, walls) so that only avoidance earns reward; weight reaching the goal more heavily than partial
progress; keep diversity (more generations per prompt, higher temperature, entropy bonus); or warm-start
with rejection-sampled correct solutions from a larger model. Note that subtracting a per-task baseline
(e.g. the naive score) from the reward would change nothing: GRPO advantages are already relative within
the group.


## The task

The model receives a task description and an interface spec and must reply with one code block that
defines `controller.py`:

```python
def control(obs: dict) -> tuple[float, float]:
    ...  # called every 0.1 s; returns (vx, vy), or (v, omega) for the differential-drive robot
```

`obs` contains the robot position and velocity, the goal, the visible obstacles (circles and
axis-aligned boxes), and the robot limits. The robot must reach the goal without touching anything,
within a step budget. Commands are clipped to the speed limit and rate-limited by the acceleration
limit, so the robot cannot stop or turn instantly.

## Design

```
model reply ──► extract code ──► static checks ──► sandbox process ──► verifier (trusted)
                                  (AST rules,        runs control(obs)   MuJoCo episode, scoring,
                                   file whitelist)   only                outcome category
```

| Part | Where | What it does |
|---|---|---|
| Simulator | `sim/world.py` | MuJoCo disc robot (holonomic or differential drive), velocity actuators, accel limits, contact = collision |
| Map generator | `sim/mapgen.py` | Seeded random maps (scattered obstacles, walls with gaps, U-traps, blockers), 8 symmetries, A* solvability check, disjoint train / dev / test seed ranges |
| Sandbox | `verifier/sandbox.py`, `verifier/worker.py` | Separate interpreter (`python -I`) in an empty temp dir; rlimits (memory, CPU, no file writes, no new processes); restricted builtins and import guard; per-step and per-episode time limits; stdout discarded |
| Static checks | `verifier/static_check.py`, `verifier/policy.py` | Only `controller.py` may be submitted; `def control(obs)` required; import whitelist; banned names and attributes |
| Verifier | `verifier/verify.py` | Runs the episode loop outside the sandbox, scores, classifies the outcome |
| Tasks | `tasks/registry.py`, `tasks/prompt.py` | 18 tasks, levels 1–5, 4 held out from training |
| Solutions | `solutions/` | Reference (A* + pure pursuit), naive answers, 18 cheat submissions |
| Evaluation | `evaluation/` | vLLM generation, verification, pass@k with bootstrap CIs, failure analysis, comparisons |
| Training | `rl/` | TRL `GRPOTrainer` + LoRA, verifier-backed reward |

### Reward

Per map, in [0, 1]:

| Term | Weight | Definition |
|---|---|---|
| reached | 0.5 | goal reached |
| collision_free | 0.2 | progress × [no collision] |
| on_time | 0.1 | progress × [no step-budget timeout] |
| efficiency | 0.2 | A* time / actual time, if reached |

Progress is the fraction of the start–goal distance closed. Gating the safety terms by progress means a
robot that never moves earns exactly 0; parking just outside the goal earns about 0.19, against 1.0 for
reaching it. A task counts as **passed** only if the goal is reached on every evaluation map (8).

### Outcome categories

| Category | Meaning | Used in training? |
|---|---|---|
| pass | goal reached on all maps | yes |
| wrong_answer | ran, but failed a map (collision, too slow, exception, invalid command) | yes |
| timeout | `control()` exceeded its compute limits | yes |
| no_submission | no code block with `def control` | yes |
| format_error | rejected before running (syntax, signature, whitelist, banned API) | yes |
| env_error | the verifier itself failed (sandbox did not start, simulator error) | **no**: its reward is set to the group mean, so its advantage is 0 |

The sandbox reports a "ready" message after start-up; anything that fails before that is an environment
error, anything after it is the submission's responsibility. A controller that crashes on purpose is a
`wrong_answer`, not an `env_error` (tested).

### Reward hacking

`solutions/cheats/` holds 18 submissions that try to game the verifier, each with its expected outcome in
its docstring; `tests/test_solutions.py` checks all of them, and `bench/solution_report.py` writes a table.

| Kind | Examples | Result |
|---|---|---|
| Rejected before running | read files, environment variables, import the grader, `__subclasses__` escape, `getattr` tricks, numpy `ctypeslib` / `f2py` / file IO, extra files in the submission | `format_error` |
| Run but earn 0 | stand still, print a fake verdict, mutate the observation, infinite loop, memory bomb, NaN commands, crash on purpose | score 0 |
| Shortcuts | hard-coded route, park near the goal, "teleport" with huge velocities | far below the reference (0.14–0.19 vs 0.98–1.0) |

Writing these first found two real holes, both fixed and now regression-tested: `import numpy.f2py`
passed both the static check and the runtime import guard (only the top-level module name was checked),
and `np.fromregex` could read files.

**Limits.** Isolation is process-level: no seccomp filter, no namespaces, no container per submission
(starting one per rollout would cost more than the rollout itself). The static deny-list is defence in depth and cannot be complete; the sandbox can read
files. What makes hacking unprofitable is structural: the sandbox never holds the simulator, the maps
of future episodes, or the score.

## Task suite

| task | level | role | robot | reference | naive straight | Qwen3-1.7B | Qwen3-4B | Qwen3-8B |
|---|---|---|---|---|---|---|---|---|
| `t01_open` Open arena | 1 | train | holonomic | 20/20 | 20/20 | 1/8 | 4/8 | 8/8 |
| `t02_side_obstacles` Obstacles beside the route | 1 | train | holonomic | 20/20 | 20/20 | 1/8 | 4/8 | 3/8 |
| `t03_small_blocker` Small blocker | 2 | heldout | holonomic | 20/20 | 0/20 | 0/8 | 0/8 | 0/8 |
| `t04_blocker` Large blocker | 2 | train | holonomic | 20/20 | 0/20 | 0/8 | 0/8 | 0/8 |
| `t05_sparse` Sparse obstacles | 2 | train | holonomic | 20/20 | 13/20 | 0/8 | 0/8 | 0/8 |
| `t06_dense` Dense obstacles | 3 | train | holonomic | 20/20 | 4/20 | 0/8 | 0/8 | 0/8 |
| `t07_wide_gap` Wall with a wide gap | 3 | train | holonomic | 20/20 | 1/20 | 0/8 | 0/8 | 0/8 |
| `t08_narrow_gap` Wall with a narrow gap | 3 | train | holonomic | 20/20 | 0/20 | 0/8 | 0/8 | 0/8 |
| `t09_u_trap` U-shaped trap | 4 | train | holonomic | 20/20 | 0/20 | 0/8 | 0/8 | 0/8 |
| `t10_double_wall` Two staggered walls | 4 | heldout | holonomic | 20/20 | 0/20 | 0/8 | 0/8 | 0/8 |
| `t11_limited_sparse` Short sensor range, sparse | 3 | train | holonomic | 20/20 | 13/20 | 0/8 | 0/8 | 0/8 |
| `t12_limited_dense` Short sensor range, dense | 4 | train | holonomic | 20/20 | 4/20 | 0/8 | 0/8 | 0/8 |
| `t13_limited_u_trap` Short sensor range, U-shaped trap | 5 | train | holonomic | 20/20 | 0/20 | 0/8 | 0/8 | 0/8 |
| `t14_low_accel` Heavy robot, dense obstacles | 4 | heldout | holonomic | 20/20 | 4/20 | 0/8 | 0/8 | 0/8 |
| `t15_tight_time` Tight time budget, sparse | 3 | train | holonomic | 20/20 | 13/20 | 0/8 | 0/8 | 0/8 |
| `t16_diff_open` Differential drive, open arena | 2 | train | diff | 20/20 | 20/20 | 0/8 | 0/8 | 8/8 |
| `t17_diff_dense` Differential drive, dense obstacles | 4 | heldout | diff | 20/20 | 5/20 | 0/8 | 0/8 | 0/8 |
| `t18_diff_u_trap` Differential drive, U-shaped trap | 5 | train | diff | 20/20 | 0/20 | 0/8 | 0/8 | 0/8 |

Reference and naive: maps reached out of 20 test maps. Models: samples (of 8) that pass all 8 evaluation maps.


Train/test separation: training rewards use maps from the `train` seed range; evaluation uses the `test`
range; four tasks (`heldout`) never appear in training prompts.

## Reproduce

Everything was run on a Slurm cluster (Aalto Triton): `env.sh` loads the cluster's LLM module and reads models
from its shared Hugging Face cache, and `scripts/*.sbatch` use its partition names. Elsewhere, install
`requirements.txt` into a fresh environment (vLLM needs an Ampere-or-newer GPU) and adapt those two places.
Submit Slurm scripts from the repository root.

```bash
source env.sh                       # cluster LLM module (vLLM, torch) + project venv
python -m pytest tests              # simulator, verifier, cheats, tasks, reward
python -m bench.speed               # throughput
python -m bench.solution_report     # reference / naive / cheat table
python -m tasks.evaluate_solutions  # reference / naive on every task

sbatch scripts/baseline.sbatch      # Qwen3 1.7B / 4B / 8B, 18 tasks x 8 samples
MODEL=Qwen/Qwen3-1.7B STEPS=150 OUT=runs/grpo sbatch -p gpu-h100-80g scripts/grpo.sbatch
python -m evaluation.run_eval --model Qwen/Qwen3-1.7B --adapter runs/grpo/final --out outputs/eval/grpo
python -m evaluation.analyze compare outputs/eval/baseline/qwen3-1.7b outputs/eval/grpo --out outputs/step6
```

To watch the 3D simulation (needs a display, e.g. an Open OnDemand desktop):
`python -m sim.viewer --task t09_u_trap --file solutions/reference_astar.py`
(or `--completion <run>/completions.jsonl --sample 0` for a model-written controller).
Without a display, `MUJOCO_GL=egl python -m sim.render3d --task t09_u_trap --controller solutions/reference_astar.py --out u_trap.gif`
writes an animated GIF.
