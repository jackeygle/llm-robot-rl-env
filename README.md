# llm-robot-rl-env

RL environments in which a language model works on **Python controllers for a mobile robot**, and a
verifier scores the code by running it in a MuJoCo simulation on freshly generated maps. Two tasks share
the simulator, sandbox and verifier:

1. **Fix a buggy controller** (`bugs/`): the model gets a controller with 1-3 injected bugs and a failing
   test log, and replies with SEARCH/REPLACE edits. **GRPO on Qwen3-8B doubled the fix rate on held-out
   instances, including bug types and navigation tasks never seen in training.**
2. **Write a controller from scratch** (`tasks/`): 18 navigation tasks. Too hard for the 1.7B-8B models
   tested; RL could not create a capability the base model never showed (15 of 18 tasks never solved in 64 samples), and
   the write-up below documents why.

The repo covers the whole loop: environment, sandboxed verifier, reward-hacking tests, task generation,
baseline evaluation, GRPO + LoRA training on a Slurm cluster, before/after comparison and failure analysis.

![environment](docs/env_3d.png)

*MuJoCo renders of eight navigation tasks with the reference controller (blue trail; red disc = goal).*

## Headline result: bug fixing

Qwen3-8B (non-thinking, LoRA r=32), 120 GRPO steps x 64 replies, one H100, ~2 h. Evaluated on 136
instances that were never trained on, 8 samples each, fixed hidden maps; deltas are paired, with 95%
bootstrap intervals over instances and samples.

| split | instances | base | GRPO v1 (47 train instances) | GRPO v2 (243 train instances) |
|---|---|---|---|---|
| all held-out | 136 | 0.177 | 0.324 (+0.147 [+0.092, +0.205]) | **0.347 (+0.170 [+0.119, +0.223])** |
| test: seen bug types, new instances | 31 | 0.214 | 0.371 (+0.157 [+0.040, +0.286]) | **0.512 (+0.298 [+0.161, +0.435])** |
| new bug types (never trained on) | 42 | 0.226 | **0.333 (+0.107 [+0.030, +0.193])** | 0.312 (+0.086 [+0.024, +0.164]) |
| new navigation tasks (never trained on) | 63 | 0.127 | 0.296 (+0.169 [+0.081, +0.260]) | **0.290 (+0.163 [+0.093, +0.248])** |
| pass@8, all | 136 | 0.301 | 0.412 (+0.110 [+0.044, +0.184]) | 0.434 (+0.132 [+0.074, +0.191]) |

Numbers are fix rates (pass@1): the edited controller must reach the goal on all 8 hidden maps.
Base models: Qwen3-1.7B 0.043, Qwen3-4B 0.077, Qwen3-8B 0.177 (`results/bugfix/`).

![bug-fixing learning curve](docs/bugfix_learning_curve.png)

![buggy vs fixed](docs/bugfix_demo_u_trap.gif)

*Held-out instance `astar/t13_limited_u_trap/4` (sign error in the box-distance formula). Left: the buggy
A* controller walks into the U and times out. Right: after the edit by the GRPO-trained model, the robot
discovers the trap with its short-range sensor, backs out and goes around. The base model fixed this
instance in 0 of 8 samples, the trained model in 8 of 8.*

**What made it work.** RL only sharpens what the model can already do sometimes. The 8B base model fixes
~18% of instances, so the task sits in the learnable band; training used only instances the base model
fixed in 1-7 of 8 probe samples (47 of 184 train instances in v1, 243 of 866 in v2), so every GRPO group
had both successes and failures. Five times more training instances (v2) mostly helped on the in-distribution
test split (0.37 -> 0.51); transfer to unseen bug types and tasks was already there in v1.

**What it learned** (v1, fix rate before -> after, all held-out splits): comparison flipped `<`/`>`
0.01 -> 0.29, `atan2` arguments swapped 0.00 -> 0.38, sign flipped 0.07 -> 0.27, `min`/`max` swapped 0.15 -> 0.37,
single-bug instances 0.23 -> 0.47, A* controllers 0.13 -> 0.28. **Not learned:** a constant off by 10x
(0.00 -> 0.00, the test log rarely points at it), a removed update line (0.17 -> 0.16), three stacked bugs
(0.07 -> 0.10).

**Checked for hacking.** Every passing reply is an edit block (no whole-file rewrites to a simpler
controller); the median passing edit changes 2 lines before and after training; the larger edits that
appear after training rewrite a block while fixing two bugs at once, and all A* ones still use the planner.
Format errors fell from 32 to 14 (v1) and 9 (v2) of 1,088 replies.

**Known limitation.** The verifier checks behaviour on hidden maps, not code: a reply that fixes the bug
that matters and leaves a latent one (e.g. `max` instead of `min` in a clearance check that never binds on
easy maps) passes. Harder hidden maps or per-bug checks would close this, as in real test suites.

## The bug-fixing environment

* **Bug injection** (`bugs/mutate.py`): AST-located edits spliced into the original source so comments and
  formatting survive, and parentheses are only added where precedence requires them (they would otherwise
  give the bug away). Nine bug types: sign flip, `+`/`-` and `*`/`/` swaps, `<`/`>` flips, `min`/`max`,
  x/y index swap, constant x10 or x0.1, `and`/`or`, `atan2` argument order, a dropped update line.
* **Instances** (`bugs/generate.py`): working controller x task x 1-3 bugs. An instance is kept only if the
  original reaches the goal on every map and the buggy version fails at least one *visible* map (so the test
  log shows a failure) and one *hidden* map (where the fix is scored). 671 candidates -> 320 instances;
  1,002 after the v2 expansion.
* **Prompt** (`bugs/prompt.py`): task, interface, the buggy `controller.py`, and a CI-style log from two visible
  maps ("map 2: FAIL, collided ... at step 45", "control() raised TypeError ... (controller.py line 23)").
* **Answer = a diff of the one whitelisted file** (`bugs/edits.py`): SEARCH/REPLACE blocks, each SEARCH must
  match exactly one place. Matching tolerates whitespace like code-editing agents do; the first baseline
  showed 539 of 670 rejected edits differed from the file only in indentation.
* **Splits**: train; test (same bug types, other instances and maps); new bug types (x/y swap and `and`/`or`
  never appear in training); new tasks (four navigation tasks never appear in training).

## Writing controllers from scratch: what did not work, and why

Baselines on the 18 navigation tasks (8 samples each): Qwen3-1.7B / 4B / 8B pass@1 0.014 / 0.056 / 0.132.

1. **GRPO on Qwen3-4B (150 steps)** doubled the mean score (0.132 -> 0.332) by **collapsing onto a
   straight-line controller**: on four tasks all 8 samples matched the hand-written `naive_straight.py`
   map by map; the obstacle list was read and ignored. Early, ambitious avoidance code crashed (score ~0),
   short straight-line code always ran and earned ~0.5 on sparse maps, so group-relative advantages
   rewarded simplicity.
2. **Environment fixes**: an exception now only zeroes its own map (before, one crash zeroed all eight and
   made ambitious code score below trivial code); a 36-beam lidar was added to the observation. Training
   only on tasks where a straight line fails then gave a significant held-out gain (+0.178 mean score), but
   inspection showed another shortcut: the controller clipped x and y speed separately, drove a dog-leg, and
   so slipped past blockers that the map generator always placed at the midpoint of the start-goal line.
3. **Why**: with 64 samples per task, Qwen3-4B solved only 3 of 18 tasks at least once; on the six wall,
   gap and U-trap tasks between 0 and 8 of 512 episodes (64 samples x 8 maps) reached the goal, four of them
   none at all. RL had nothing to amplify there.
   Qwen3 thinking mode ran past 8k tokens before answering.

Hence the bug-fixing task: same environment, a difficulty that can be dialled (number of bugs, controller
complexity) and measured before training.

### Earlier results in detail (controller writing)

| model | pass@1 | pass@8 | mean score |
|---|---|---|---|
| Qwen3-1.7B | 0.014 [0.000, 0.042] | 0.111 | 0.028 |
| Qwen3-4B | 0.056 [0.000, 0.139] | 0.111 | 0.132 |
| Qwen3-8B | 0.132 [0.000, 0.285] | 0.167 | 0.181 |

GRPO on Qwen3-4B (first run, before the environment fixes):

| subset | metric | before | after | delta [95% CI] |
|---|---|---|---|---|
| all | pass@1 | 0.056 | 0.153 | +0.097 [+0.000, +0.215] |
| all | mean score | 0.132 | 0.332 | +0.199 [+0.102, +0.308] |
| held-out tasks | mean score | 0.081 | 0.119 | +0.039 [-0.031, +0.121] |

![training curves](docs/training_curves.png)

Note that subtracting a per-task baseline from the reward would change nothing: GRPO advantages are already
relative within the group. What changes the outcome is the relative reward of different solutions and the
task distribution.

## The controller-writing task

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

Bug-fixing pipeline:

```bash
sbatch -p batch-skl scripts/gen_bugs.sbatch                       # generate instances (CPU)
MODULE=bugs.run_eval RUNS="--model Qwen/Qwen3-8B --splits train --n 8 --out outputs/bugfix/eval/train_probe/qwen3-8b" \
  sbatch -p gpu-debug scripts/eval_model.sbatch                   # probe: which train instances are learnable
MODEL=Qwen/Qwen3-8B OUT=runs/grpo8b_bugfix sbatch -p gpu-h100-80g scripts/grpo_bugfix.sbatch
RUN=runs/grpo8b_bugfix sbatch --dependency=afterany:<train job> scripts/eval_bugfix_trained.sbatch
python -m bugs.compare outputs/bugfix/eval/baseline/qwen3-8b outputs/bugfix/eval/grpo8b_bugfix/final --out outputs/bugfix/compare
```

Cluster notes that cost time: vLLM needs the module's own `libstdc++` first on `LD_LIBRARY_PATH` (set in
`env.sh`); vLLM 0.19 does not run on V100; GRPO with 8B, 3.5k-token prompts and colocated vLLM needs
`--micro-batch 2` on an 80 GB GPU; a B300 node failed to JIT-compile FlashInfer kernels; submitting one job
to several GPU partitions (`-p a,b,c`) starts far sooner than waiting on one.

To watch the 3D simulation (needs a display, e.g. an Open OnDemand desktop):
`python -m sim.viewer --task t09_u_trap --file solutions/reference_astar.py`
(or `--completion <run>/completions.jsonl --sample 0` for a model-written controller), and for bug fixing
`python -m sim.viewer --instance astar/t13_limited_u_trap/4 --version buggy|original|model --completion <bug-fix completions>`.
Without a display, `MUJOCO_GL=egl python -m sim.render3d --task t09_u_trap --controller solutions/reference_astar.py --out u_trap.gif`
writes an animated GIF.
