"""Interactive MuJoCo viewer (needs a display, e.g. a Triton Open OnDemand desktop).

    source env.sh
    python -m sim.viewer --preset u_trap --seed 3 --controller potential_field
    python -m sim.viewer --task t09_u_trap --file solutions/reference_astar.py
    python -m sim.viewer --task t06_dense --completion outputs/eval/<run>/completions.jsonl --sample 0
    # bug fixing: the same hidden map with the buggy, the original or the model-fixed controller
    python -m sim.viewer --instance astar/t09_u_trap/3 --version buggy
    python -m sim.viewer --instance astar/t09_u_trap/3 --version model \
        --completion outputs/bugfix/eval/grpo8b_bugfix_v2/final/completions.jsonl --sample 0
"""
from __future__ import annotations

import argparse
import time

import mujoco
import mujoco.viewer

from .baselines import CONTROLLERS
from .mapgen import PRESETS, generate_map, split_seeds
from .world import Episode, InvalidAction


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="dense", choices=sorted(PRESETS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--controller", default="potential_field", choices=sorted(CONTROLLERS))
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed multiplier")
    ap.add_argument("--task", help="task id (uses the task's map distribution and robot; overrides --preset)")
    ap.add_argument("--file", help="controller .py file to run instead of a built-in controller")
    ap.add_argument("--completion", help="completions.jsonl from evaluation.run_eval (needs --task)")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--instance", help="bug-fixing instance id (see data/bugfix/instances.jsonl)")
    ap.add_argument("--version", default="buggy", choices=["buggy", "original", "model"])
    ap.add_argument("--map", type=int, default=0, help="which hidden map of the instance (0-7)")
    args = ap.parse_args()
    spec, rc, ctrl, label = build(args)
    run(spec, rc, ctrl, label, args.speed)


def build(args):
    """Map, robot, controller and a label from the command-line options (no display needed)."""
    from .world import RobotConfig
    from .controller_io import bugfix_code, load_controller
    if args.instance:
        from tasks.registry import TASKS_BY_ID
        inst, code = bugfix_code(args.instance, args.version, args.completion, args.sample)
        task = TASKS_BY_ID[inst["task_id"]]
        spec = generate_map(inst["hidden_seeds"][args.map], task.map_cfg)
        return spec, task.robot, load_controller(code), f"{args.instance} [{args.version}] map {args.map}"

    rc = RobotConfig()
    if args.task:
        from tasks.registry import TASKS_BY_ID
        task = TASKS_BY_ID[args.task]
        spec = generate_map(split_seeds("test", args.seed + 1, offset=1000)[-1], task.map_cfg)
        rc = task.robot
    else:
        spec = generate_map(args.seed, PRESETS[args.preset])
    if args.file or args.completion:
        import json
        from verifier.static_check import extract_code
        if args.file:
            code = open(args.file).read()
        else:
            rows = [json.loads(l) for l in open(args.completion)]
            code = extract_code([r for r in rows if r["task_id"] == args.task and r["sample"] == args.sample][0]["text"])
        ctrl = load_controller(code)
        args.controller = args.file or f"sample {args.sample}"
    else:
        ctrl = CONTROLLERS[args.controller]
    return spec, rc, ctrl, f"{args.task or args.preset} seed={args.seed} {args.controller}"


def run(spec, rc, ctrl, label, speed=1.0):
    ep = Episode(spec, rc)
    obs = ep.observation()
    with mujoco.viewer.launch_passive(ep.model, ep.data) as v:
        v.cam.lookat[:] = (spec.cfg.arena / 2, spec.cfg.arena / 2, 0)
        v.cam.distance, v.cam.elevation = 14.0, -70.0
        while v.is_running():
            t0 = time.time()
            if ep.status == "running":
                try:
                    obs = ep.step(ctrl(obs))
                except InvalidAction:
                    pass
                if ep.status != "running":
                    print(f"{label}: {ep.status} after {ep.step_count} steps")
            v.sync()
            time.sleep(max(0.0, ep.rc.ctrl_dt / speed - (time.time() - t0)))


if __name__ == "__main__":
    main()
