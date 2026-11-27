"""Interactive MuJoCo viewer (needs a display, e.g. a Triton Open OnDemand desktop).

    source env.sh
    python -m sim.viewer --preset u_trap --seed 3 --controller potential_field
"""
from __future__ import annotations

import argparse
import time

import mujoco
import mujoco.viewer

from .baselines import CONTROLLERS
from .mapgen import PRESETS, generate_map
from .world import Episode, InvalidAction


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="dense", choices=sorted(PRESETS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--controller", default="potential_field", choices=sorted(CONTROLLERS))
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed multiplier")
    args = ap.parse_args()

    spec = generate_map(args.seed, PRESETS[args.preset])
    ctrl = CONTROLLERS[args.controller]
    ep = Episode(spec)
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
                    print(f"{args.preset} seed={args.seed} {args.controller}: {ep.status} after {ep.step_count} steps")
            v.sync()
            time.sleep(max(0.0, ep.rc.ctrl_dt / args.speed - (time.time() - t0)))


if __name__ == "__main__":
    main()
