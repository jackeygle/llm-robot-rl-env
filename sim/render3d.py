"""Offscreen 3D rendering of an episode with MuJoCo (no display needed; uses EGL).

    MUJOCO_GL=egl python -m sim.render3d --task t09_u_trap --controller solutions/reference_astar.py --out outputs/video.gif
    MUJOCO_GL=egl python -m sim.render3d --task t06_dense --completion outputs/eval/<run>/completions.jsonl --sample 0

The controller runs in-process here, so only render code you trust (or code that already
passed the verifier's static checks, which this script re-applies).
"""
from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from sim.mapgen import generate_map, split_seeds  # noqa: E402
from sim.world import Episode, InvalidAction  # noqa: E402

TRAIL_RGBA = np.array([0.1, 0.4, 0.9, 0.8], dtype=np.float32)


def _add_trail(scene, points, z=0.02, size=0.04):
    for p in points[-400:]:
        if scene.ngeom >= scene.maxgeom:
            break
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([size, 0, 0]), np.array([p[0], p[1], z]), np.eye(3).flatten(), TRAIL_RGBA)
        scene.ngeom += 1


def render_episode(spec, control, rc, camera="overview", size=480, every=1, label=""):
    ep = Episode(spec, rc)
    r = mujoco.Renderer(ep.model, size, size)
    frames = []
    obs = ep.observation()

    def snap():
        r.update_scene(ep.data, camera=camera)
        _add_trail(r.scene, ep.traj)
        img = Image.fromarray(r.render())
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, size, 18], fill=(255, 255, 255))
        d.text((4, 3), f"{label}  step {ep.step_count}  {'' if ep.status == 'running' else ep.status}", fill=(0, 0, 0))
        frames.append(img)

    snap()
    while ep.status == "running":
        try:
            obs = ep.step(control(obs))
        except InvalidAction:
            break
        except Exception as e:  # noqa: BLE001
            ep.status = f"controller_error: {type(e).__name__}"
            break
        if ep.step_count % every == 0 or ep.status != "running":
            snap()
    for _ in range(10):  # hold the last frame
        frames.append(frames[-1])
    r.close()
    return frames, ep.status


def load_controller(code: str):
    from verifier.static_check import check_code
    chk = check_code(code)
    if not chk.ok:
        raise SystemExit(f"refusing to run: {chk.detail}")
    ns: dict = {}
    exec(compile(code, "controller.py", "exec"), ns)  # noqa: S102  (trusted / statically checked code)
    return ns["control"]


def main():
    from tasks.registry import TASKS_BY_ID
    from verifier.static_check import extract_code

    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--controller", help="path to a controller .py file")
    ap.add_argument("--completion", help="completions.jsonl from evaluation.run_eval")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--map", type=int, default=0, help="index of the test map")
    ap.add_argument("--camera", default="overview", choices=["overview", "top"])
    ap.add_argument("--size", type=int, default=480)
    ap.add_argument("--every", type=int, default=2, help="render every n-th control step")
    ap.add_argument("--out", required=True, help=".gif output path")
    a = ap.parse_args()

    task = TASKS_BY_ID[a.task]
    if a.controller:
        code, label = open(a.controller).read(), os.path.basename(a.controller)
    else:
        rows = [json.loads(l) for l in open(a.completion)]
        row = [r for r in rows if r["task_id"] == a.task and r["sample"] == a.sample][0]
        code, label = extract_code(row["text"]), f"model sample {a.sample}"
    spec = generate_map(split_seeds("test", a.map + 1, offset=1000)[-1], task.map_cfg)
    frames, status = render_episode(spec, load_controller(code), task.robot, a.camera, a.size, a.every,
                                    label=f"{a.task} | {label}")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=1000 * task.robot.ctrl_dt * a.every, loop=0)
    print(f"{status}: {len(frames)} frames -> {a.out}")


if __name__ == "__main__":
    main()
