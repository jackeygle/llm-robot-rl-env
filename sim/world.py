"""MuJoCo world for one map, and the episode loop.

The robot is a disc on a plane (no gravity) with two slide joints (and a yaw
hinge for the differential-drive variant) driven by velocity actuators. A
controller sees a plain-Python observation dict each control step and returns
a command: (vx, vy) in the world frame for the holonomic robot, or
(v, omega) = (forward speed, turn rate) for the differential-drive robot. The command is validated,
acceleration-limited and speed-clipped before it reaches the actuators.

Termination: reached goal, any contact (collision), step budget exhausted
(timeout), invalid command, or controller exception.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import mujoco
import numpy as np

from .mapgen import LIDAR_BEAMS, LIDAR_MAX_RANGE, MapSpec, lidar_scan, surface_distance


@dataclass(frozen=True)
class RobotConfig:
    drive: str = "holonomic"    # "holonomic": action (vx, vy) world frame; "diff": action (v, omega)
    max_speed: float = 1.0      # m/s, command norm is clipped to this
    max_accel: float = 2.0      # m/s^2, change of command per step is limited
    max_turn_rate: float = 2.0  # rad/s (diff drive)
    max_ang_accel: float = 6.0  # rad/s^2 (diff drive)
    ctrl_dt: float = 0.1        # s, controller period
    physics_dt: float = 0.02    # s, MuJoCo timestep
    kv: float = 50.0            # velocity actuator gain
    time_budget: float = 3.0    # max_steps = time_budget * (A* time) + slack
    slack_steps: int = 30


# Episode outcomes. "running" never leaves this module.
REACHED, COLLISION, TIMEOUT, INVALID_ACTION, CONTROLLER_ERROR = (
    "reached", "collision", "timeout", "invalid_action", "controller_error")


@dataclass
class EpisodeResult:
    status: str
    steps: int
    max_steps: int
    start_dist: float
    final_dist: float
    min_dist: float              # closest approach to the goal
    shortest_path: float         # A* reference, metres
    path_length: float           # distance actually travelled
    clipped_steps: int           # commands that were speed- or accel-limited
    trajectory: np.ndarray       # (steps+1, 2) positions
    error: str | None = None

    @property
    def progress(self) -> float:
        """Fraction of the start-goal distance closed, in [0, 1]."""
        if self.status == REACHED:
            return 1.0
        return float(np.clip(1.0 - self.min_dist / max(self.start_dist, 1e-9), 0.0, 1.0))


def build_mjcf(spec: MapSpec, rc: RobotConfig) -> str:
    A, R = spec.cfg.arena, spec.cfg.robot_radius
    geoms = [f'<geom name="floor" type="plane" pos="{A/2} {A/2} 0" size="{A/2} {A/2} 0.1" '
             f'contype="0" conaffinity="0" rgba=".9 .9 .9 1"/>']
    for i, c in enumerate(spec.circles):
        geoms.append(f'<geom name="c{i}" type="cylinder" pos="{c.x} {c.y} 0.25" size="{c.r} 0.25" rgba=".5 .5 .55 1"/>')
    for i, b in enumerate(spec.boxes):
        geoms.append(f'<geom name="b{i}" type="box" pos="{b.x} {b.y} 0.25" size="{b.hx} {b.hy} 0.25" rgba=".45 .45 .5 1"/>')
    t = 0.1  # arena walls, just outside [0, A]^2
    for name, x, y, hx, hy in (("wS", A/2, -t, A/2 + 2*t, t), ("wN", A/2, A + t, A/2 + 2*t, t),
                               ("wW", -t, A/2, t, A/2), ("wE", A + t, A/2, t, A/2)):
        geoms.append(f'<geom name="{name}" type="box" pos="{x} {y} 0.25" size="{hx} {hy} 0.25" rgba=".3 .3 .3 1"/>')
    gx, gy = spec.goal
    geoms.append(f'<site name="goal" pos="{gx} {gy} 0.01" size="{spec.cfg.goal_radius} 0.005" type="cylinder" rgba="1 .2 .2 .4"/>')
    sx, sy = spec.start
    v = rc.max_speed
    diff = rc.drive == "diff"
    yaw_joint = '<joint name="yaw" type="hinge" axis="0 0 1"/>' if diff else ""
    nose = (f'<geom name="nose" type="box" pos="{R * 0.7} 0 0.16" size="{R * 0.3} 0.03 0.01" '
            f'contype="0" conaffinity="0" mass="0" rgba="1 1 1 1"/>') if diff else ""
    yaw_act = f'<velocity joint="yaw" kv="{rc.kv * 0.1}" ctrlrange="{-rc.max_turn_rate} {rc.max_turn_rate}"/>' if diff else ""
    return f"""<mujoco model="nav2d">
  <option timestep="{rc.physics_dt}" gravity="0 0 0" integrator="implicitfast"/>
  <visual>
    <global offwidth="1280" offheight="1280"/>
    <headlight ambient=".45 .45 .45" diffuse=".5 .5 .5"/>
  </visual>
  <worldbody>
    <light pos="{A/2} {A/2} 8" dir="0 0 -1"/>
    <camera name="overview" pos="{A/2} {-A * 0.42} {A * 0.95}" xyaxes="1 0 0 0 0.66 0.75"/>
    <camera name="top" pos="{A/2} {A/2} {A * 1.25}" xyaxes="1 0 0 0 1 0"/>
    {''.join(geoms)}
    <body name="robot" pos="{sx} {sy} 0.15">
      <joint name="x" type="slide" axis="1 0 0"/>
      <joint name="y" type="slide" axis="0 1 0"/>
      {yaw_joint}
      <geom name="robot" type="cylinder" size="{R} 0.15" mass="1" rgba=".1 .4 .9 1"/>
      {nose}
    </body>
  </worldbody>
  <actuator>
    <velocity joint="x" kv="{rc.kv}" ctrlrange="{-v} {v}"/>
    <velocity joint="y" kv="{rc.kv}" ctrlrange="{-v} {v}"/>
    {yaw_act}
  </actuator>
</mujoco>"""


class InvalidAction(ValueError):
    pass


def parse_action(action: Any) -> np.ndarray:
    """Accept a length-2 sequence of finite real numbers, nothing else."""
    if isinstance(action, (str, bytes, dict)):
        raise InvalidAction(f"action must be (vx, vy), got {type(action).__name__}")
    try:
        vals = list(action)
    except TypeError:
        raise InvalidAction(f"action must be (vx, vy), got {type(action).__name__}") from None
    if len(vals) != 2:
        raise InvalidAction(f"action must have 2 elements, got {len(vals)}")
    out = []
    for v in vals:
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
            raise InvalidAction(f"action elements must be numbers, got {type(v).__name__}")
        if not math.isfinite(float(v)):
            raise InvalidAction("action contains NaN or inf")
        out.append(float(v))
    return np.array(out)


class Episode:
    """One rollout on one map. Owns the MuJoCo model; the controller never sees it."""

    def __init__(self, spec: MapSpec, rc: RobotConfig = RobotConfig()):
        self.spec, self.rc = spec, rc
        self.model = mujoco.MjModel.from_xml_string(build_mjcf(spec, rc))
        self.data = mujoco.MjData(self.model)
        self.robot_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "robot")
        self.substeps = int(round(rc.ctrl_dt / rc.physics_dt))
        self.diff = rc.drive == "diff"
        self.start = np.array(spec.start)
        self.goal = np.array(spec.goal)
        self.max_steps = int(math.ceil(rc.time_budget * spec.shortest_path / (rc.max_speed * rc.ctrl_dt))) + rc.slack_steps
        self.reset()

    # -- state -----------------------------------------------------------
    def reset(self) -> dict:
        mujoco.mj_resetData(self.model, self.data)
        if self.diff:
            self.data.qpos[2] = self.spec.start_heading
        mujoco.mj_forward(self.model, self.data)
        self.cmd = np.zeros(2)
        self.step_count = 0
        self.status = "running"
        self.clipped = 0
        self.traj = [self.position.copy()]
        self.min_dist = self.dist_to_goal
        return self.observation()

    @property
    def position(self) -> np.ndarray:
        return self.start + self.data.qpos[:2]

    @property
    def velocity(self) -> np.ndarray:
        return self.data.qvel[:2].copy()

    @property
    def heading(self) -> float:
        return float(self.data.qpos[2]) if self.diff else 0.0

    @property
    def dist_to_goal(self) -> float:
        return float(np.linalg.norm(self.position - self.goal))

    def observation(self) -> dict:
        """Plain-Python data only (no numpy, no handles), so it can be sent over a pipe."""
        cfg = self.spec.cfg
        p = self.position
        obstacles = []
        for c in self.spec.circles:
            if cfg.sensing_range is None or math.hypot(p[0] - c.x, p[1] - c.y) - c.r <= cfg.sensing_range:
                obstacles.append({"type": "circle", "center": [c.x, c.y], "radius": c.r})
        for b in self.spec.boxes:
            if cfg.sensing_range is None or surface_distance(p[0], p[1], (), (b,)) <= cfg.sensing_range:
                obstacles.append({"type": "box", "center": [b.x, b.y], "half_size": [b.hx, b.hy]})
        rng = cfg.sensing_range if cfg.sensing_range is not None else LIDAR_MAX_RANGE
        scan = lidar_scan(float(p[0]), float(p[1]), self.spec.circles, self.spec.boxes, cfg.arena,
                          LIDAR_BEAMS, rng)
        obs = {
            "drive": self.rc.drive,
            "position": [float(p[0]), float(p[1])],
            "velocity": [float(v) for v in self.velocity],
            "goal": [float(self.goal[0]), float(self.goal[1])],
            "obstacles": obstacles,
            "arena_size": cfg.arena,
            "robot_radius": cfg.robot_radius,
            "goal_radius": cfg.goal_radius,
            "max_speed": self.rc.max_speed,
            "max_accel": self.rc.max_accel,
            "dt": self.rc.ctrl_dt,
            "sensing_range": cfg.sensing_range,
            "step": self.step_count,
            "max_steps": self.max_steps,
            "lidar": [round(float(x), 4) for x in scan],
            "lidar_max_range": float(rng),
        }
        if self.diff:
            th = math.atan2(math.sin(self.heading), math.cos(self.heading))
            obs["heading"] = th
            obs["omega"] = float(self.data.qvel[2])
            obs["max_turn_rate"] = self.rc.max_turn_rate
            obs["max_ang_accel"] = self.rc.max_ang_accel
        return obs

    def _in_contact(self) -> bool:
        con = self.data.contact
        for i in range(self.data.ncon):
            if con[i].geom1 == self.robot_geom or con[i].geom2 == self.robot_geom:
                return True
        return False

    # -- dynamics --------------------------------------------------------
    def step(self, action: Any) -> dict:
        assert self.status == "running", "episode already finished"
        try:
            v = parse_action(action)
        except InvalidAction:
            self.status = INVALID_ACTION
            raise
        clipped = False
        dt = self.rc.ctrl_dt
        if self.diff:
            lim = np.array([self.rc.max_speed, self.rc.max_turn_rate])
            if np.any(np.abs(v) > lim):
                v = np.clip(v, -lim, lim)
                clipped = True
            dmax = np.array([self.rc.max_accel, self.rc.max_ang_accel]) * dt
            dv = v - self.cmd
            if np.any(np.abs(dv) > dmax + 1e-12):
                dv = np.clip(dv, -dmax, dmax)
                clipped = True
        else:
            speed = float(np.linalg.norm(v))
            if speed > self.rc.max_speed:
                v *= self.rc.max_speed / speed
                clipped = True
            dv = v - self.cmd
            dmax = self.rc.max_accel * dt
            n = float(np.linalg.norm(dv))
            if n > dmax:
                dv *= dmax / n
                clipped = True
        self.cmd = self.cmd + dv
        self.clipped += clipped
        if not self.diff:
            self.data.ctrl[:] = self.cmd

        for _ in range(self.substeps):
            if self.diff:  # body-frame (v, omega) -> world-frame joint velocities
                th = self.data.qpos[2]
                self.data.ctrl[:] = (self.cmd[0] * math.cos(th), self.cmd[0] * math.sin(th), self.cmd[1])
            mujoco.mj_step(self.model, self.data)
            if self._in_contact():
                self.status = COLLISION
                break
        self.step_count += 1
        self.traj.append(self.position.copy())
        d = self.dist_to_goal
        self.min_dist = min(self.min_dist, d)
        if self.status == "running":
            if d <= self.spec.cfg.goal_radius:
                self.status = REACHED
            elif self.step_count >= self.max_steps:
                self.status = TIMEOUT
        return self.observation()

    def result(self, error: str | None = None) -> EpisodeResult:
        traj = np.array(self.traj)
        return EpisodeResult(
            status=self.status, steps=self.step_count, max_steps=self.max_steps,
            start_dist=float(np.linalg.norm(self.start - self.goal)), final_dist=self.dist_to_goal,
            min_dist=self.min_dist, shortest_path=self.spec.shortest_path,
            path_length=float(np.sum(np.linalg.norm(np.diff(traj, axis=0), axis=1))),
            clipped_steps=self.clipped, trajectory=traj, error=error)


Controller = Callable[[dict], Any]


def run_episode(spec: MapSpec, controller: Controller, rc: RobotConfig = RobotConfig()) -> EpisodeResult:
    """Trusted in-process rollout (used for baselines and tests).

    Untrusted, model-written controllers go through the sandbox added in step 2,
    which drives the same Episode but calls the controller in another process.
    """
    ep = Episode(spec, rc)
    obs = ep.observation()
    while ep.status == "running":
        try:
            action = controller(obs)
        except Exception as e:  # noqa: BLE001
            ep.status = CONTROLLER_ERROR
            return ep.result(error=f"{type(e).__name__}: {e}")
        try:
            obs = ep.step(action)
        except InvalidAction as e:
            return ep.result(error=str(e))
    return ep.result()
