"""Prompt construction. The same text is used for baseline evaluation and GRPO training."""
from __future__ import annotations

from verifier import policy
from verifier.verify import SCORE_WEIGHTS

from .registry import Task

SYSTEM = ("You are an expert robotics software engineer. You write small, robust Python "
          "controllers for mobile robots.")

_COMMON_OBS = """\
All vectors are plain Python lists (not numpy arrays); convert them yourself if you want array maths.
- obs["position"]: [x, y] robot centre in metres. The arena is the square [0, arena_size]^2.
- obs["velocity"]: [vx, vy] current world-frame velocity in m/s.
- obs["goal"]: [x, y] goal centre. The episode succeeds when the robot centre is within obs["goal_radius"] of it.
- obs["obstacles"]: list of dicts, either {"type": "circle", "center": [x, y], "radius": r}
  or {"type": "box", "center": [x, y], "half_size": [hx, hy]} (axis-aligned rectangle).
- obs["arena_size"], obs["robot_radius"], obs["goal_radius"], obs["max_speed"], obs["max_accel"]: floats.
- obs["dt"]: control period in seconds (your function is called once per period).
- obs["sensing_range"]: None if every obstacle is listed, otherwise the perception radius in metres.
- obs["lidar"]: list of 36 distances in metres from the robot centre to the nearest obstacle surface or arena
  wall. Beam k points at angle k * 10 degrees in the world frame (beam 0 along +x, counter-clockwise).
  Values are capped at obs["lidar_max_range"]. Subtract robot_radius to get the free distance.
- obs["step"], obs["max_steps"]: current step index and the step budget of the episode."""

_HOLO = """\
The robot is holonomic. Return (vx, vy): the desired world-frame velocity in m/s.
The command is clipped to max_speed, and its change per step is limited by max_accel * dt,
so the robot cannot stop or turn instantly."""

_DIFF = """\
The robot is a differential-drive base. Extra observation fields:
- obs["heading"]: heading angle in radians (0 = +x axis, counter-clockwise positive), in [-pi, pi].
- obs["omega"]: current turn rate in rad/s.
- obs["max_turn_rate"], obs["max_ang_accel"]: limits on the turn rate (rad/s) and its change (rad/s^2).
Return (v, omega): forward speed in m/s along the heading (negative = reverse) and turn rate in rad/s
(positive = counter-clockwise). Both are clipped to their limits and their change per step is limited."""


def user_prompt(task: Task) -> str:
    w = SCORE_WEIGHTS
    imports = ", ".join(sorted(policy.ALLOWED_IMPORTS))
    return f"""Write a controller for a robot navigating a 2D arena.

## Task: {task.title}
{task.description}
The robot is a disc of radius obs["robot_radius"]. Touching any obstacle or the arena boundary ends the
episode as a collision. Maps are randomly generated for every evaluation, so the controller must work from
the observation, not from a fixed route.

## Interface
Write a file controller.py that defines

    def control(obs: dict) -> tuple[float, float]

It is called every control period with an observation dict:
{_COMMON_OBS}

{_DIFF if task.robot.drive == "diff" else _HOLO}

## Rules
- Allowed imports: {imports}. No file, network or OS access; no eval/exec/getattr; no names starting with "_" as attributes.
- Module-level state is allowed (e.g. a cached plan); it is reset at the start of every episode.
- Each call must return within {policy.STEP_TIMEOUT_S} s ({policy.FIRST_STEP_TIMEOUT_S} s for the first call of an episode).
- Return a tuple of two finite floats.

## Scoring
Each submission runs on {task.n_eval_maps} random maps. Per map: reaching the goal {w['reached']},
no collision {w['collision_free']} and finishing within the step budget {w['on_time']} (both scaled by progress
towards the goal), and path efficiency {w['efficiency']}. The task counts as solved only if the goal is reached
on every map.

Reply with exactly one ```python code block containing the complete controller.py."""


def messages(task: Task) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(task)}]
