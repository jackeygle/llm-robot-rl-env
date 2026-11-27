"""Prompt and failure report for the bug-fixing tasks."""
from __future__ import annotations

from tasks.prompt import SYSTEM, _COMMON_OBS, _DIFF, _HOLO
from tasks.registry import TASKS_BY_ID

STATUS_TEXT = {
    "collision": "collided with an obstacle or the arena wall",
    "timeout": "ran out of time before reaching the goal",
    "invalid_action": "returned an invalid command",
    "controller_error": "crashed",
    "controller_timeout": "took too long to compute a command",
}


def failure_report(episodes: list[dict]) -> str:
    """Human-readable test log for the visible maps (what a developer would see in CI)."""
    lines = []
    for i, e in enumerate(episodes, 1):
        if e["status"] == "reached":
            lines.append(f"- map {i}: PASS, reached the goal at step {e['steps']}")
            continue
        what = STATUS_TEXT.get(e["status"], e["status"])
        where = f" at step {e['steps']}"
        if e.get("end_pos") is not None:
            where += f", robot at ({e['end_pos'][0]:.2f}, {e['end_pos'][1]:.2f}), {e['goal_dist']:.2f} m from the goal"
        err = f": {e['error']}" if e.get("error") and e["status"] in ("controller_error", "invalid_action",
                                                                       "controller_timeout") else ""
        lines.append(f"- map {i}: FAIL, {what}{where}{err}")
    return "\n".join(lines)


def user_prompt(inst: dict) -> str:
    task = TASKS_BY_ID[inst["task_id"]]
    return f"""The controller below is supposed to drive a robot to the goal in a 2D arena, but it is buggy.
Find and fix the bug(s). Keep the approach and change as little as possible.

## Task: {task.title}
{task.description}
The robot is a disc of radius obs["robot_radius"]. Touching any obstacle or the arena boundary ends the
episode as a collision. Maps are random; the fixed controller is tested on new maps, not only the ones below.

## Interface
`control(obs)` is called every control period with an observation dict:
{_COMMON_OBS}

{_DIFF if task.robot.drive == "diff" else _HOLO}

## controller.py (buggy)
```python
{inst["buggy_code"].rstrip()}
```

## Test log on two example maps
{inst["report"]}

## How to answer
Reply with one or more edit blocks in exactly this format (you may explain briefly before them):

<<<<<<< SEARCH
lines copied exactly from controller.py
=======
the corrected lines
>>>>>>> REPLACE

Each SEARCH part must match exactly one place in the current controller.py, including indentation.
Do not resend the whole file."""


def messages(inst: dict) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(inst)}]
