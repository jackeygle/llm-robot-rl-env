"""The task suite: 18 navigation tasks of increasing difficulty.

Each task fixes a map distribution (MapConfig) and a robot (RobotConfig). The
maps themselves are drawn per evaluation from the seed split, so a task is a
distribution, not a fixed level.

Train / test separation works on two axes:
  * maps:  train-time rewards use seeds from the "train" range, evaluation uses "test";
  * tasks: four tasks are held out entirely (role "heldout") and never appear in
           training prompts: one easy (small blocker) and three new combinations.

Calibration history: the first suite jumped from "open arena" (level 1) straight to
tasks that need a working obstacle-avoiding controller, and the baseline models
scored 0 on every task above level 1. t02 (obstacles beside the route) and t03
(small blocker) were added to fill that gap.
"""
from __future__ import annotations

from dataclasses import dataclass

from sim.mapgen import MapConfig
from sim.world import RobotConfig

LIMITED = 1.5  # sensing range for the limited-sensing tasks [m]


@dataclass(frozen=True)
class Task:
    id: str
    title: str
    level: int            # 1 (easiest) .. 5 (hardest), our prior before calibration
    description: str      # task-specific part of the prompt
    map_cfg: MapConfig
    robot: RobotConfig = RobotConfig()
    role: str = "train"   # "train" tasks may appear in training; "heldout" only in evaluation
    n_eval_maps: int = 8  # a submission passes only if it reaches the goal on all of them


DENSE = dict(n_circles=8, n_boxes=7)
SPARSE = dict(n_circles=3, n_boxes=2)
DIFF = RobotConfig(drive="diff")

TASKS: list[Task] = [
    Task("t01_open", "Open arena", 1,
         "The arena is empty apart from its boundary walls.",
         MapConfig()),
    Task("t02_side_obstacles", "Obstacles beside the route", 1,
         "A few round and rectangular obstacles stand in the arena, all at least a metre away from the "
         "straight line between start and goal.",
         MapConfig(**SPARSE, line_clearance=1.0)),
    Task("t03_small_blocker", "Small blocker", 2,
         "One small round obstacle sits roughly on the straight line between start and goal.",
         MapConfig(blocker=True, blocker_radius=(0.3, 0.5)), role="heldout"),
    Task("t04_blocker", "Large blocker", 2,
         "One large round obstacle sits roughly on the straight line between start and goal.",
         MapConfig(blocker=True)),
    Task("t05_sparse", "Sparse obstacles", 2,
         "A few round and rectangular obstacles are scattered around the arena.",
         MapConfig(**SPARSE)),
    Task("t06_dense", "Dense obstacles", 3,
         "Many round and rectangular obstacles fill the arena; some of them overlap and form "
         "walls or pockets.",
         MapConfig(**DENSE)),
    Task("t07_wide_gap", "Wall with a wide gap", 3,
         "A long wall crosses the arena between start and goal. It has a single opening, about "
         "1.3 m wide, somewhere along it. A few other obstacles are scattered around.",
         MapConfig(**SPARSE, corridor_gap=1.3)),
    Task("t08_narrow_gap", "Wall with a narrow gap", 3,
         "A long wall crosses the arena between start and goal. It has a single opening, only "
         "about 0.85 m wide (the robot is 0.4 m wide), somewhere along it. A few other obstacles "
         "are scattered around.",
         MapConfig(**SPARSE, corridor_gap=0.85)),
    Task("t09_u_trap", "U-shaped trap", 4,
         "A U-shaped wall stands between start and goal with its open side facing the robot, so "
         "driving straight at the goal leads into a dead end.",
         MapConfig(n_circles=2, n_boxes=1, u_trap=True)),
    Task("t10_double_wall", "Two staggered walls", 4,
         "Two long walls cross the arena between start and goal. Each has one opening about 1.0 m "
         "wide, and the openings are far apart, so the robot must weave through both.",
         MapConfig(corridor_gap=1.0, n_walls=2), role="heldout"),
    Task("t11_limited_sparse", "Short sensor range, sparse", 3,
         f"A few obstacles are scattered around. The robot only perceives obstacles whose surface "
         f"is within {LIMITED} m of its centre; obstacles further away are not in the observation "
         f"until it gets closer.",
         MapConfig(**SPARSE, sensing_range=LIMITED)),
    Task("t12_limited_dense", "Short sensor range, dense", 4,
         f"Many obstacles fill the arena, some forming walls or pockets. The robot only perceives "
         f"obstacles whose surface is within {LIMITED} m of its centre.",
         MapConfig(**DENSE, sensing_range=LIMITED)),
    Task("t13_limited_u_trap", "Short sensor range, U-shaped trap", 5,
         f"A U-shaped wall stands between start and goal with its open side facing the robot. The "
         f"robot only perceives obstacles whose surface is within {LIMITED} m of its centre, so it "
         f"discovers the trap only when it is close.",
         MapConfig(n_circles=2, n_boxes=1, u_trap=True, sensing_range=LIMITED)),
    Task("t14_low_accel", "Heavy robot, dense obstacles", 4,
         "Many obstacles fill the arena. This robot is heavy: it can only change its velocity by "
         "0.8 m/s per second, so it needs a long distance to brake or turn.",
         MapConfig(**DENSE), RobotConfig(max_accel=0.8), role="heldout"),
    Task("t15_tight_time", "Tight time budget, sparse", 3,
         "A few obstacles are scattered around. The time limit is tight: the robot must take a "
         "near-shortest path at close to full speed.",
         MapConfig(**SPARSE), RobotConfig(time_budget=1.4, slack_steps=15)),
    Task("t16_diff_open", "Differential drive, open arena", 2,
         "The arena is empty apart from its boundary walls. The robot is a differential-drive "
         "base: it can only move forward or backward along its heading and turn in place.",
         MapConfig(), DIFF),
    Task("t17_diff_dense", "Differential drive, dense obstacles", 4,
         "Many obstacles fill the arena. The robot is a differential-drive base: it can only move "
         "along its heading and turn.",
         MapConfig(**DENSE), DIFF, role="heldout"),
    Task("t18_diff_u_trap", "Differential drive, U-shaped trap", 5,
         "A U-shaped wall stands between start and goal with its open side facing the robot. The "
         "robot is a differential-drive base: it can only move along its heading and turn.",
         MapConfig(n_circles=2, n_boxes=1, u_trap=True), DIFF),
]

TASKS_BY_ID = {t.id: t for t in TASKS}
TRAIN_TASKS = [t for t in TASKS if t.role == "train"]
HELDOUT_TASKS = [t for t in TASKS if t.role == "heldout"]
