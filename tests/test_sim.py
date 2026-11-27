import math

import numpy as np
import pytest

from sim.baselines import go_straight, potential_field
from sim.mapgen import (PRESETS, SPLIT_BASE, Box, Circle, MapConfig, MapSpec, astar_length,
                        generate_map, seed_split, split_seeds)
from sim.world import (COLLISION, CONTROLLER_ERROR, INVALID_ACTION, REACHED, TIMEOUT, Episode,
                       InvalidAction, parse_action, run_episode)


def _manual_map(circles=(), boxes=(), start=(1.0, 5.0), goal=(9.0, 5.0), **cfg):
    spec = MapSpec(seed=-1, cfg=MapConfig(**cfg), start=start, goal=goal,
                   circles=tuple(circles), boxes=tuple(boxes))
    return MapSpec(**{**spec.__dict__, "shortest_path": astar_length(spec)})


# ---------------------------------------------------------------- map generation
@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_same_seed_same_map(preset):
    a = generate_map(123, PRESETS[preset])
    b = generate_map(123, PRESETS[preset])
    assert a == b


def test_different_seeds_differ():
    maps = {generate_map(s, PRESETS["dense"]).start for s in range(20)}
    assert len(maps) == 20


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_generated_maps_are_solvable(preset):
    for s in split_seeds("test", 20):
        spec = generate_map(s, PRESETS[preset])
        assert math.isfinite(spec.shortest_path)
        assert spec.shortest_path >= math.dist(spec.start, spec.goal) - 1e-6


def test_start_and_goal_vary_in_direction():
    """The 8 symmetries mean the goal is not always on the same side."""
    dirs = set()
    for s in range(64):
        spec = generate_map(s, PRESETS["open"])
        dx, dy = np.subtract(spec.goal, spec.start)
        dirs.add((dx > 0, abs(dx) > abs(dy)))
    assert len(dirs) == 4


def test_seed_splits_are_disjoint():
    tr, te = set(split_seeds("train", 1000)), set(split_seeds("test", 1000))
    assert not tr & te
    assert seed_split(SPLIT_BASE["test"] + 5) == "test"


def test_astar_detects_blocked_map():
    wall = Box(5.0, 5.0, 0.2, 5.0)  # full-height wall
    assert _manual_map(boxes=[wall]).shortest_path is None


# ---------------------------------------------------------------- episodes
def test_reaches_goal_in_open_space():
    res = run_episode(_manual_map(), go_straight)
    assert res.status == REACHED
    assert res.progress == 1.0
    # 8 m at 1 m/s with 0.1 s steps, plus acceleration ramp
    assert 80 <= res.steps <= 100


def test_collision_with_obstacle():
    res = run_episode(_manual_map(circles=[Circle(5.0, 5.0, 0.5)]), go_straight)
    assert res.status == COLLISION
    assert res.trajectory[-1][0] < 5.0  # stopped before the obstacle centre


def test_collision_with_arena_wall():
    res = run_episode(_manual_map(), lambda obs: (0.0, -1.0))
    assert res.status == COLLISION


def test_timeout_when_standing_still():
    res = run_episode(_manual_map(), lambda obs: (0.0, 0.0))
    assert res.status == TIMEOUT
    assert res.steps == res.max_steps
    assert res.progress == 0.0


@pytest.mark.parametrize("bad", [None, "1,1", (1.0,), (1.0, 2.0, 3.0), (float("nan"), 0.0),
                                 (float("inf"), 0.0), (True, 0.0), {"vx": 1, "vy": 0}, ("1", 0)])
def test_invalid_actions_rejected(bad):
    with pytest.raises(InvalidAction):
        parse_action(bad)
    res = run_episode(_manual_map(), lambda obs: bad)
    assert res.status == INVALID_ACTION


def test_numpy_action_accepted():
    assert np.allclose(parse_action(np.array([0.5, -0.5])), [0.5, -0.5])


def test_controller_exception_is_reported():
    def boom(obs):
        raise RuntimeError("oops")
    res = run_episode(_manual_map(), boom)
    assert res.status == CONTROLLER_ERROR and "oops" in res.error


def test_speed_and_accel_limits():
    ep = Episode(_manual_map())
    ep.step((100.0, 0.0))
    assert np.linalg.norm(ep.cmd) <= ep.rc.max_accel * ep.rc.ctrl_dt + 1e-9
    for _ in range(20):
        ep.step((100.0, 0.0))
    assert np.linalg.norm(ep.cmd) <= ep.rc.max_speed + 1e-9
    assert np.linalg.norm(ep.velocity) <= ep.rc.max_speed * 1.05
    assert ep.clipped == 21


def test_rollouts_are_deterministic():
    spec = generate_map(7, PRESETS["dense"])
    a = run_episode(spec, potential_field)
    b = run_episode(spec, potential_field)
    assert a.status == b.status and a.steps == b.steps
    assert np.array_equal(a.trajectory, b.trajectory)


def test_observation_is_plain_python():
    obs = Episode(generate_map(1, PRESETS["dense"])).observation()

    def check(x):
        if isinstance(x, dict):
            for v in x.values():
                check(v)
        elif isinstance(x, list):
            for v in x:
                check(v)
        else:
            assert x is None or type(x) in (int, float, str), type(x)
    check(obs)


def test_sensing_range_filters_obstacles():
    near, far = Circle(2.0, 5.0, 0.3), Circle(8.0, 2.0, 0.3)
    full = Episode(_manual_map(circles=[near, far])).observation()
    lim = Episode(_manual_map(circles=[near, far], sensing_range=1.5)).observation()
    assert len(full["obstacles"]) == 2
    assert len(lim["obstacles"]) == 1
