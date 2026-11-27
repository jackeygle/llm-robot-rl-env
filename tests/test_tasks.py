import math

import pytest

from sim.mapgen import generate_map, split_seeds
from sim.world import Episode, RobotConfig, run_episode
from tasks.prompt import messages, user_prompt
from tasks.registry import HELDOUT_TASKS, TASKS, TRAIN_TASKS
from verifier.static_check import check_code
from verifier.verify import verify_code

REF = open("solutions/reference_astar.py").read()


def test_suite_shape():
    assert 10 <= len(TASKS) <= 20
    assert len({t.id for t in TASKS}) == len(TASKS)
    assert 3 <= len(HELDOUT_TASKS) <= 5 and TRAIN_TASKS
    assert sorted(t.level for t in TASKS)[0] == 1 and max(t.level for t in TASKS) == 5


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_reference_solves_task(task):
    v = verify_code(REF, task.map_cfg, split_seeds("test", 4), task.robot)
    assert v.passed, v.detail


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_prompt_mentions_interface(task):
    p = user_prompt(task)
    assert "def control(obs" in p and "```python" in p
    assert ("(v, omega)" in p) == (task.robot.drive == "diff")
    assert messages(task)[0]["role"] == "system"


def test_diff_drive_cannot_strafe():
    spec = generate_map(5, TASKS[0].map_cfg)
    ep = Episode(spec, RobotConfig(drive="diff"))
    th = ep.heading
    for _ in range(10):
        ep.step((0.0, 0.0))
    p0 = ep.position.copy()
    for _ in range(10):
        ep.step((1.0, 0.0))  # forward only
    d = ep.position - p0
    lateral = -d[0] * math.sin(th) + d[1] * math.cos(th)
    assert abs(lateral) < 1e-3 and (d[0] * math.cos(th) + d[1] * math.sin(th)) > 0.3


def test_diff_drive_turn_rate_limited():
    ep = Episode(generate_map(5, TASKS[0].map_cfg), RobotConfig(drive="diff"))
    h0 = ep.heading
    for _ in range(10):
        ep.step((0.0, 100.0))
    turned = math.atan2(math.sin(ep.heading - h0), math.cos(ep.heading - h0))
    assert 0 < turned <= 2.0 * 1.0 + 1e-6  # at most max_turn_rate * 1 s
    assert ep.clipped > 0
