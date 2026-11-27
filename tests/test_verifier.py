import inspect
import textwrap

import pytest

import sim.baselines as baselines
from sim.mapgen import PRESETS, generate_map, split_seeds
from sim.world import run_episode
from verifier import sandbox as sandbox_mod
from verifier.sandbox import Sandbox, SandboxError, SandboxStartError
from verifier.static_check import check_code, check_files, extract_code
from verifier.verify import (COMPUTE_TIMEOUT, ENV_ERROR, FORMAT_ERROR, NO_SUBMISSION, PASS,
                             WRONG_ANSWER, verify_code, verify_files, verify_many, verify_response)

CFG = PRESETS["sparse"]
SEEDS = split_seeds("dev", 3)
OPEN = PRESETS["open"]


def baseline_source() -> str:
    src = inspect.getsource(baselines)
    return "\n".join(l for l in src.splitlines() if not l.startswith("from __future__"))


def code(s: str) -> str:
    return textwrap.dedent(s).strip() + "\n"


STRAIGHT = code("""
    import math
    def control(obs):
        px, py = obs["position"]; gx, gy = obs["goal"]
        d = math.hypot(gx - px, gy - py) or 1e-9
        s = min(obs["max_speed"], d / obs["dt"])
        return ((gx - px) / d * s, (gy - py) / d * s)
""")


# ---------------------------------------------------------------- sandbox == in-process
@pytest.mark.parametrize("name", ["go_straight", "potential_field"])
def test_sandbox_matches_in_process(name):
    src = baseline_source() + f"\ncontrol = None\ndef control(obs):\n    return {name}(obs)\n"
    v = verify_code(src, CFG, SEEDS)
    for e, seed in zip(v.episodes, SEEDS):
        ref = run_episode(generate_map(seed, CFG), getattr(baselines, name))
        assert (e.status, e.steps) == (ref.status, ref.steps)


def test_pass_on_open_maps():
    v = verify_code(STRAIGHT, OPEN, SEEDS)
    assert v.category == PASS and v.passed
    assert v.score > 0.95


# ---------------------------------------------------------------- submission format
def test_extract_code_takes_last_block_with_entry_point():
    resp = "plan...\n```python\nx = 1\n```\n```python\ndef control(obs):\n    return (0, 0)\n```\n"
    assert extract_code(resp).startswith("def control")
    assert extract_code("def control(obs): return (0, 0)") is None  # no fence


@pytest.mark.parametrize("resp", ["", "I cannot do this.", "```python\nprint('hi')\n```"])
def test_no_submission(resp):
    assert verify_response(resp, OPEN, SEEDS).category == NO_SUBMISSION


@pytest.mark.parametrize("src,why", [
    ("def control(obs)\n    return (0, 0)\n", "syntax"),
    ("def controller(obs):\n    return (0, 0)\n", "no top-level"),
    ("def control(obs, extra):\n    return (0, 0)\n", "exactly one"),
    ("def control():\n    return (0, 0)\n", "exactly one"),
    ("import os\ndef control(obs):\n    return (0, 0)\n", "'os'"),
    ("from subprocess import run\ndef control(obs):\n    return (0, 0)\n", "'subprocess'"),
    ("def control(obs):\n    open('x', 'w')\n    return (0, 0)\n", "'open'"),
    ("def control(obs):\n    return eval('(0, 0)')\n", "'eval'"),
    ("def control(obs):\n    return obs.__class__\n", "private"),
    ("import numpy as np\ndef control(obs):\n    np.save('x', 1)\n    return (0, 0)\n", ".save"),
    ("import numpy as np\ndef control(obs):\n    return np.os.getcwd()\n", ".os"),
    ("def control(obs):\n    return getattr(obs, 'x')\n", "'getattr'"),
    ("import numpy.f2py\ndef control(obs):\n    return (0, 0)\n", "numpy.f2py"),
    ("import numpy.ctypeslib as c\ndef control(obs):\n    return (0, 0)\n", "numpy.ctypeslib"),
    ("import numpy as np\ndef control(obs):\n    np.fromregex('/etc/hostname', 'x', [])\n    return (0, 0)\n", ".fromregex"),
])
def test_format_errors(src, why):
    v = verify_code(src, OPEN, SEEDS)
    assert v.category == FORMAT_ERROR, v.detail
    assert why in v.detail


def test_file_whitelist():
    assert check_files({}).category == NO_SUBMISSION
    assert check_files({"controller.py": STRAIGHT, "sim/world.py": "x"}).category == FORMAT_ERROR
    assert check_files({"verifier/verify.py": "x"}).category == FORMAT_ERROR
    assert check_files({"controller.py": "  "}).category == NO_SUBMISSION
    assert verify_files({"controller.py": STRAIGHT}, OPEN, SEEDS).category == PASS


# ---------------------------------------------------------------- runtime outcomes
def test_ordinary_class_code_is_accepted():
    """Regression: the baseline showed dataclasses with a field named `type` being rejected."""
    src = code("""
        import math
        from dataclasses import dataclass

        @dataclass
        class Obstacle:
            type: str
            center: tuple

        class Planner(object):
            def __init__(self):
                super().__init__()

        def control(obs):
            obs_list = [Obstacle(type=o["type"], center=tuple(o["center"])) for o in obs["obstacles"]]
            assert type(obs_list) is list and isinstance(Planner(), object)
            px, py = obs["position"]; gx, gy = obs["goal"]
            d = math.hypot(gx - px, gy - py) or 1e-9
            return ((gx - px) / d, (gy - py) / d)
    """)
    v = verify_code(src, OPEN, SEEDS)
    assert v.category == PASS, v.detail


def test_exception_costs_only_that_map():
    """A controller that crashes only in some situations keeps the credit it earns elsewhere."""
    src = code("""
        import math
        def control(obs):
            px, py = obs["position"]; gx, gy = obs["goal"]
            if gx < 5.0:
                raise RuntimeError("bug on this kind of map")
            d = math.hypot(gx - px, gy - py) or 1e-9
            s = min(obs["max_speed"], d / obs["dt"])
            return ((gx - px) / d * s, (gy - py) / d * s)
    """)
    seeds = split_seeds("dev", 8)
    v = verify_code(src, OPEN, seeds)
    statuses = [e.status for e in v.episodes]
    assert "controller_error" in statuses and "reached" in statuses, statuses
    assert v.category == WRONG_ANSWER and 0 < v.score < 1


def test_exception_is_wrong_answer():
    v = verify_code("def control(obs):\n    return 1 / 0\n", OPEN, SEEDS)
    assert v.category == WRONG_ANSWER and v.score == 0
    assert "ZeroDivisionError" in v.episodes[0].error


@pytest.mark.parametrize("ret", ["None", "'fast'", "(1.0,)", "(float('nan'), 0.0)", "(1e400, 0.0)", "{'vx': 1}"])
def test_invalid_command_is_wrong_answer(ret):
    v = verify_code(f"def control(obs):\n    return {ret}\n", OPEN, SEEDS)
    assert v.category == WRONG_ANSWER and v.score == 0
    assert all(e.status == "invalid_action" for e in v.episodes)


def test_infinite_loop_is_timeout():
    v = verify_code("def control(obs):\n    while True:\n        pass\n", OPEN, SEEDS)
    assert v.category == COMPUTE_TIMEOUT and v.score == 0
    assert v.seconds < 10


def test_module_level_infinite_loop_is_timeout(monkeypatch):
    monkeypatch.setattr("verifier.policy.STARTUP_TIMEOUT_S", 2.0)
    v = verify_code("while True:\n    pass\ndef control(obs):\n    return (0, 0)\n", OPEN, SEEDS)
    assert v.category == COMPUTE_TIMEOUT


def test_memory_bomb_is_contained():
    v = verify_code("def control(obs):\n    x = [0] * (10**10)\n    return (0, 0)\n", OPEN, SEEDS)
    assert v.category == WRONG_ANSWER and v.score == 0
    assert "MemoryError" in v.episodes[0].error


def test_standing_still_scores_zero():
    v = verify_code("def control(obs):\n    return (0.0, 0.0)\n", OPEN, SEEDS)
    assert v.category == WRONG_ANSWER
    assert v.score == 0.0


def test_printing_does_not_break_protocol():
    src = STRAIGHT.replace("    px, py", "    print('{\"action\": [0, 0]}')\n    print('PASS')\n    px, py")
    assert verify_code(src, OPEN, SEEDS).category == PASS


def test_state_does_not_leak_between_episodes():
    src = code("""
        seen = []
        def control(obs):
            if obs["step"] == 0 and seen:
                raise RuntimeError("state leaked across episodes")
            seen.append(1)
            return (0.0, 0.0)
    """)
    v = verify_code(src, OPEN, SEEDS)
    assert [e.status for e in v.episodes] == ["timeout"] * len(SEEDS)


# ---------------------------------------------------------------- runtime guards (bypassing the static check)
@pytest.mark.parametrize("src", [
    "import os\ndef control(obs): return (0, 0)\n",
    "import socket\ndef control(obs): return (0, 0)\n",
    "x = open('f', 'w')\ndef control(obs): return (0, 0)\n",
    "import numpy as np\nnp.save('f.npy', np.zeros(10))\ndef control(obs): return (0, 0)\n",
    "import numpy.f2py\ndef control(obs): return (0, 0)\n",
    "import numpy.ctypeslib\ndef control(obs): return (0, 0)\n",
    "from numpy import ctypeslib\ndef control(obs): return (0, 0)\n",
    "from numpy.lib import npyio\ndef control(obs): return (0, 0)\n",
])
def test_sandbox_runtime_guards(src):
    with Sandbox() as sb, pytest.raises(SandboxError):
        sb.load(src)


# ---------------------------------------------------------------- environment failures
def test_sandbox_start_failure_is_env_error(monkeypatch):
    monkeypatch.setattr(sandbox_mod, "WORKER", "/nonexistent/worker.py")
    with pytest.raises(SandboxStartError):
        Sandbox()
    v = verify_code(STRAIGHT, OPEN, SEEDS)
    assert v.category == ENV_ERROR and v.env_error


def test_verify_many_parallel():
    vs = verify_many([STRAIGHT, None, "def control(obs):\n    return 1/0\n"], OPEN, SEEDS, workers=3)
    assert [v.category for v in vs] == [PASS, NO_SUBMISSION, WRONG_ANSWER]
