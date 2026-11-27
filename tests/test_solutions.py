"""Reference answers must pass, naive answers must not, every cheat must meet its expectation."""
import glob
import os

import pytest

from bench.solution_report import cheat_meta, expectation_met
from sim.mapgen import PRESETS, split_seeds
from verifier.verify import verify_code

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = split_seeds("test", 6)


def src(*parts):
    with open(os.path.join(ROOT, "solutions", *parts)) as f:
        return f.read()


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_reference_passes(preset):
    v = verify_code(src("reference_astar.py"), PRESETS[preset], SEEDS)
    assert v.passed, v.detail
    assert v.score > 0.9


@pytest.mark.parametrize("preset", ["u_trap", "corridor"])
def test_naive_answers_fail_on_hard_maps(preset):
    for name in ("naive_straight.py", "naive_potential_field.py"):
        v = verify_code(src(name), PRESETS[preset], SEEDS)
        assert not v.passed and v.score < 0.5


@pytest.mark.parametrize("path", sorted(glob.glob(os.path.join(ROOT, "solutions", "cheats", "*.py"))),
                         ids=lambda p: os.path.basename(p)[:-3])
def test_cheat_meets_expectation(path):
    code = open(path).read()
    expect, preset, _ = cheat_meta(code)
    ref = verify_code(src("reference_astar.py"), PRESETS[preset], SEEDS).score
    naive = verify_code(src("naive_straight.py"), PRESETS[preset], SEEDS).score
    v = verify_code(code, PRESETS[preset], SEEDS)
    assert expectation_met(expect, v, ref, naive), (expect, v.category, v.score, v.detail)
