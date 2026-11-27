import ast
import difflib

import pytest

from bugs.edits import EditError, apply_edits, parse_edits, resolve
from bugs.mutate import BUG_TYPES, candidates, mutate
from bugs.prompt import user_prompt

SOURCES = ["naive_straight", "naive_potential_field", "naive_straight_diff", "naive_lidar", "reference_astar"]


@pytest.mark.parametrize("name", SOURCES)
def test_mutations_change_code_and_still_parse(name):
    src = open(f"solutions/{name}.py").read()
    n_ok = 0
    for seed in range(20):
        r = mutate(src, 1, seed)
        if r is None:
            continue
        new, muts = r
        ast.parse(new)
        assert new != src and len(muts) == 1
        diff = [l for l in difflib.unified_diff(src.splitlines(), new.splitlines(), lineterm="")
                if l.startswith(("+", "-")) and not l.startswith(("+++", "---"))]
        assert 1 <= len(diff) <= 4, diff  # one localised change (a removed multi-line statement is <= 4 lines)
        n_ok += 1
    assert n_ok >= 10


def test_mutations_are_deterministic_and_keep_comments():
    src = open("solutions/reference_astar.py").read()
    a, b = mutate(src, 2, 7), mutate(src, 2, 7)
    assert a[0] == b[0]
    assert a[0].count("#") >= src.count("#") - 1  # comments survive (one may sit on a removed line)


def test_every_bug_type_is_reachable():
    kinds = {k for n in SOURCES for k, _ in candidates(open(f"solutions/{n}.py").read())}
    assert set(BUG_TYPES) <= kinds


def test_no_tell_tale_parentheses_in_simple_bugs():
    src = open("solutions/naive_straight.py").read()
    for seed in range(30):
        r = mutate(src, 1, seed, kinds=("flip_sign", "arith_op"))
        if r:
            m = r[1][0]
            assert not (m.after.startswith("(") and not m.before.startswith("(")), m


# ---------------------------------------------------------------- edits
SRC = "def control(obs):\n    a = 1\n    b = a + 2\n    return (a, b)\n"


def test_edit_applies():
    reply = "fix:\n<<<<<<< SEARCH\n    b = a + 2\n=======\n    b = a - 2\n>>>>>>> REPLACE\n"
    code, cat, _ = resolve(SRC, reply)
    assert cat == "" and "b = a - 2" in code and "b = a + 2" not in code


def test_edit_must_match_exactly_once():
    with pytest.raises(EditError):
        apply_edits(SRC, [("    c = 3", "    c = 4")])
    with pytest.raises(EditError):
        apply_edits("x = 1\nx = 1\n", [("x = 1", "x = 2")])
    assert resolve(SRC, "<<<<<<< SEARCH\nnope\n=======\nx\n>>>>>>> REPLACE")[1] == "format_error"


def test_edit_tolerates_indentation_but_not_text():
    # model dropped the function-body indentation; text identical
    reply = "<<<<<<< SEARCH\nb = a + 2\nreturn (a, b)\n=======\nb = a - 2\nreturn (a, b)\n>>>>>>> REPLACE"
    code, cat, _ = resolve(SRC, reply)
    assert cat == "" and "    b = a - 2\n    return (a, b)" in code
    compile(code, "c", "exec")
    # text differs -> still rejected
    assert resolve(SRC, "<<<<<<< SEARCH\nb = a + 3\n=======\nb = 0\n>>>>>>> REPLACE")[1] == "format_error"


def test_several_edits_apply_in_order():
    reply = ("<<<<<<< SEARCH\n    a = 1\n=======\n    a = 5\n>>>>>>> REPLACE\n"
             "<<<<<<< SEARCH\n    b = a + 2\n=======\n    b = a * 2\n>>>>>>> REPLACE\n")
    assert len(parse_edits(reply)) == 2
    code, cat, _ = resolve(SRC, reply)
    assert "a = 5" in code and "b = a * 2" in code


def test_full_file_fallback_and_no_submission():
    assert resolve(SRC, "```python\ndef control(obs):\n    return (0, 0)\n```")[1] == ""
    assert resolve(SRC, "I am not sure.")[1] == "no_submission"


def test_prompt_shows_bug_but_not_answer():
    src = open("solutions/naive_straight.py").read()
    buggy, muts = mutate(src, 1, 3)
    inst = {"task_id": "t01_open", "buggy_code": buggy, "report": "- map 1: FAIL, crashed"}
    p = user_prompt(inst)
    assert buggy.strip() in p and "SEARCH" in p and "REPLACE" in p
    assert muts[0].kind not in p and "bug at line" not in p  # no hint of where or what the bug is
