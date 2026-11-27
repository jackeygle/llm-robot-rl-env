"""Load controllers for local viewing / rendering (trusted or statically checked code only).

Kept free of rendering side effects (no MUJOCO_GL defaults) so both the interactive viewer and
the offscreen renderer can use it.
"""
from __future__ import annotations

import json

BUGFIX_INSTANCES = "data/bugfix/instances.jsonl"


def load_controller(code: str):
    from verifier.static_check import check_code
    chk = check_code(code)
    if not chk.ok:
        raise SystemExit(f"refusing to run: {chk.detail}")
    ns: dict = {}
    exec(compile(code, "controller.py", "exec"), ns)  # noqa: S102  (statically checked code)
    return ns["control"]


def bugfix_code(instance_id: str, version: str, completions: str | None = None, sample: int = 0,
                instances: str = BUGFIX_INSTANCES) -> tuple[dict, str]:
    """(instance, controller source) for version 'buggy', 'original' or 'model' (model needs completions)."""
    inst = next((r for r in map(json.loads, open(instances)) if r["id"] == instance_id), None)
    if inst is None:
        raise SystemExit(f"unknown instance {instance_id}")
    if version == "buggy":
        return inst, inst["buggy_code"]
    if version == "original":
        return inst, inst["original_code"]
    from bugs.edits import resolve
    reply = next(c["text"] for c in map(json.loads, open(completions))
                 if c["id"] == instance_id and c["sample"] == sample)
    code, cat, detail = resolve(inst["buggy_code"], reply)
    if cat:
        raise SystemExit(f"the model's reply does not apply: {detail}")
    return inst, code
