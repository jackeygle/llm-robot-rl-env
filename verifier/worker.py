"""Sandbox process: runs untrusted controller code, nothing else.

Started as `python -I worker.py` in an empty temp directory with resource limits
(see sandbox.py). It imports nothing from this project and never sees the map
generator, the simulator or the scorer. Protocol: one JSON object per line.

    parent -> {"cmd": "load", "code": "...", "builtins": [...], "imports": [...], "banned": [...]}
    parent -> {"cmd": "reset"}            fresh module namespace for a new episode
    parent -> {"cmd": "act", "obs": {...}}
    child  -> {"ok": true} | {"action": [vx, vy]} | {"error": "..."}

The protocol uses a private duplicate of stdout. fd 1 and fd 2 are pointed at
/dev/null, so anything the controller prints is discarded and cannot forge a
reply or a "PASS" line.
"""
import builtins
import json
import math
import os
import sys
import traceback

_proto_out = os.fdopen(os.dup(1), "w", buffering=1)
_null = os.open(os.devnull, os.O_WRONLY)
os.dup2(_null, 1)
os.dup2(_null, 2)
sys.stdout = sys.stderr = open(os.devnull, "w")

import numpy  # noqa: E402,F401  (preloaded so the first step is not charged for it)


def _reply(obj):
    _proto_out.write(json.dumps(obj) + "\n")


def _make_namespace(code, allowed_builtins, allowed_imports, banned):
    real_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        parts = name.split(".")
        bad = [p for p in parts[1:] + list(fromlist or ()) if p in banned or p.startswith("_")]
        if level != 0 or parts[0] not in allowed_imports or bad:
            raise ImportError(f"import of '{name}' is not allowed")
        return real_import(name, globals, locals, fromlist, level)

    safe = {k: getattr(builtins, k) for k in allowed_builtins if hasattr(builtins, k)}
    safe["__import__"] = guarded_import
    safe["__build_class__"] = builtins.__build_class__
    ns = {"__builtins__": safe, "__name__": "controller"}
    exec(compile(code, "controller.py", "exec"), ns)  # noqa: S102
    fn = ns.get("control")
    if not callable(fn):
        raise TypeError("control is not callable")
    return fn


def _to_jsonable_action(a):
    """Convert numpy / tuple outputs to a list; anything else is passed as-is for the parent to reject."""
    try:
        if hasattr(a, "tolist"):
            a = a.tolist()
        if isinstance(a, (list, tuple)):
            out = []
            for v in a:
                if hasattr(v, "item"):
                    v = v.item()
                if isinstance(v, float) and not math.isfinite(v):
                    v = repr(v)  # JSON has no NaN; parent rejects strings
                out.append(v)
            return out
        return repr(a)
    except Exception as e:  # noqa: BLE001
        return f"<unconvertible {type(a).__name__}: {e}>"


def main():
    _reply({"ready": True})  # interpreter and numpy are up; anything later is the submission's doing
    code = cfg_b = cfg_i = cfg_x = None
    control = None
    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except ValueError:
            _reply({"error": "bad request"})
            continue
        cmd = msg.get("cmd")
        try:
            if cmd == "load":
                code, cfg_b, cfg_i, cfg_x = msg["code"], msg["builtins"], set(msg["imports"]), set(msg["banned"])
                control = _make_namespace(code, cfg_b, cfg_i, cfg_x)
                _reply({"ok": True})
            elif cmd == "reset":
                control = _make_namespace(code, cfg_b, cfg_i, cfg_x)
                _reply({"ok": True})
            elif cmd == "act":
                _reply({"action": _to_jsonable_action(control(msg["obs"]))})
            elif cmd == "exit":
                return
            else:
                _reply({"error": f"unknown cmd {cmd!r}"})
        except BaseException as e:  # noqa: BLE001  (SystemExit etc. from user code too)
            lines = [f.lineno for f in traceback.extract_tb(e.__traceback__) if f.filename == "controller.py"]
            where = f" (controller.py line {lines[-1]})" if lines else ""
            _reply({"error": f"{type(e).__name__}: {e}"[:400] + where})


if __name__ == "__main__":
    main()
