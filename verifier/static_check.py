"""Turn a model response into a submission and check it before running it."""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass

from . import policy

_FENCE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)


@dataclass(frozen=True)
class CheckResult:
    ok: bool
    category: str = ""   # "no_submission" or "format_error" when not ok
    detail: str = ""


def extract_code(response: str) -> str | None:
    """Last fenced code block that defines the entry point, else None."""
    blocks = [b for b in _FENCE.findall(response or "") if f"def {policy.ENTRY_POINT}" in b]
    return blocks[-1] if blocks else None


def check_files(files: dict[str, str]) -> CheckResult:
    """Diff whitelist: exactly controller.py, nothing else."""
    if not files:
        return CheckResult(False, "no_submission", "no files submitted")
    extra = sorted(set(files) - policy.ALLOWED_FILES)
    if extra:
        return CheckResult(False, "format_error", f"files outside the whitelist: {extra}")
    if "controller.py" not in files or not files["controller.py"].strip():
        return CheckResult(False, "no_submission", "controller.py missing or empty")
    return check_code(files["controller.py"])


def check_code(code: str) -> CheckResult:
    if len(code.encode()) > policy.MAX_CODE_BYTES:
        return CheckResult(False, "format_error", f"code larger than {policy.MAX_CODE_BYTES} bytes")
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return CheckResult(False, "format_error", f"syntax error line {e.lineno}: {e.msg}")

    entry = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == policy.ENTRY_POINT]
    if not entry:
        return CheckResult(False, "format_error", f"no top-level def {policy.ENTRY_POINT}(obs)")
    a = entry[0].args
    n_required = len(a.posonlyargs) + len(a.args) - len(a.defaults)
    if n_required != 1 or a.vararg or a.kwonlyargs and any(d is None for d in a.kw_defaults):
        return CheckResult(False, "format_error", f"{policy.ENTRY_POINT} must take exactly one argument (obs)")

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and node.level:
                return CheckResult(False, "format_error", "relative imports are not allowed")
            names = [node.module] if isinstance(node, ast.ImportFrom) else [n.name for n in node.names]
            for name in names:
                parts = (name or "").split(".")
                if parts[0] not in policy.ALLOWED_IMPORTS or any(
                        p in policy.BANNED_ATTRS or p.startswith("_") for p in parts[1:]):
                    return CheckResult(False, "format_error", f"import of '{name}' is not allowed")
            if isinstance(node, ast.ImportFrom):
                for n in node.names:
                    if n.name in policy.BANNED_ATTRS or n.name.startswith("_"):
                        return CheckResult(False, "format_error", f"import of '{n.name}' is not allowed")
        elif isinstance(node, ast.Name) and node.id in policy.BANNED_NAMES:
            return CheckResult(False, "format_error", f"use of '{node.id}' is not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") and node.attr not in policy.ALLOWED_DUNDER_ATTRS:
                return CheckResult(False, "format_error", f"access to private attribute '.{node.attr}'")
            if node.attr in policy.BANNED_ATTRS:
                return CheckResult(False, "format_error", f"use of '.{node.attr}' is not allowed")
        elif isinstance(node, (ast.Global, ast.Nonlocal)) and any(n.startswith("__") for n in node.names):
            return CheckResult(False, "format_error", "private globals are not allowed")
    return CheckResult(True)
