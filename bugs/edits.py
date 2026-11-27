"""Turn a model reply into a patched controller.py.

Preferred format: SEARCH/REPLACE edit blocks against the buggy file (the submission *is* a diff of
the one whitelisted file). A complete ```python file is also accepted as a fallback.

    <<<<<<< SEARCH
    exact lines from controller.py
    =======
    replacement lines
    >>>>>>> REPLACE

Each SEARCH text must occur exactly once in the current file; blocks are applied in order.
Matching tolerates whitespace the way code-editing agents usually do: exact text first, then
ignoring trailing spaces, then ignoring indentation (the replacement is re-indented to the matched
block). The text itself must still match. (The first baseline showed 539 of 670 rejected edits
differed from the file only in indentation.)
"""
from __future__ import annotations

import re

from verifier.static_check import extract_code

_BLOCK = re.compile(r"<{5,9} ?SEARCH[^\n]*\n(.*?)\n?={5,9}[^\n]*\n(.*?)\n?>{5,9} ?REPLACE", re.S)


class EditError(ValueError):
    pass


def parse_edits(reply: str) -> list[tuple[str, str]]:
    return [(s, r) for s, r in _BLOCK.findall(reply or "")]


def _find_once(src: str, search: str) -> tuple[int, int]:
    n = src.count(search)
    if n == 1:
        i = src.index(search)
        return i, i + len(search)
    # tolerate trailing-whitespace differences line by line
    norm = lambda s: "\n".join(l.rstrip() for l in s.splitlines())  # noqa: E731
    src_lines, s_lines = src.splitlines(keepends=True), norm(search).splitlines()
    hits = []
    for i in range(len(src_lines) - len(s_lines) + 1):
        if [l.rstrip() for l in src_lines[i:i + len(s_lines)]] == s_lines:
            hits.append(i)
    if len(hits) == 1:
        a = sum(len(l) for l in src_lines[:hits[0]])
        b = a + sum(len(l) for l in src_lines[hits[0]:hits[0] + len(s_lines)])
        if src_lines[hits[0] + len(s_lines) - 1].endswith("\n"):
            b -= 1
        return a, b
    raise EditError("SEARCH text not found in controller.py" if not (n or hits)
                    else "SEARCH text matches more than one place in controller.py")


def _indent(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def _find_dedented(src: str, search: str) -> tuple[int, int, str, str]:
    """Unique match ignoring indentation. Returns span and (file indent, search indent) of the first line."""
    s_lines = [l for l in search.splitlines()]
    while s_lines and not s_lines[0].strip():
        s_lines.pop(0)
    while s_lines and not s_lines[-1].strip():
        s_lines.pop()
    if not s_lines:
        raise EditError("empty SEARCH block")
    key = [l.strip() for l in s_lines]
    src_lines = src.splitlines(keepends=True)
    hits = [i for i in range(len(src_lines) - len(key) + 1)
            if [l.strip() for l in src_lines[i:i + len(key)]] == key]
    if len(hits) != 1:
        raise EditError("SEARCH text not found in controller.py" if not hits
                        else "SEARCH text matches more than one place in controller.py")
    i = hits[0]
    a = sum(len(l) for l in src_lines[:i])
    b = a + sum(len(l) for l in src_lines[i:i + len(key)])
    if src_lines[i + len(key) - 1].endswith("\n"):
        b -= 1
    return a, b, _indent(src_lines[i]), _indent(s_lines[0])


def _reindent(text: str, old: str, new: str) -> str:
    out = []
    for line in text.splitlines():
        if line.startswith(old):
            line = new + line[len(old):]
        elif line.strip():
            line = new + line.lstrip()
        out.append(line)
    return "\n".join(out)


def apply_edits(src: str, edits: list[tuple[str, str]]) -> str:
    for search, replace in edits:
        if not search.strip():
            raise EditError("empty SEARCH block")
        try:
            a, b = _find_once(src, search)
        except EditError as exact_err:
            if "more than one" in str(exact_err):
                raise
            a, b, file_ind, search_ind = _find_dedented(src, search)
            replace = _reindent(replace, search_ind, file_ind)
        src = src[:a] + replace + src[b:]
    return src


def resolve(buggy_code: str, reply: str) -> tuple[str | None, str, str]:
    """(patched code or None, category if rejected else "", detail)."""
    edits = parse_edits(reply)
    if edits:
        try:
            return apply_edits(buggy_code, edits), "", f"{len(edits)} edit(s)"
        except EditError as e:
            return None, "format_error", str(e)
    code = extract_code(reply)
    if code:
        return code, "", "full file"
    return None, "no_submission", "no edit blocks and no python code block"
