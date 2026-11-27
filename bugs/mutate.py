"""Inject realistic bugs into a working controller.

Each operator finds candidate AST nodes, and a mutation rewrites exactly one of them by splicing
new source text into the original file, so comments, blank lines and formatting survive and the
bug looks like a typo a person would make, not machine-generated code.

Bug types:
  flip_sign      a - b  ->  b - a              (direction reversed)
  arith_op       + <-> -,  * <-> /
  compare_op     < <-> >,  <= <-> >=
  min_max        min(...) <-> max(...)
  index_swap     v[0] <-> v[1]                 (x / y mixed up)
  constant       a numeric literal scaled by 10 or 0.1
  bool_op        and <-> or
  atan2_args     atan2(y, x) -> atan2(x, y)
  drop_update    remove a statement that re-assigns an existing variable (e.g. a clamp)
"""
from __future__ import annotations

import ast
import random
from dataclasses import dataclass

BUG_TYPES = ("flip_sign", "arith_op", "compare_op", "min_max", "index_swap", "constant",
             "bool_op", "atan2_args", "drop_update")


@dataclass(frozen=True)
class Mutation:
    kind: str
    line: int
    before: str
    after: str

    def describe(self) -> str:
        return f"{self.kind} at line {self.line}: `{self.before}` -> `{self.after}`"


def _offsets(src: str) -> list[int]:
    starts, pos = [], 0
    for line in src.splitlines(keepends=True):
        starts.append(pos)
        pos += len(line)
    starts.append(pos)
    return starts


def _span(node, starts) -> tuple[int, int]:
    return starts[node.lineno - 1] + node.col_offset, starts[node.end_lineno - 1] + node.end_col_offset


def _in_control_logic(tree) -> set[int]:
    """ids of nodes inside function bodies (skip module-level constants and docstrings)."""
    keep = set()
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef):
            body = fn.body[1:] if (fn.body and isinstance(fn.body[0], ast.Expr)
                                   and isinstance(fn.body[0].value, ast.Constant)) else fn.body
            for stmt in body:
                for n in ast.walk(stmt):
                    keep.add(id(n))
    return keep


def candidates(src: str) -> list[tuple[str, ast.AST]]:
    tree = ast.parse(src)
    inside = _in_control_logic(tree)
    out = []
    assigned_before: set[str] = set()
    for n in ast.walk(tree):
        if id(n) not in inside:
            continue
        if isinstance(n, ast.BinOp):
            if isinstance(n.op, ast.Sub):
                out.append(("flip_sign", n))
            if isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
                out.append(("arith_op", n))
        elif isinstance(n, ast.Compare) and len(n.ops) == 1 and isinstance(n.ops[0], (ast.Lt, ast.Gt, ast.LtE, ast.GtE)):
            out.append(("compare_op", n))
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("min", "max"):
            out.append(("min_max", n))
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "atan2" and len(n.args) == 2:
            out.append(("atan2_args", n))
        elif (isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant)
              and n.slice.value in (0, 1) and isinstance(n.ctx, ast.Load)):
            out.append(("index_swap", n))
        elif (isinstance(n, ast.Constant) and isinstance(n.value, float) and n.value not in (0.0, 1.0)):
            out.append(("constant", n))
        elif isinstance(n, ast.BoolOp):
            out.append(("bool_op", n))
    # statements that overwrite a variable already assigned earlier in the same function
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef):
            continue
        seen: set[str] = set()
        for stmt in ast.walk(fn):
            if isinstance(stmt, (ast.Assign, ast.AugAssign)) and id(stmt) in inside:
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                names = [t.id for t in targets if isinstance(t, ast.Name)]
                if isinstance(stmt, ast.AugAssign) or any(nm in seen for nm in names):
                    out.append(("drop_update", stmt))
                seen.update(names)
    del assigned_before
    return out


def _new_node(kind: str, node: ast.AST, rng: random.Random) -> ast.AST | None:
    """The mutated node (used to check that the spliced text parses to exactly this)."""
    if kind == "flip_sign":
        return ast.BinOp(node.right, ast.Sub(), node.left)
    if kind == "arith_op":
        swap = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Div, ast.Div: ast.Mult}
        return ast.BinOp(node.left, swap[type(node.op)](), node.right)
    return None


def _rewrite(kind: str, node: ast.AST, seg: str, rng: random.Random) -> str | None:
    if kind in ("flip_sign", "arith_op"):
        return ast.unparse(_new_node(kind, node, rng))
    if kind == "compare_op":
        swap = {ast.Lt: ast.Gt, ast.Gt: ast.Lt, ast.LtE: ast.GtE, ast.GtE: ast.LtE}
        return ast.unparse(ast.Compare(node.left, [swap[type(node.ops[0])]()], node.comparators))
    if kind == "min_max":
        return ("max" if node.func.id == "min" else "min") + seg[len(node.func.id):]
    if kind == "atan2_args":
        a, b = node.args
        return f"{ast.unparse(node.func)}({ast.unparse(b)}, {ast.unparse(a)})"
    if kind == "index_swap":
        return f"{ast.unparse(node.value)}[{1 - node.slice.value}]"
    if kind == "constant":
        v = node.value * rng.choice((10.0, 0.1))
        return repr(round(v, 6))
    if kind == "bool_op":
        op = " or " if isinstance(node.op, ast.And) else " and "
        return op.join(f"({ast.unparse(v)})" if isinstance(v, ast.BoolOp) else ast.unparse(v) for v in node.values)
    return None


def mutate_once(src: str, rng: random.Random, kinds: tuple[str, ...] = BUG_TYPES) -> tuple[str, Mutation] | None:
    cands = [(k, n) for k, n in candidates(src) if k in kinds]
    if not cands:
        return None
    kind, node = rng.choice(cands)
    starts = _offsets(src)
    if kind == "drop_update":
        lines = src.splitlines(keepends=True)
        first, last = node.lineno - 1, node.end_lineno - 1
        indent = lines[first][: len(lines[first]) - len(lines[first].lstrip())]
        before = "".join(lines[first:last + 1]).strip()
        new_src = "".join(lines[:first]) + f"{indent}pass\n" + "".join(lines[last + 1:])
        return new_src, Mutation(kind, node.lineno, before.splitlines()[0][:80], "(line removed)")
    a, b = _span(node, starts)
    seg = src[a:b]
    new = _rewrite(kind, node, seg, rng)
    if new is None or new == seg:
        return None
    # Splice without extra parentheses when operator precedence allows it, so the bug is not
    # flagged by tell-tale brackets; check by comparing the re-parsed tree with the intended one.
    target = _new_node(kind, node, rng)
    for text in (new, f"({new})"):
        new_src = src[:a] + text + src[b:]
        try:
            new_tree = ast.parse(new_src)
        except SyntaxError:
            continue
        if target is None or _matches(src, node, target, new_tree):
            return new_src, Mutation(kind, node.lineno, seg[:80], text[:80])
    return None


def _matches(src: str, node: ast.AST, target: ast.AST, new_tree: ast.AST) -> bool:
    """True if new_tree equals the original tree with `node` replaced by `target`."""
    import copy

    class Swap(ast.NodeTransformer):
        def generic_visit(self, n):
            if (getattr(n, "lineno", None), getattr(n, "col_offset", None), getattr(n, "end_col_offset", None),
                    type(n)) == (node.lineno, node.col_offset, node.end_col_offset, type(node)):
                return copy.deepcopy(target)
            return super().generic_visit(n)

    expected = Swap().visit(ast.parse(src))
    return ast.dump(expected) == ast.dump(new_tree)


def mutate(src: str, n_bugs: int, seed: int, kinds: tuple[str, ...] = BUG_TYPES,
           max_tries: int = 50) -> tuple[str, list[Mutation]] | None:
    """Apply n_bugs distinct mutations (deterministic in seed)."""
    rng = random.Random(seed)
    cur, muts = src, []
    tries = 0
    while len(muts) < n_bugs and tries < max_tries:
        tries += 1
        r = mutate_once(cur, rng, kinds)
        if r is None:
            continue
        new, m = r
        if any(m.line == p.line for p in muts):  # one bug per line keeps instances readable
            continue
        cur = new
        muts.append(m)
    return (cur, muts) if len(muts) == n_bugs else None
