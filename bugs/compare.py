"""Before/after comparison for the bug-fixing evaluation (paired over instances).

    python -m bugs.compare outputs/bugfix/eval/baseline/qwen3-8b outputs/bugfix/eval/grpo8b/final --out outputs/bugfix/compare
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np

from evaluation.analyze import paired_delta_ci
from evaluation.metrics import map_success, pass_at_k

from .run_eval import SPLITS


def load(d):
    by = defaultdict(list)
    for l in open(os.path.join(d, "results.jsonl")):
        r = json.loads(l)
        by[r["task_id"]].append(r)
    return by


def p1(rs):
    return pass_at_k(len(rs), sum(r["passed"] for r in rs), 1)


def pk(rs):
    return pass_at_k(len(rs), sum(r["passed"] for r in rs), len(rs))


def ms(rs):
    return float(np.mean([r["score"] for r in rs]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("before")
    ap.add_argument("after")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    A, B = load(a.before), load(a.after)
    common = sorted(set(A) & set(B))
    L = ["# Bug fixing: before vs after GRPO\n", f"before: `{a.before}`  \nafter: `{a.after}`\n",
         "| split | instances | metric | before | after | delta [95% CI] |", "|---|---|---|---|---|---|"]
    for split in ("all",) + SPLITS:
        ids = [i for i in common if split == "all" or A[i][0]["role"] == split]
        sa, sb = {i: A[i] for i in ids}, {i: B[i] for i in ids}
        for name, fn in (("fix rate (pass@1)", p1), ("pass@n", pk), ("mean score", ms), ("map success", map_success)):
            va, vb = np.mean([fn(v) for v in sa.values()]), np.mean([fn(v) for v in sb.values()])
            lo, hi = paired_delta_ci(sa, sb, fn, n_boot=2000)
            L.append(f"| {split} | {len(ids)} | {name} | {va:.3f} | {vb:.3f} | {vb - va:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    L += ["", "| group | before | after |", "|---|---|---|"]
    for key in ("source", "n_bugs"):
        ga, gb = defaultdict(list), defaultdict(list)
        for i in common:
            ga[A[i][0][key]] += A[i]
            gb[A[i][0][key]] += B[i]
        for k in sorted(ga, key=str):
            L.append(f"| {key}={k} | {p1(ga[k]):.2f} | {p1(gb[k]):.2f} |")
    for name, D in (("before", A), ("after", B)):
        c = Counter(r["category"] for i in common for r in D[i])
        tok = np.mean([r["n_tokens"] for i in common for r in D[i]])
        L.append(f"\n{name}: outcomes {dict(c)}, mean reply tokens {tok:.0f}")
    # behavioural diversity: share of instances where all samples got the same score
    for name, D in (("before", A), ("after", B)):
        same = np.mean([len({round(r['score'], 3) for r in D[i]}) == 1 for i in common])
        L.append(f"{name}: instances where every sample scored the same: {same:.0%}")
    text = "\n".join(L) + "\n"
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "compare.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
