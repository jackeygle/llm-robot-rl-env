"""Score the reference and naive answers on every task (test-split maps).

    python -m tasks.evaluate_solutions --n-maps 20 --out outputs/step4
"""
from __future__ import annotations

import argparse
import os

from sim.mapgen import split_seeds
from verifier.verify import verify_jobs

from .registry import TASKS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def src(name):
    with open(os.path.join(ROOT, "solutions", name)) as f:
        return f.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-maps", type=int, default=20)
    ap.add_argument("--out", default="outputs/step4")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    seeds = split_seeds("test", args.n_maps)
    names = {"reference": "reference_astar.py", "naive_straight": None, "naive_potential_field": "naive_potential_field.py"}
    jobs, keys = [], []
    for t in TASKS:
        for k, f in names.items():
            if f is None:
                f = "naive_straight_diff.py" if t.robot.drive == "diff" else "naive_straight.py"
            if k == "naive_potential_field" and t.robot.drive == "diff":
                continue
            jobs.append((src(f), t.map_cfg, seeds, t.robot))
            keys.append((t.id, k))
    res = dict(zip(keys, verify_jobs(jobs, workers=args.workers)))
    lines = [f"# Tasks: reference vs naive ({args.n_maps} test maps each; reached / mean score)\n",
             "| task | level | role | drive | reference | naive straight | naive potential field |",
             "|---|---|---|---|---|---|---|"]
    for t in TASKS:
        cells = []
        for k in names:
            v = res.get((t.id, k))
            cells.append("-" if v is None else f"{sum(e.status == 'reached' for e in v.episodes)}/{len(seeds)} / {v.score:.2f}")
        lines.append(f"| {t.id} | {t.level} | {t.role} | {t.robot.drive} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(args.out, "tasks_table.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
