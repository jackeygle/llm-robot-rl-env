"""Generate bug-fixing task instances.

    python -m bugs.generate --out data/bugfix --workers 32

For every (navigation task, working controller) pair the generator injects 1-3 bugs, then keeps an
instance only if, on the same maps,
  * the original controller reaches the goal on every visible and hidden map, and
  * the buggy controller fails at least one visible map (so the test log shows a failure) and at
    least one hidden map (so the bug matters where the fix is scored).
Visible maps come from the dev seed range; hidden maps from test (evaluation) or train (rewards).

Splits:
  train         bug types and navigation tasks that training may use
  test          same kinds, other instances and maps
  test_newbug   bug types never used in training (index_swap, bool_op)
  test_newtask  navigation tasks held out from training (t03, t10, t14, t17)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter

from sim.mapgen import split_seeds
from tasks.registry import TASKS, TASKS_BY_ID
from verifier.verify import verify_jobs

from .mutate import BUG_TYPES, mutate
from .prompt import failure_report

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HELDOUT_BUGS = ("index_swap", "bool_op")
TRAIN_BUGS = tuple(k for k in BUG_TYPES if k not in HELDOUT_BUGS)

# working controllers and the tasks they solve reliably
SOURCES = {
    "straight": ("naive_straight.py", ["t01_open", "t02_side_obstacles"]),
    "straight_diff": ("naive_straight_diff.py", ["t16_diff_open"]),
    "potential_field": ("naive_potential_field.py", ["t01_open", "t02_side_obstacles", "t05_sparse",
                                                      "t11_limited_sparse", "t03_small_blocker"]),
    "lidar": ("naive_lidar.py", ["t01_open", "t02_side_obstacles", "t05_sparse"]),
    "astar": ("reference_astar.py", [t.id for t in TASKS]),
}
N_VISIBLE, N_HIDDEN = 2, 8


def _h(s: str) -> int:
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


def plan(n_per_pair: int, seed: int, j_start: int = 0) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for src_name, (fname, task_ids) in SOURCES.items():
        code = open(os.path.join(ROOT, "solutions", fname)).read()
        for tid in task_ids:
            heldout_task = TASKS_BY_ID[tid].role == "heldout"
            for j in range(j_start, j_start + n_per_pair):
                n_bugs = rng.choice((1, 1, 1, 2, 2, 3))
                newbug = rng.random() < 0.2
                kinds = HELDOUT_BUGS if newbug else TRAIN_BUGS
                r = mutate(code, n_bugs, seed=_h(f"{src_name}/{tid}/{j}/{seed}"), kinds=kinds)
                if r is None:
                    continue
                buggy, muts = r
                iid = f"{src_name}/{tid}/{j}"
                if heldout_task:
                    split = "test_newtask"
                elif newbug:
                    split = "test_newbug"
                else:
                    split = "test" if _h(iid) % 5 == 0 else "train"
                k = _h(iid) % 1_000_000
                out.append({"id": iid, "task_id": tid, "source": src_name, "split": split, "n_bugs": n_bugs,
                            "bugs": [m.describe() for m in muts], "bug_kinds": [m.kind for m in muts],
                            "original_code": code, "buggy_code": buggy,
                            "visible_seeds": split_seeds("dev", N_VISIBLE, offset=100_000 + k * N_VISIBLE),
                            "hidden_seeds": split_seeds("test", N_HIDDEN, offset=100_000 + k * N_HIDDEN)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/bugfix")
    ap.add_argument("--n-per-pair", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--j-start", type=int, default=0, help="first instance index per pair (for disjoint shards)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 2)))
    args = ap.parse_args()
    cands = plan(args.n_per_pair, args.seed, args.j_start)
    print(f"{len(cands)} candidate instances", flush=True)

    jobs = []
    for c in cands:
        t = TASKS_BY_ID[c["task_id"]]
        seeds = c["visible_seeds"] + c["hidden_seeds"]
        jobs.append((c["original_code"], t.map_cfg, seeds, t.robot))
        jobs.append((c["buggy_code"], t.map_cfg, seeds, t.robot))
    verdicts = verify_jobs(jobs, workers=args.workers)

    kept, why = [], Counter()
    for i, c in enumerate(cands):
        orig, bug = verdicts[2 * i], verdicts[2 * i + 1]
        if not all(e.status == "reached" for e in orig.episodes):
            why["original fails these maps"] += 1
            continue
        if bug.category in ("format_error", "no_submission", "env_error"):
            why[f"buggy {bug.category}"] += 1
            continue
        vis, hid = bug.episodes[:N_VISIBLE], bug.episodes[N_VISIBLE:]
        if all(e.status == "reached" for e in vis) or all(e.status == "reached" for e in hid):
            why["bug has no visible or no hidden effect"] += 1
            continue
        c["report"] = failure_report([e.__dict__ for e in vis])
        c["buggy_hidden_score"] = sum(e.score for e in hid) / len(hid)
        c["original_hidden_score"] = sum(e.score for e in orig.episodes[N_VISIBLE:]) / N_HIDDEN
        kept.append(c)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "instances.jsonl"), "w") as f:
        for c in kept:
            f.write(json.dumps(c) + "\n")
    print("rejected:", dict(why))
    print("kept:", len(kept), dict(Counter(c["split"] for c in kept)))
    print("by source:", dict(Counter(c["source"] for c in kept)))
    print("by bug kind:", dict(Counter(k for c in kept for k in c["bug_kinds"])))
    print("by n_bugs:", dict(Counter(c["n_bugs"] for c in kept)))


if __name__ == "__main__":
    main()
