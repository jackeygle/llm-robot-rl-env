"""GRPO reward: run every completion through the verifier on fresh train-split maps.

* reward = verifier score in [0, 1] (partial credit, see verifier/verify.py)
* environment errors must not teach the model anything, so their reward is
  replaced by the mean reward of the other completions for the same prompt:
  the advantage becomes ~0 and the sample drops out of the policy gradient
  (with beta = 0 there is no KL term either)
* per-step statistics (pass rate, outcome categories, verify time) go to a CSV
"""
from __future__ import annotations

import csv
import json
import multiprocessing as mp
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

from sim.mapgen import split_seeds
from tasks.registry import TASKS_BY_ID
from verifier.static_check import extract_code
from verifier.verify import CATEGORIES, ENV_ERROR, verify_jobs


class VerifierReward:
    __name__ = "verifier_score"

    def __init__(self, n_maps: int, workers: int, log_path: str):
        self.n_maps = n_maps
        # spawn, not fork: the trainer process holds CUDA state and threads
        self.pool = ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"))
        self.log_path = log_path
        self.calls = 0
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["call", "n", "mean_reward", "pass_rate", "verify_s", *CATEGORIES])

    def __call__(self, prompts, completions, task_id, map_offset, uid, **kw) -> list[float]:
        texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
        jobs = []
        for text, tid, off in zip(texts, task_id, map_offset):
            t = TASKS_BY_ID[tid]
            jobs.append((extract_code(text), t.map_cfg, split_seeds("train", self.n_maps, offset=int(off)), t.robot))
        t0 = time.time()
        verdicts = verify_jobs(jobs, pool=self.pool)
        dt = time.time() - t0

        rewards: list[float | None] = [None if v.category == ENV_ERROR else float(v.score) for v in verdicts]
        groups = defaultdict(list)
        for i, g in enumerate(uid):
            groups[g].append(i)
        for idx in groups.values():
            ok = [rewards[i] for i in idx if rewards[i] is not None]
            fill = sum(ok) / len(ok) if ok else 0.0
            for i in idx:
                if rewards[i] is None:
                    rewards[i] = fill

        self.calls += 1
        per_task = defaultdict(lambda: {"n": 0, "pass": 0, "reward": 0.0, "none": 0})
        for tid, v, r in zip(task_id, verdicts, rewards):
            d = per_task[tid]
            d["n"] += 1
            d["pass"] += int(v.passed)
            d["reward"] += r
            d["none"] += int(v.category == "no_submission")
        with open(self.log_path.replace(".csv", "_tasks.jsonl"), "a") as f:
            f.write(json.dumps({"call": self.calls, "tasks": per_task}) + "\n")
        cats = Counter(v.category for v in verdicts)
        n = len(verdicts)
        with open(self.log_path, "a", newline="") as f:
            csv.writer(f).writerow([self.calls, n, f"{sum(rewards) / n:.4f}",
                                    f"{sum(v.passed for v in verdicts) / n:.4f}", f"{dt:.1f}",
                                    *[cats.get(c, 0) for c in CATEGORIES]])
        return rewards
