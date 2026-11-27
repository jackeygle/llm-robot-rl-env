"""Throughput of map generation + rollouts, single process and with a process pool.

    python -m bench.speed --episodes 512 --workers 16
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time

from sim.baselines import potential_field
from sim.mapgen import PRESETS, generate_map, split_seeds
from sim.world import Episode, run_episode


def _one(seed_and_preset):
    seed, preset = seed_and_preset
    spec = generate_map(seed, PRESETS[preset])
    res = run_episode(spec, potential_field)
    return res.steps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=512)
    ap.add_argument("--workers", type=int, nargs="+", default=[1, min(16, os.cpu_count() or 1)])
    ap.add_argument("--preset", default="dense")
    args = ap.parse_args()
    jobs = [(s, args.preset) for s in split_seeds("dev", args.episodes)]

    # component timings on a small sample
    specs = []
    t = time.perf_counter()
    for s, p in jobs[:50]:
        specs.append(generate_map(s, PRESETS[p]))
    t_gen = (time.perf_counter() - t) / 50
    t = time.perf_counter()
    for sp in specs:
        Episode(sp)
    t_build = (time.perf_counter() - t) / 50
    t = time.perf_counter()
    steps = sum(run_episode(sp, potential_field).steps for sp in specs)
    t_roll = time.perf_counter() - t

    print(f"preset={args.preset}")
    print(f"map generation (incl. A*)  {t_gen * 1e3:6.1f} ms / map")
    print(f"MuJoCo model build         {t_build * 1e3:6.1f} ms / map")
    print(f"rollout (potential field)  {t_roll / 50 * 1e3:6.1f} ms / episode, "
          f"{steps / t_roll:,.0f} control steps/s, {steps / 50:.0f} steps/episode avg")

    for workers in args.workers:
        t = time.perf_counter()
        if workers == 1:
            total = sum(map(_one, jobs))
        else:
            with mp.get_context("fork").Pool(workers) as pool:
                total = sum(pool.map(_one, jobs, chunksize=4))
        dt = time.perf_counter() - t
        print(f"{args.episodes} episodes end-to-end, {workers:2d} process(es): {dt:6.2f} s "
              f"({args.episodes / dt:6.1f} episodes/s, {total / dt:,.0f} steps/s)")


if __name__ == "__main__":
    main()
