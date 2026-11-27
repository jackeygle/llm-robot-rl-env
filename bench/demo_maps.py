"""Render example maps for every preset with both baseline controllers.

    python -m bench.demo_maps --out outputs/step1
"""
from __future__ import annotations

import argparse
import os
from collections import Counter

from sim.baselines import go_straight, potential_field
from sim.mapgen import PRESETS, generate_map, split_seeds
from sim.render import save_gif, save_grid
from sim.world import run_episode


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/step1")
    ap.add_argument("--per-preset", type=int, default=2)
    ap.add_argument("--n-stats", type=int, default=100)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for name, cfg in PRESETS.items():
        for seed in split_seeds("dev", args.per_preset):
            spec = generate_map(seed, cfg)
            rows.append((spec, f"{name}  seed={seed - split_seeds('dev', 1)[0]}  A*={spec.shortest_path:.1f}m",
                         [("straight", run_episode(spec, go_straight)),
                          ("pot.field", run_episode(spec, potential_field))]))
    save_grid(rows, os.path.join(args.out, "maps_baselines.png"), ncols=4)

    for name in ("dense", "u_trap", "corridor"):
        spec = generate_map(split_seeds("dev", 1)[0], PRESETS[name])
        res = run_episode(spec, potential_field)
        save_gif(spec, res, os.path.join(args.out, f"episode_{name}_potential_field.gif"),
                 title=f"{name} / potential field")

    print(f"| preset | straight reached | pot.field reached | pot.field outcomes (n={args.n_stats}) |")
    print("|---|---|---|---|")
    for name, cfg in PRESETS.items():
        specs = [generate_map(s, cfg) for s in split_seeds("dev", args.n_stats)]
        a = Counter(run_episode(s, go_straight).status for s in specs)
        b = Counter(run_episode(s, potential_field).status for s in specs)
        n = len(specs)
        print(f"| {name} | {a['reached'] / n:.0%} | {b['reached'] / n:.0%} | {dict(b)} |")


if __name__ == "__main__":
    main()
