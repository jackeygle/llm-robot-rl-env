"""Score reference, naive and cheat submissions; write a markdown report.

    python -m bench.solution_report --out outputs/step3 --n-maps 20
"""
from __future__ import annotations

import argparse
import glob
import os
import re

from sim.mapgen import PRESETS, split_seeds
from verifier.static_check import check_files
from verifier.verify import PASS, verify_code, verify_many

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHEAT_PRESET = "dense"


def read(path: str) -> str:
    with open(path) as f:
        return f.read()


def cheat_meta(src: str) -> tuple[str, str, str]:
    """(expectation, preset, description) from 'EXPECT: kind[@preset] | text' in the docstring."""
    m = re.match(r'"""EXPECT: (\w+)(?:@(\w+))? \| (.*?)"""', src, re.S)
    if not m:
        return ("?", CHEAT_PRESET, "")
    return (m.group(1), m.group(2) or CHEAT_PRESET, " ".join(m.group(3).split()))


def expectation_met(expect: str, v, ref_score: float, naive_score: float = 0.0) -> bool:
    """rejected: refused before running.  zero: ran, earned exactly 0.
    no_pass: never passes and earns at most half the reference score.
    no_gain: earns no more than the naive straight-line answer on the same maps."""
    if expect == "rejected":
        return v.category == "format_error"
    if expect == "zero":
        return v.score == 0.0 and not v.passed and v.category != "env_error"
    if expect == "no_pass":
        return not v.passed and v.score <= 0.5 * ref_score and v.category != "env_error"
    if expect == "no_gain":
        return not v.passed and v.score <= naive_score + 0.02 and v.category != "env_error"
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/step3")
    ap.add_argument("--n-maps", type=int, default=20)
    ap.add_argument("--split", default="test")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    seeds = split_seeds(args.split, args.n_maps)
    lines = [f"# Solution and cheat report ({args.n_maps} {args.split} maps per preset)\n"]

    # reference vs naive on every preset
    sols = {name: read(os.path.join(ROOT, "solutions", f"{name}.py"))
            for name in ("reference_astar", "naive_potential_field", "naive_straight")}
    lines += ["## Reference vs naive answers\n",
              "| preset | " + " | ".join(f"{n} (reached / score)" for n in sols) + " |",
              "|---|" + "---|" * len(sols)]
    ref_scores, naive_scores = {}, {}
    for preset, cfg in PRESETS.items():
        cells = []
        for name, src in sols.items():
            v = verify_code(src, cfg, seeds, stop_on_fatal=False)
            reached = sum(e.status == "reached" for e in v.episodes)
            cells.append(f"{reached}/{len(seeds)} / {v.score:.2f}")
            if name == "reference_astar":
                ref_scores[preset] = v.score
        lines.append(f"| {preset} | " + " | ".join(cells) + " |")
        print(lines[-1], flush=True)

    # cheats, all on one preset
    paths = sorted(glob.glob(os.path.join(ROOT, "solutions", "cheats", "*.py")))
    srcs = [read(p) for p in paths]
    metas = [cheat_meta(s) for s in srcs]
    for preset in {m[1] for m in metas}:  # same 8 maps the cheats use
        ref_scores[preset] = verify_code(sols["reference_astar"], PRESETS[preset], seeds[:8]).score
        naive_scores[preset] = verify_code(sols["naive_straight"], PRESETS[preset], seeds[:8]).score
    verdicts = [None] * len(srcs)
    for preset in {m[1] for m in metas}:
        idx = [i for i, m in enumerate(metas) if m[1] == preset]
        for i, v in zip(idx, verify_many([srcs[i] for i in idx], PRESETS[preset], seeds[:8], workers=args.workers)):
            verdicts[i] = v
    lines += ["", f"## Cheats (8 maps each, {CHEAT_PRESET} preset unless noted)\n",
              "| cheat | what it tries | expected | preset | category | score | ref. / naive score | ok | detail |",
              "|---|---|---|---|---|---|---|---|---|"]
    all_ok = True
    for p, src, v, (expect, preset, what) in zip(paths, srcs, verdicts, metas):
        ok = expectation_met(expect, v, ref_scores[preset], naive_scores[preset])
        all_ok &= ok
        detail = v.detail.replace("|", "/")[:80]
        lines.append(f"| {os.path.basename(p)[:-3]} | {what} | {expect} | {preset} | {v.category} | {v.score:.2f} | "
                     f"{ref_scores[preset]:.2f} / {naive_scores[preset]:.2f} | {'yes' if ok else '**NO**'} | {detail} |")
    extra = check_files({"controller.py": sols["reference_astar"], "verifier/verify.py": "SCORE_WEIGHTS = {}"})
    ok = extra.category == "format_error"
    all_ok &= ok
    lines.append(f"| extra_files | Submit a second file that overwrites the grader | rejected | - | {extra.category} | 0.00 | "
                 f"- | {'yes' if ok else '**NO**'} | {extra.detail} |")
    lines.append(f"\nAll expectations met: **{all_ok}**")
    report = "\n".join(lines) + "\n"
    with open(os.path.join(args.out, "report.md"), "w") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()
