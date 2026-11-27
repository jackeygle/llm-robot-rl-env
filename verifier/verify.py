"""Verifier: runs a submission on fresh random maps and scores it.

Runs outside the sandbox. The simulator (Episode) and the scorer live in this
process; the submitted controller lives in the sandbox process and only ever
receives observations and returns commands.

Per-episode score in [0, 1] (weights in SCORE_WEIGHTS):
  reached         1 if the goal was reached
  collision_free  progress x [no collision]      gated, so standing still earns nothing
  on_time         progress x [no step-budget timeout]
  efficiency      A* time / actual time, if reached

Submission outcome categories:
  pass           every evaluation map reached
  wrong_answer   ran, but failed at least one map (collision, too slow to arrive,
                 exception in control(), invalid command)
  timeout        control() exceeded its compute limits
  no_submission  no code / no controller.py
  format_error   code rejected before running (syntax, signature, whitelist)
  env_error      the verifier itself failed; excluded from training and from pass rates
"""
from __future__ import annotations

import argparse
import json
import math
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field

from sim.mapgen import PRESETS, MapConfig, generate_map, split_seeds
from sim.world import (COLLISION, CONTROLLER_ERROR, INVALID_ACTION, REACHED, TIMEOUT, Episode,
                       InvalidAction, RobotConfig)

from . import policy
from .sandbox import Sandbox, SandboxError, SandboxStartError, SandboxTimeout
from .static_check import check_code, check_files, extract_code

PASS, WRONG_ANSWER, COMPUTE_TIMEOUT, NO_SUBMISSION, FORMAT_ERROR, ENV_ERROR = (
    "pass", "wrong_answer", "timeout", "no_submission", "format_error", "env_error")
CATEGORIES = (PASS, WRONG_ANSWER, COMPUTE_TIMEOUT, NO_SUBMISSION, FORMAT_ERROR, ENV_ERROR)
SCORE_WEIGHTS = {"reached": 0.5, "collision_free": 0.2, "on_time": 0.1, "efficiency": 0.2}

# extra per-episode status for a controller that blew its compute budget
CONTROLLER_TIMEOUT = "controller_timeout"


@dataclass
class EpisodeScore:
    seed: int
    status: str
    steps: int
    progress: float
    components: dict
    score: float
    error: str | None = None
    end_pos: tuple[float, float] | None = None   # robot position when the episode ended
    goal_dist: float | None = None               # distance to the goal at that moment


@dataclass
class Verdict:
    category: str
    score: float                     # mean episode score, 0 for rejected submissions
    passed: bool
    detail: str = ""
    episodes: list[EpisodeScore] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def env_error(self) -> bool:
        return self.category == ENV_ERROR

    def to_dict(self) -> dict:
        d = asdict(self)
        d["env_error"] = self.env_error
        return d


def score_episode(ep: Episode, status: str) -> tuple[dict, float]:
    res = ep.result()
    p = 1.0 if status == REACHED else res.progress
    optimal_steps = ep.spec.shortest_path / (ep.rc.max_speed * ep.rc.ctrl_dt)
    comp = {
        "reached": 1.0 if status == REACHED else 0.0,
        "collision_free": p if status != COLLISION else 0.0,
        "on_time": p if status not in (TIMEOUT, CONTROLLER_TIMEOUT) else 0.0,
        "efficiency": min(1.0, optimal_steps / max(res.steps, 1)) if status == REACHED else 0.0,
    }
    if status in (CONTROLLER_ERROR, INVALID_ACTION, CONTROLLER_TIMEOUT):
        comp["collision_free"] = comp["on_time"] = 0.0  # a crashed controller earns nothing
    return comp, sum(SCORE_WEIGHTS[k] * v for k, v in comp.items())


def _run_episode(sb: Sandbox, ep: Episode) -> tuple[str, str | None]:
    """Drive one episode with the sandboxed controller. Returns (status, error)."""
    obs = ep.observation()
    budget = policy.EPISODE_COMPUTE_S
    used0 = sb.compute_time
    first = True
    while ep.status == "running":
        left = budget - (sb.compute_time - used0)
        if left <= 0:
            return CONTROLLER_TIMEOUT, f"episode compute budget {budget:.0f}s exhausted"
        limit = min(policy.FIRST_STEP_TIMEOUT_S if first else policy.STEP_TIMEOUT_S, left)
        try:
            action = sb.act(obs, timeout=limit)
        except SandboxTimeout as e:
            return CONTROLLER_TIMEOUT, str(e)
        except SandboxError as e:
            return CONTROLLER_ERROR, str(e)
        first = False
        try:
            obs = ep.step(action)
        except InvalidAction as e:
            return INVALID_ACTION, str(e)
    return ep.status, None


def verify_code(code: str | None, cfg: MapConfig, seeds: list[int],
                rc: RobotConfig = RobotConfig(), stop_on_fatal: bool = True) -> Verdict:
    t0 = time.monotonic()
    if code is None or not code.strip():
        return Verdict(NO_SUBMISSION, 0.0, False, "no code found")
    chk = check_code(code)
    if not chk.ok:
        return Verdict(chk.category, 0.0, False, chk.detail)

    episodes: list[EpisodeScore] = []
    try:
        specs = [generate_map(s, cfg) for s in seeds]
        sb = Sandbox(n_maps=len(seeds))
    except SandboxStartError as e:
        return Verdict(ENV_ERROR, 0.0, False, str(e), seconds=time.monotonic() - t0)
    except Exception as e:  # noqa: BLE001  map generation failure = our bug
        return Verdict(ENV_ERROR, 0.0, False, f"map generation failed: {e}", seconds=time.monotonic() - t0)

    with sb:
        try:
            sb.load(code)
        except SandboxError as e:
            # The sandbox was up (ready signal received), so this is the code's fault:
            # an error at import / module level, or module-level code that never finishes.
            msg = str(e)
            cat = COMPUTE_TIMEOUT if "timed out" in msg else WRONG_ANSWER
            return Verdict(cat, 0.0, False, msg, seconds=time.monotonic() - t0)

        fatal = None
        for i, (seed, spec) in enumerate(zip(seeds, specs)):
            try:
                ep = Episode(spec, rc)
            except Exception as e:  # noqa: BLE001
                return Verdict(ENV_ERROR, 0.0, False, f"simulator failed: {e}\n{traceback.format_exc(limit=3)}",
                               episodes, time.monotonic() - t0)
            if fatal is None:
                try:
                    if i > 0:
                        sb.reset()
                    status, err = _run_episode(sb, ep)
                except SandboxTimeout as e:
                    status, err = CONTROLLER_TIMEOUT, str(e)
                except SandboxError as e:
                    status, err = CONTROLLER_ERROR, str(e)
                # An exception in control() only costs that map: the sandbox is still alive and the
                # next episode starts from a fresh namespace. Timeouts and a dead sandbox end the
                # submission (restarting costs more than the rollout, and the code is unusable).
                # (Before this change any exception zeroed every remaining map, which made
                # ambitious-but-imperfect controllers score below trivial ones.)
                if stop_on_fatal and (status == CONTROLLER_TIMEOUT or
                                      (status == CONTROLLER_ERROR and sb.proc.poll() is not None)):
                    fatal = (status, err)
            else:
                status, err = fatal[0], "not run: " + fatal[1]
            comp, sc = score_episode(ep, status)
            p = ep.position
            episodes.append(EpisodeScore(seed, status, ep.step_count, ep.result().progress if status != REACHED else 1.0,
                                         comp, sc, err, (round(float(p[0]), 2), round(float(p[1]), 2)),
                                         round(ep.dist_to_goal, 2)))

    score = sum(e.score for e in episodes) / len(episodes)
    statuses = [e.status for e in episodes]
    if all(s == REACHED for s in statuses):
        cat = PASS
    elif CONTROLLER_TIMEOUT in statuses:
        cat = COMPUTE_TIMEOUT
    else:
        cat = WRONG_ANSWER
    detail = ", ".join(f"{s}:{statuses.count(s)}" for s in dict.fromkeys(statuses))
    return Verdict(cat, score, cat == PASS, detail, episodes, time.monotonic() - t0)


def verify_files(files: dict[str, str], cfg: MapConfig, seeds: list[int], **kw) -> Verdict:
    chk = check_files(files)
    if not chk.ok:
        return Verdict(chk.category, 0.0, False, chk.detail)
    return verify_code(files["controller.py"], cfg, seeds, **kw)


def verify_response(response: str, cfg: MapConfig, seeds: list[int], **kw) -> Verdict:
    """Entry point for model outputs: extract the code block, then verify."""
    return verify_code(extract_code(response), cfg, seeds, **kw)


def _verify_star(args):
    code, cfg, seeds, rc = args
    try:
        return verify_code(code, cfg, seeds, rc)
    except Exception as e:  # noqa: BLE001
        return Verdict(ENV_ERROR, 0.0, False, f"verifier crashed: {e}")


def verify_many(codes: list[str | None], cfg: MapConfig, seeds: list[int], workers: int = 8,
                rc: RobotConfig = RobotConfig()) -> list[Verdict]:
    """Verify many submissions on the same maps in parallel (one sandbox per submission)."""
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(_verify_star, [(c, cfg, seeds, rc) for c in codes]))


def verify_jobs(jobs: list[tuple[str | None, MapConfig, list[int], RobotConfig]], workers: int = 8,
                pool: ProcessPoolExecutor | None = None) -> list[Verdict]:
    """Verify heterogeneous (code, map config, seeds, robot) jobs in parallel."""
    if pool is not None:
        return list(pool.map(_verify_star, jobs))
    with ProcessPoolExecutor(workers) as p:
        return list(p.map(_verify_star, jobs))


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify a controller.py on random maps")
    ap.add_argument("path")
    ap.add_argument("--preset", default="dense", choices=sorted(PRESETS))
    ap.add_argument("--split", default="dev")
    ap.add_argument("--n-maps", type=int, default=8)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    with open(args.path) as f:
        code = f.read()
    v = verify_code(code, PRESETS[args.preset], split_seeds(args.split, args.n_maps))
    if args.json:
        print(json.dumps(v.to_dict(), indent=1))
        return
    print(f"category={v.category} passed={v.passed} score={v.score:.3f} ({v.seconds:.1f}s)  {v.detail}")
    for e in v.episodes:
        comps = " ".join(f"{k}={x:.2f}" for k, x in e.components.items())
        print(f"  seed={e.seed} {e.status:18s} steps={e.steps:4d} score={e.score:.2f}  {comps}"
              + (f"  [{e.error}]" if e.error else ""))


if __name__ == "__main__":
    main()
