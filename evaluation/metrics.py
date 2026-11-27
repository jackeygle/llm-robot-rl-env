"""pass@k, bootstrap confidence intervals and summaries over scored completions."""
from __future__ import annotations

from collections import Counter, defaultdict
from math import comb

import numpy as np

from verifier.verify import CATEGORIES, ENV_ERROR


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator (Chen et al. 2021): P(at least one of k samples passes) from n samples with c passes."""
    if n < k:
        raise ValueError(f"need n >= k, got n={n}, k={k}")
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def _per_task(records: list[dict]) -> dict[str, list[dict]]:
    by = defaultdict(list)
    for r in records:
        if r["category"] != ENV_ERROR:  # environment failures say nothing about the model
            by[r["task_id"]].append(r)
    return by


def map_success(rs: list[dict]) -> float:
    """Mean over completions of the fraction of evaluation maps reached (0 for code that never ran).

    Finer-grained than pass@k, which needs every map: going from 4/8 to 6/8 maps shows up here."""
    if not rs:
        return float("nan")
    fr = [(sum(e == "reached" for e in r["episodes"]) / len(r["episodes"])) if r.get("episodes") else 0.0 for r in rs]
    return float(np.mean(fr))


def task_stats(rs: list[dict], ks=(1, 8)) -> dict:
    n, c = len(rs), sum(r["passed"] for r in rs)
    out = {"n": n, "passed": c, "mean_score": float(np.mean([r["score"] for r in rs])) if rs else float("nan"),
           "map_success": map_success(rs)}
    for k in ks:
        out[f"pass@{k}"] = pass_at_k(n, c, k) if n >= k else float("nan")
    return out


def bootstrap_ci(by_task: dict[str, list[dict]], stat, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Two-level bootstrap: resample tasks, then samples within each task. Returns a 95% interval."""
    rng = np.random.default_rng(seed)
    tasks = list(by_task)
    vals = []
    for _ in range(n_boot):
        picked = rng.choice(len(tasks), size=len(tasks), replace=True)
        per = []
        for i in picked:
            rs = by_task[tasks[i]]
            per.append(stat([rs[j] for j in rng.choice(len(rs), size=len(rs), replace=True)]))
        vals.append(np.nanmean(per))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def summarize(records: list[dict], ks=(1, 8), n_boot: int = 2000) -> dict:
    by = _per_task(records)
    if not by:
        return {"n_tasks": 0}
    per_task = {t: task_stats(rs, ks) for t, rs in sorted(by.items())}
    summary = {"n_tasks": len(by), "n_completions": sum(len(v) for v in by.values())}
    metrics = {f"pass@{k}": (lambda rs, k=k: task_stats(rs, (k,))[f"pass@{k}"]) for k in ks}
    metrics["mean_score"] = lambda rs: float(np.mean([r["score"] for r in rs]))
    metrics["map_success"] = map_success
    for name, fn in metrics.items():
        point = float(np.nanmean([fn(rs) for rs in by.values()]))
        lo, hi = bootstrap_ci(by, fn, n_boot=n_boot)
        summary[name] = {"value": point, "ci95": [lo, hi]}
    cats = Counter(r["category"] for r in records)
    summary["categories"] = {c: cats.get(c, 0) for c in CATEGORIES}
    summary["env_error_excluded"] = cats.get(ENV_ERROR, 0)
    fails = Counter(r["category"] for r in records if not r["passed"] and r["category"] != ENV_ERROR)
    nf = sum(fails.values()) or 1
    summary["failure_share"] = {c: fails.get(c, 0) / nf for c in CATEGORIES if c not in ("pass", ENV_ERROR)}
    summary["per_task"] = per_task
    return summary
