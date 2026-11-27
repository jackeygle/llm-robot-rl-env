"""Before/after comparison, failure breakdown and training curves.

    python -m evaluation.analyze compare outputs/eval/baseline/qwen3-1.7b outputs/eval/grpo/qwen3-1.7b --out outputs/step6
    python -m evaluation.analyze failures outputs/eval/baseline/qwen3-1.7b --out outputs/step5
    python -m evaluation.analyze curves runs/grpo_qwen3-1.7b --out outputs/step6
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from collections import Counter, defaultdict

import numpy as np

from tasks.registry import TASKS, TASKS_BY_ID
from verifier.verify import ENV_ERROR

from .metrics import map_success, pass_at_k


def load(d: str) -> list[dict]:
    with open(os.path.join(d, "results.jsonl")) as f:
        return [json.loads(l) for l in f]


def by_task(rs):
    out = defaultdict(list)
    for r in rs:
        if r["category"] != ENV_ERROR:
            out[r["task_id"]].append(r)
    return out


def paired_delta_ci(a, b, stat, n_boot=2000, seed=0):
    """95% CI of mean_task(stat(b)) - mean_task(stat(a)), resampling tasks then samples."""
    rng = np.random.default_rng(seed)
    tasks = sorted(set(a) & set(b))
    vals = []
    for _ in range(n_boot):
        ds = []
        for i in rng.choice(len(tasks), len(tasks)):
            ra, rb = a[tasks[i]], b[tasks[i]]
            ds.append(stat([rb[j] for j in rng.choice(len(rb), len(rb))]) - stat([ra[j] for j in rng.choice(len(ra), len(ra))]))
        vals.append(np.mean(ds))
    return [float(x) for x in np.percentile(vals, [2.5, 97.5])]


def p1(rs):
    return pass_at_k(len(rs), sum(r["passed"] for r in rs), 1)


def p8(rs):
    return pass_at_k(len(rs), sum(r["passed"] for r in rs), min(8, len(rs)))


def ms(rs):
    return float(np.mean([r["score"] for r in rs]))


def compare(before: str, after: str, out: str) -> str:
    A, B = by_task(load(before)), by_task(load(after))
    L = [f"# Before vs after GRPO\n", f"before: `{before}`  \nafter: `{after}`\n",
         "| subset | metric | before | after | delta [95% CI] |", "|---|---|---|---|---|"]
    for subset in ("all", "train", "heldout"):
        keep = [t.id for t in TASKS if subset == "all" or t.role == subset]
        a = {k: v for k, v in A.items() if k in keep}
        b = {k: v for k, v in B.items() if k in keep}
        for name, fn in (("pass@1", p1), ("pass@8", p8), ("mean score", ms), ("map success", map_success)):
            va, vb = np.mean([fn(v) for v in a.values()]), np.mean([fn(v) for v in b.values()])
            lo, hi = paired_delta_ci(a, b, fn)
            L.append(f"| {subset} | {name} | {va:.3f} | {vb:.3f} | {vb - va:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    L += ["", "| task | role | level | pass@1 before | pass@1 after | score before | score after | maps reached before | after |",
          "|---|---|---|---|---|---|---|---|---|"]
    for t in TASKS:
        if t.id in A and t.id in B:
            L.append(f"| {t.id} | {t.role} | {t.level} | {p1(A[t.id]):.2f} | {p1(B[t.id]):.2f} | {ms(A[t.id]):.2f} | {ms(B[t.id]):.2f} "
                     f"| {map_success(A[t.id]):.2f} | {map_success(B[t.id]):.2f} |")
    ca = Counter(r["category"] for v in A.values() for r in v)
    cb = Counter(r["category"] for v in B.values() for r in v)
    cats = sorted(set(ca) | set(cb))
    L += ["", "| outcome | before | after |", "|---|---|---|"] + [f"| {c} | {ca.get(c, 0)} | {cb.get(c, 0)} |" for c in cats]
    text = "\n".join(L) + "\n"
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "compare.md"), "w") as f:
        f.write(text)
    _plot_compare(A, B, os.path.join(out, "compare_pass1.png"))
    return text


def _plot_compare(A, B, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ids = [t.id for t in TASKS if t.id in A and t.id in B]
    x = np.arange(len(ids))
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.bar(x - 0.2, [p1(A[i]) for i in ids], 0.4, label="before", color="#9ecae1")
    ax.bar(x + 0.2, [p1(B[i]) for i in ids], 0.4, label="after GRPO", color="#3182bd")
    for k, i in enumerate(ids):
        if TASKS_BY_ID[i].role == "heldout":
            ax.axvspan(k - 0.5, k + 0.5, color="0.92", zorder=0)
    ax.set_xticks(x, [i.split("_", 1)[0] + "\n" + i.split("_", 1)[1] for i in ids], fontsize=7)
    ax.set_ylabel("pass@1")
    ax.set_ylim(0, 1)
    ax.set_title("pass@1 per task (grey = held-out tasks)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


_RULE = re.compile(r"(syntax error|no top-level|exactly one argument|import of '[^']+'|use of '[^']+'|"
                   r"private attribute|larger than|files outside)")


def failures(run: str, out: str, examples: int = 3) -> str:
    rs = load(run)
    with open(os.path.join(run, "completions.jsonl")) as f:
        comps = {(c["task_id"], c["sample"]): c for c in map(json.loads, f)}
    L = [f"# Failure analysis: `{run}`\n"]
    cats = Counter(r["category"] for r in rs)
    L += ["| outcome | count | share |", "|---|---|---|"] + [f"| {c} | {n} | {n / len(rs):.0%} |" for c, n in cats.most_common()]

    wa = [r for r in rs if r["category"] == "wrong_answer"]
    ep = Counter(s for r in wa for s in r["episodes"])
    L += ["", f"## Wrong answers ({len(wa)}): what happened on the maps", "",
          "| episode outcome | maps |", "|---|---|"] + [f"| {k} | {v} |" for k, v in ep.most_common()]
    errs = Counter()
    for r in wa:
        for m in re.findall(r"control\(\) raised (\w+)", r["detail"]):
            errs[m] += 1
    fe = Counter((_RULE.search(r["detail"]) or re.match(r"(.{0,40})", r["detail"])).group(1)
                 for r in rs if r["category"] == "format_error")
    L += ["", "## Format errors by rule", "", "| rule | count |", "|---|---|"] + [f"| {k} | {v} |" for k, v in fe.most_common(10)]
    trunc = sum(r["truncated"] for r in rs)
    ns = [r for r in rs if r["category"] == "no_submission"]
    L += ["", f"Truncated completions (hit max tokens): {trunc}; no_submission among them: "
          f"{sum(r['truncated'] for r in ns)} of {len(ns)}."]
    L += ["", "## Per task outcome mix", "", "| task | pass | wrong | timeout | format | none |", "|---|---|---|---|---|---|"]
    bt = by_task(rs)
    for t in TASKS:
        c = Counter(r["category"] for r in bt.get(t.id, []))
        L.append(f"| {t.id} | {c['pass']} | {c['wrong_answer']} | {c['timeout']} | {c['format_error']} | {c['no_submission']} |")
    L += ["", "## Examples"]
    for cat in ("format_error", "no_submission", "timeout"):
        ex = [r for r in rs if r["category"] == cat][:examples]
        for r in ex:
            text = comps[(r["task_id"], r["sample"])]["text"]
            L += ["", f"**{cat}** ({r['task_id']} #{r['sample']}): {r['detail'][:200]}", "", "```", text[:600].strip(), "```"]
    md = "\n".join(L) + "\n"
    os.makedirs(out, exist_ok=True)
    name = os.path.basename(os.path.normpath(run))
    with open(os.path.join(out, f"failures_{name}.md"), "w") as f:
        f.write(md)
    return md


def curves(run_dir: str, out: str) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(os.path.join(run_dir, "reward_log.csv"))))
    step = np.arange(1, len(rows) + 1)
    rew = np.array([float(r["mean_reward"]) for r in rows])
    pr = np.array([float(r["pass_rate"]) for r in rows])

    def smooth(y, k=10):
        return np.convolve(y, np.ones(k) / k, mode="valid") if len(y) >= k else y

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    axes[0].plot(step, rew, color="#9ecae1", lw=0.8)
    axes[0].plot(step[len(step) - len(smooth(rew)):], smooth(rew), color="#08519c")
    axes[0].set_title("mean reward per generation batch")
    axes[1].plot(step, pr, color="#a1d99b", lw=0.8)
    axes[1].plot(step[len(step) - len(smooth(pr)):], smooth(pr), color="#006d2c")
    axes[1].set_title("pass rate (train maps)")
    cats = ["pass", "wrong_answer", "timeout", "no_submission", "format_error"]
    tot = np.array([[int(r[c]) for c in cats] for r in rows], float)
    tot /= tot.sum(1, keepdims=True)
    axes[2].stackplot(step, tot.T, labels=cats, alpha=0.85)
    axes[2].set_title("outcome mix")
    axes[2].legend(fontsize=6, loc="upper left")
    for ax in axes:
        ax.set_xlabel("generation batch")
    fig.tight_layout()
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "training_curves.png")
    fig.savefig(path, dpi=140)
    plt.close(fig)
    k = min(10, len(rows))
    return (f"batches={len(rows)}  reward first{k}={rew[:k].mean():.3f} last{k}={rew[-k:].mean():.3f}  "
            f"pass first{k}={pr[:k].mean():.3f} last{k}={pr[-k:].mean():.3f}  -> {path}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare"); c.add_argument("before"); c.add_argument("after"); c.add_argument("--out", required=True)
    f = sub.add_parser("failures"); f.add_argument("run"); f.add_argument("--out", required=True)
    g = sub.add_parser("curves"); g.add_argument("run_dir"); g.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "compare":
        print(compare(a.before, a.after, a.out))
    elif a.cmd == "failures":
        print(failures(a.run, a.out))
    else:
        print(curves(a.run_dir, a.out))


if __name__ == "__main__":
    main()
