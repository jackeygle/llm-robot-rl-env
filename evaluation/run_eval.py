"""Generate controllers with vLLM, verify them, and report pass@k with confidence intervals.

    python -m evaluation.run_eval --model Qwen/Qwen3-1.7B --n 8 --out outputs/eval/qwen3-1.7b
    python -m evaluation.run_eval --model Qwen/Qwen3-1.7B --adapter runs/grpo/final --out ...
    python -m evaluation.run_eval --score-only --out outputs/eval/qwen3-1.7b   # re-score saved completions

Every task is evaluated on the same fixed test-split maps for every sample, so
differences between models come from the models, not from easier maps.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter

from sim.mapgen import split_seeds
from tasks.prompt import messages
from tasks.registry import TASKS, TASKS_BY_ID
from verifier.static_check import extract_code
from verifier.verify import verify_jobs

from .metrics import summarize

TEST_OFFSET = 1000  # test maps for evaluation start here (seeds below are used by unit tests / reports)


def select_tasks(which: str):
    if which == "all":
        return TASKS
    if which in ("train", "heldout"):
        return [t for t in TASKS if t.role == which]
    return [TASKS_BY_ID[i] for i in which.split(",")]


def generate(model: str, tasks, n: int, args) -> list[dict]:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(model=model, dtype="bfloat16", max_model_len=args.max_model_len, seed=args.seed,
              gpu_memory_utilization=args.gpu_mem, enable_lora=bool(args.adapter), max_lora_rank=64,
              enforce_eager=args.eager)
    sp = SamplingParams(n=n, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                        max_tokens=args.max_tokens, seed=args.seed)
    lora = LoRARequest("adapter", 1, args.adapter) if args.adapter else None
    t0 = time.time()
    outs = llm.chat([messages(t) for t in tasks], sp, lora_request=lora,
                    chat_template_kwargs={"enable_thinking": args.thinking}, use_tqdm=False)
    dt = time.time() - t0
    recs = []
    for t, o in zip(tasks, outs):
        for i, c in enumerate(o.outputs):
            recs.append({"task_id": t.id, "sample": i, "text": c.text, "n_tokens": len(c.token_ids),
                         "finish_reason": c.finish_reason})
    ntok = sum(r["n_tokens"] for r in recs)
    print(f"generated {len(recs)} completions, {ntok} tokens in {dt:.0f}s ({ntok / dt:.0f} tok/s)", flush=True)
    return recs


def score(recs: list[dict], n_maps: int | None, workers: int) -> list[dict]:
    jobs = []
    for r in recs:
        t = TASKS_BY_ID[r["task_id"]]
        seeds = split_seeds("test", n_maps or t.n_eval_maps, offset=TEST_OFFSET)
        jobs.append((extract_code(r["text"]), t.map_cfg, seeds, t.robot))
    t0 = time.time()
    verdicts = verify_jobs(jobs, workers=workers)
    print(f"verified {len(jobs)} completions in {time.time() - t0:.0f}s", flush=True)
    out = []
    for r, v in zip(recs, verdicts):
        t = TASKS_BY_ID[r["task_id"]]
        out.append({**{k: r[k] for k in ("task_id", "sample", "n_tokens", "finish_reason")},
                    "role": t.role, "level": t.level, "category": v.category, "score": v.score,
                    "passed": v.passed, "detail": v.detail, "truncated": r["finish_reason"] == "length",
                    "episodes": [e.status for e in v.episodes]})
    return out


def report_md(summary: dict, by_role: dict, title: str, ks=(1, 8)) -> str:
    def fmt(m):
        return f"{m['value']:.3f} [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}]"
    cols = [f"pass@{k}" for k in ks] + ["mean score", "map success"]
    L = [f"# {title}\n", "| subset | tasks | completions | " + " | ".join(cols) + " |", "|---|---|---|" + "---|" * len(cols)]
    for name, s in [("all", summary)] + list(by_role.items()):
        if s.get("n_tasks"):
            vals = [fmt(s[f"pass@{k}"]) for k in ks] + [fmt(s["mean_score"]), fmt(s["map_success"])]
            L.append(f"| {name} | {s['n_tasks']} | {s['n_completions']} | " + " | ".join(vals) + " |")
    L += ["", "95% intervals: two-level bootstrap over tasks and samples. Environment errors are excluded "
          f"(count: {summary['env_error_excluded']}).", "", "## Outcome categories (all completions)", "",
          "| " + " | ".join(summary["categories"]) + " |", "|" + "---|" * len(summary["categories"]),
          "| " + " | ".join(str(v) for v in summary["categories"].values()) + " |", "",
          "## Per task", "", "| task | role | level | " + " | ".join(f"pass@{k}" for k in ks) + " | mean score | map success | passed/n |",
          "|---|---|---|" + "---|" * (len(ks) + 3)]
    for tid, s in summary["per_task"].items():
        t = TASKS_BY_ID[tid]
        L.append(f"| {tid} | {t.role} | {t.level} | " + " | ".join(f"{s[f'pass@{k}']:.2f}" for k in ks)
                 + f" | {s['mean_score']:.2f} | {s['map_success']:.2f} | {s['passed']}/{s['n']} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--adapter", default=None, help="LoRA adapter directory")
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--n-maps", type=int, default=None, help="override maps per task")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 2)))
    ap.add_argument("--out", required=True)
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--eager", action="store_true", help="skip CUDA graph capture (faster start-up)")
    ap.add_argument("--thinking", action="store_true", help="Qwen3 thinking mode (reason before answering)")
    ap.add_argument("--gpu-mem", type=float, default=0.85, help="vLLM gpu_memory_utilization")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    comp_path = os.path.join(args.out, "completions.jsonl")

    tasks = select_tasks(args.tasks)
    if args.score_only:
        with open(comp_path) as f:
            recs = [json.loads(l) for l in f]
    else:
        recs = generate(args.model, tasks, args.n, args)
        with open(comp_path, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")

    scored = score(recs, args.n_maps, args.workers)
    with open(os.path.join(args.out, "results.jsonl"), "w") as f:
        for r in scored:
            f.write(json.dumps(r) + "\n")
    ks = tuple(sorted({1, min(8, args.n), args.n}))
    summary = summarize(scored, ks=ks)
    by_role = {role: summarize([r for r in scored if r["role"] == role], ks=ks) for role in ("train", "heldout")}
    meta = {"model": args.model, "adapter": args.adapter, "n": args.n, "thinking": args.thinking, "temperature": args.temperature,
            "max_tokens": args.max_tokens, "truncated": sum(r["truncated"] for r in scored)}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({"meta": meta, "all": summary, **by_role}, f, indent=1)
    title = (f"{os.path.basename(args.model)}" + (" + LoRA" if args.adapter else "") + (" thinking" if args.thinking else "")
             + f" (n={args.n}, T={args.temperature})")
    md = report_md(summary, by_role, title, ks)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(md)
    print(md)
    print("truncated completions:", meta["truncated"], "| categories:", dict(Counter(r["category"] for r in scored)))


if __name__ == "__main__":
    main()
