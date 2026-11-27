"""Rejection sampling: collect verified solutions from a teacher model for supervised warm-start.

    python -m rl.rejection_sample --model Qwen/Qwen3-8B --thinking --n 32 --out data/rs_qwen3-8b

Only *train* tasks are sampled, and solutions are verified on a block of train-split maps that
neither GRPO nor evaluation uses, so nothing about the test maps or held-out tasks leaks into the
data. The teacher may think; the stored answer is only the final reply (after </think>), because
the student is trained and evaluated in non-thinking mode.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter

from sim.mapgen import split_seeds
from tasks.prompt import messages
from tasks.registry import TRAIN_TASKS
from verifier.static_check import extract_code
from verifier.verify import verify_jobs

RS_MAP_OFFSET = 5_000_000  # inside the train seed range, far from the GRPO offsets (< 20 000)


def final_answer(text: str) -> str:
    return text.split("</think>", 1)[1].strip() if "</think>" in text else text.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--n", type=int, default=32, help="samples per task")
    ap.add_argument("--n-maps", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--keep", default="pass", choices=["pass", "best"],
                    help="pass: keep solutions that reach the goal on every map; best: also keep the best per task")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 2)))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=args.max_tokens + 2048, seed=0,
              gpu_memory_utilization=0.85)
    sp = SamplingParams(n=args.n, temperature=args.temperature, top_p=0.95 if args.thinking else 0.8,
                        top_k=20, max_tokens=args.max_tokens, seed=0)
    t0 = time.time()
    outs = llm.chat([messages(t) for t in TRAIN_TASKS], sp, use_tqdm=False,
                    chat_template_kwargs={"enable_thinking": args.thinking})
    print(f"generated {sum(len(o.outputs) for o in outs)} samples in {time.time() - t0:.0f}s", flush=True)

    rows, jobs = [], []
    for ti, (t, o) in enumerate(zip(TRAIN_TASKS, outs)):
        seeds = split_seeds("train", args.n_maps, offset=RS_MAP_OFFSET + ti * 1000)
        for i, c in enumerate(o.outputs):
            ans = final_answer(c.text)
            rows.append({"task_id": t.id, "sample": i, "answer": ans, "n_tokens": len(c.token_ids),
                         "finish_reason": c.finish_reason})
            jobs.append((extract_code(ans), t.map_cfg, seeds, t.robot))
    verdicts = verify_jobs(jobs, workers=args.workers)
    for r, v in zip(rows, verdicts):
        r.update(category=v.category, score=v.score, passed=v.passed,
                 reached=sum(e.status == "reached" for e in v.episodes))
    with open(os.path.join(args.out, "all.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    keep = [r for r in rows if r["passed"]]
    if args.keep == "best":
        best = {}
        for r in rows:
            if r["task_id"] not in best or r["score"] > best[r["task_id"]]["score"]:
                best[r["task_id"]] = r
        keep += [r for r in best.values() if not r["passed"] and r["score"] > 0.5]
    with open(os.path.join(args.out, "sft.jsonl"), "w") as f:
        for r in keep:
            t = next(t for t in TRAIN_TASKS if t.id == r["task_id"])
            f.write(json.dumps({"task_id": r["task_id"], "messages": messages(t), "answer": r["answer"],
                                "score": r["score"]}) + "\n")
    per = Counter(r["task_id"] for r in keep)
    print(f"kept {len(keep)} / {len(rows)} solutions")
    for t in TRAIN_TASKS:
        rs = [r for r in rows if r["task_id"] == t.id]
        print(f"  {t.id:20s} passed {sum(r['passed'] for r in rs):3d}/{len(rs)}  "
              f"mean maps reached {sum(r['reached'] for r in rs) / len(rs):.2f}/{args.n_maps}  kept {per.get(t.id, 0)}")


if __name__ == "__main__":
    main()
