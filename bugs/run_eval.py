"""Evaluate a model on the bug-fixing instances.

    python -m bugs.run_eval --model Qwen/Qwen3-4B --instances data/bugfix/instances.jsonl \
        --splits test,test_newbug,test_newtask --n 8 --out outputs/bugfix/eval/qwen3-4b

A reply is turned into a patched controller.py (bugs/edits.py), then verified on the instance's
hidden maps. "Fixed" = reaches the goal on every hidden map, i.e. the same pass criterion as before.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter, defaultdict

from evaluation.metrics import summarize
from tasks.registry import TASKS_BY_ID
from verifier.verify import Verdict, verify_jobs

from .edits import resolve
from .prompt import messages

SPLITS = ("test", "test_newbug", "test_newtask")


def load(path: str, splits) -> list[dict]:
    with open(path) as f:
        rows = [json.loads(l) for l in f]
    return [r for r in rows if r["split"] in splits]


def generate(model: str, insts: list[dict], args) -> list[dict]:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    llm = LLM(model=model, dtype="bfloat16", max_model_len=args.max_model_len, seed=args.seed,
              gpu_memory_utilization=args.gpu_mem, enable_lora=bool(args.adapter), max_lora_rank=64,
              enforce_eager=True)
    sp = SamplingParams(n=args.n, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                        max_tokens=args.max_tokens, seed=args.seed)
    lora = LoRARequest("adapter", 1, args.adapter) if args.adapter else None
    t0 = time.time()
    outs = llm.chat([messages(i) for i in insts], sp, lora_request=lora, use_tqdm=False,
                    chat_template_kwargs={"enable_thinking": args.thinking})
    recs = [{"id": i["id"], "sample": k, "text": c.text, "n_tokens": len(c.token_ids), "finish_reason": c.finish_reason}
            for i, o in zip(insts, outs) for k, c in enumerate(o.outputs)]
    ntok = sum(r["n_tokens"] for r in recs)
    print(f"generated {len(recs)} replies, {ntok} tokens in {time.time() - t0:.0f}s", flush=True)
    return recs


def score(recs: list[dict], insts: list[dict], workers: int) -> list[dict]:
    by_id = {i["id"]: i for i in insts}
    jobs, pre = [], []
    for r in recs:
        inst = by_id[r["id"]]
        code, cat, detail = resolve(inst["buggy_code"], r["text"])
        t = TASKS_BY_ID[inst["task_id"]]
        pre.append((cat, detail))
        jobs.append((code if not cat else None, t.map_cfg, inst["hidden_seeds"], t.robot))
    t0 = time.time()
    verdicts = verify_jobs(jobs, workers=workers)
    print(f"verified {len(jobs)} replies in {time.time() - t0:.0f}s", flush=True)
    out = []
    for r, (cat, detail), v in zip(recs, pre, verdicts):
        inst = by_id[r["id"]]
        if cat:  # rejected while applying the edit: keep that category, not the verifier's
            v = Verdict(cat, 0.0, False, detail)
        out.append({"task_id": r["id"], "sample": r["sample"], "nav_task": inst["task_id"], "role": inst["split"],
                    "source": inst["source"], "n_bugs": inst["n_bugs"], "bug_kinds": inst["bug_kinds"],
                    "category": v.category, "score": v.score, "passed": v.passed, "detail": v.detail,
                    "answer_form": detail, "n_tokens": r["n_tokens"], "truncated": r["finish_reason"] == "length",
                    "episodes": [e.status for e in v.episodes]})
    return out


def report(scored: list[dict], title: str, n: int) -> tuple[str, dict]:
    ks = tuple(sorted({1, min(8, n), n}))

    def fmt(m):
        return f"{m['value']:.3f} [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}]"
    cols = [f"pass@{k}" for k in ks] + ["mean score", "map success"]
    L = [f"# {title}\n", "| split | instances | replies | " + " | ".join(cols) + " |", "|---|---|---|" + "---|" * len(cols)]
    summ = {}
    groups = [("all", scored)] + [(s, [r for r in scored if r["role"] == s]) for s in SPLITS]
    for name, rs in groups:
        s = summarize(rs, ks=ks, n_boot=1000) if rs else {"n_tasks": 0}
        summ[name] = s
        if s.get("n_tasks"):
            L.append(f"| {name} | {s['n_tasks']} | {s['n_completions']} | "
                     + " | ".join(fmt(s[c]) for c in [f"pass@{k}" for k in ks] + ["mean_score", "map_success"]) + " |")
    L += ["", "Fix rate (pass@1) by group:", "", "| group | value | fixed / replies |", "|---|---|---|"]
    for key in ("source", "n_bugs"):
        g = defaultdict(list)
        for r in scored:
            g[r[key]].append(r)
        for v, rs in sorted(g.items(), key=lambda x: str(x[0])):
            L.append(f"| {key}={v} | {sum(r['passed'] for r in rs) / len(rs):.2f} | {sum(r['passed'] for r in rs)}/{len(rs)} |")
    g = defaultdict(list)
    for r in scored:
        for k in set(r["bug_kinds"]):
            g[k].append(r)
    for v, rs in sorted(g.items()):
        L.append(f"| bug={v} | {sum(r['passed'] for r in rs) / len(rs):.2f} | {sum(r['passed'] for r in rs)}/{len(rs)} |")
    cats = Counter(r["category"] for r in scored)
    forms = Counter(r["answer_form"].split(" ")[-1] if r["answer_form"] else "-" for r in scored)
    L += ["", f"Outcomes: {dict(cats)}", f"Answer form: {dict(forms)}",
          f"Truncated: {sum(r['truncated'] for r in scored)}"]
    return "\n".join(L) + "\n", summ


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--instances", default="data/bugfix/instances.jsonl")
    ap.add_argument("--splits", default=",".join(SPLITS))
    ap.add_argument("--limit", type=int, default=None, help="max instances per split")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 2)))
    ap.add_argument("--out", required=True)
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    insts = load(args.instances, set(args.splits.split(",")))
    if args.limit:
        per = defaultdict(list)
        for i in insts:
            per[i["split"]].append(i)
        insts = [i for v in per.values() for i in v[: args.limit]]
    comp = os.path.join(args.out, "completions.jsonl")
    if args.score_only:
        recs = [json.loads(l) for l in open(comp)]
    else:
        recs = generate(args.model, insts, args)
        with open(comp, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
    scored = score(recs, insts, args.workers)
    with open(os.path.join(args.out, "results.jsonl"), "w") as f:
        for r in scored:
            f.write(json.dumps(r) + "\n")
    title = os.path.basename(args.model) + (" + LoRA" if args.adapter else "") + f" bug-fixing (n={args.n})"
    md, summ = report(scored, title, args.n)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(md)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({"meta": vars(args), **summ}, f, indent=1, default=str)
    print(md)


if __name__ == "__main__":
    main()
