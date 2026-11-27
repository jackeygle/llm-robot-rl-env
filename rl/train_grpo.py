"""GRPO fine-tuning (LoRA) of a small Qwen3 model on the controller-writing tasks.

    python -m rl.train_grpo --model Qwen/Qwen3-1.7B --out runs/grpo_qwen3-1.7b --max-steps 150

Only "train" tasks are used; each dataset row pairs a task with its own block of
train-split map seeds, so the model is rewarded on many different maps and the
evaluation maps (test split) and held-out tasks are never seen.
"""
from __future__ import annotations

import argparse
import json
import os

from datasets import Dataset

from tasks.prompt import messages
from tasks.registry import TRAIN_TASKS

from .reward import VerifierReward


def build_dataset(rows_per_task: int, n_maps: int, seed: int, task_ids: list[str] | None = None) -> Dataset:
    tasks = [t for t in TRAIN_TASKS if task_ids is None or t.id in task_ids]
    if task_ids is not None:
        unknown = set(task_ids) - {t.id for t in TRAIN_TASKS}
        if unknown:
            raise ValueError(f"not training tasks: {sorted(unknown)}")
    rows = []
    for t in tasks:
        for j in range(rows_per_task):
            uid = f"{t.id}/{j}"
            # map seeds depend on the task's position in the full train list, so a task gets the
            # same training maps whichever subset it is trained in
            rows.append({"prompt": messages(t), "task_id": t.id, "uid": uid,
                         "map_offset": (TRAIN_TASKS.index(t) * rows_per_task + j) * n_maps})
    return Dataset.from_list(rows).shuffle(seed=seed)


def build_bugfix_dataset(path: str, rows_per_inst: int, n_maps: int, seed: int,
                         keep_ids: set[str] | None = None) -> Dataset:
    """Train-split bug instances; each row gets its own train-split maps for the reward."""
    from bugs.prompt import messages as bug_messages
    insts = [json.loads(l) for l in open(path)]
    insts = [i for i in insts if i["split"] == "train" and (keep_ids is None or i["id"] in keep_ids)]
    rows = []
    for k, inst in enumerate(insts):
        for j in range(rows_per_inst):
            rows.append({"prompt": bug_messages(inst), "task_id": inst["task_id"], "uid": f"{inst['id']}/{j}",
                         "buggy_code": inst["buggy_code"],
                         "map_offset": 1_000_000 + (k * rows_per_inst + j) * n_maps})
    print(f"bug-fixing dataset: {len(insts)} train instances x {rows_per_inst} = {len(rows)} rows", flush=True)
    return Dataset.from_list(rows).shuffle(seed=seed)


def n_keep(args) -> int:
    insts = [json.loads(l) for l in open(args.instances)]
    keep = set(open(args.keep_ids).read().split()) if args.keep_ids else None
    return sum(i["split"] == "train" and (keep is None or i["id"] in keep) for i in insts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=150)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--prompts-per-step", type=int, default=8)
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--max-completion", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--train-maps", type=int, default=4, help="maps per reward evaluation")
    ap.add_argument("--use-vllm", action="store_true")
    ap.add_argument("--vllm-mem", type=float, default=0.3)
    ap.add_argument("--save-steps", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-tasks", default=None, help="comma-separated subset of train task ids")
    ap.add_argument("--env", default="nav", choices=["nav", "bugfix"], help="write controllers / fix buggy ones")
    ap.add_argument("--instances", default="data/bugfix/instances.jsonl")
    ap.add_argument("--keep-ids", default=None, help="file with one instance id per line (learnable subset)")
    ap.add_argument("--resumable", action="store_true",
                    help="save optimizer state in checkpoints and resume from the latest one (chunked jobs)")
    args = ap.parse_args()

    import torch
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=1)

    completions_per_step = args.num_generations * args.prompts_per_step
    assert completions_per_step % args.micro_batch == 0
    workers = max(2, int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4)) - 2)
    reward = VerifierReward(args.train_maps, workers, os.path.join(args.out, "reward_log.csv"))

    cfg = GRPOConfig(
        output_dir=args.out,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=5,
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=completions_per_step // args.micro_batch,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion,
        temperature=args.temperature,
        top_p=1.0,
        beta=0.0,
        mask_truncated_completions=True,
        chat_template_kwargs={"enable_thinking": False},
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=1,
        save_steps=args.save_steps,
        save_only_model=not args.resumable,
        save_total_limit=3 if args.resumable else None,
        report_to="none",
        seed=args.seed,
        use_vllm=args.use_vllm,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=args.vllm_mem,
        vllm_max_model_length=8192 if args.env == "bugfix" else 4096,
    )
    peft_cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    trainer = GRPOTrainer(
        model=args.model,
        reward_funcs=reward,
        args=cfg,
        train_dataset=(build_bugfix_dataset(
                           args.instances, n_maps=args.train_maps, seed=args.seed,
                           keep_ids=set(open(args.keep_ids).read().split()) if args.keep_ids else None,
                           rows_per_inst=max(4, -(-args.max_steps * args.prompts_per_step // max(1, n_keep(args)))))
                       if args.env == "bugfix" else
                       build_dataset(rows_per_task=200, n_maps=args.train_maps, seed=args.seed,
                                     task_ids=args.train_tasks.split(",") if args.train_tasks else None)),
        peft_config=peft_cfg,
    )
    trainer.model.print_trainable_parameters()
    import glob
    resume = args.resumable and bool(glob.glob(os.path.join(args.out, "checkpoint-*")))
    print("resuming from latest checkpoint" if resume else "starting from scratch", flush=True)
    trainer.train(resume_from_checkpoint=True if resume else None)
    final = os.path.join(args.out, "final")
    trainer.save_model(final)
    with open(os.path.join(args.out, "log_history.json"), "w") as f:
        json.dump(trainer.state.log_history, f, indent=1)
    print("saved", final, "| torch", torch.__version__)


if __name__ == "__main__":
    main()
