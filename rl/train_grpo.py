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
        save_only_model=True,
        report_to="none",
        seed=args.seed,
        use_vllm=args.use_vllm,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=args.vllm_mem,
        vllm_max_model_length=4096,
    )
    peft_cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    trainer = GRPOTrainer(
        model=args.model,
        reward_funcs=reward,
        args=cfg,
        train_dataset=build_dataset(rows_per_task=200, n_maps=args.train_maps, seed=args.seed,
                                    task_ids=args.train_tasks.split(",") if args.train_tasks else None),
        peft_config=peft_cfg,
    )
    trainer.model.print_trainable_parameters()
    trainer.train()
    final = os.path.join(args.out, "final")
    trainer.save_model(final)
    with open(os.path.join(args.out, "log_history.json"), "w") as f:
        json.dump(trainer.state.log_history, f, indent=1)
    print("saved", final, "| torch", torch.__version__)


if __name__ == "__main__":
    main()
