"""Supervised warm-start (LoRA) on verified solutions from rejection sampling.

    python -m rl.train_sft --model Qwen/Qwen3-4B --data data/rs_qwen3-8b/sft.jsonl --out runs/sft_qwen3-4b

The student sees exactly the prompt it gets at evaluation time (non-thinking chat template) and is
trained only on the answer tokens. The LoRA adapter is merged into the base weights at the end, so
GRPO can start from the merged model with a fresh adapter and vLLM can serve it directly.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--max-per-task", type=int, default=24, help="cap so easy tasks do not dominate")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    tok = AutoTokenizer.from_pretrained(args.model)
    rows = [json.loads(l) for l in open(args.data)]
    random.Random(args.seed).shuffle(rows)
    by = defaultdict(list)
    for r in rows:
        if len(by[r["task_id"]]) < args.max_per_task:
            by[r["task_id"]].append(r)
    data = []
    for rs in by.values():
        for r in rs:
            prompt = tok.apply_chat_template(r["messages"], add_generation_prompt=True, tokenize=False,
                                             enable_thinking=False)
            data.append({"prompt": prompt, "completion": r["answer"] + tok.eos_token})
    print("SFT examples per task:", {k: len(v) for k, v in sorted(by.items())}, "total", len(data), flush=True)
    os.makedirs(args.out, exist_ok=True)

    cfg = SFTConfig(output_dir=args.out, num_train_epochs=args.epochs, learning_rate=args.lr,
                    per_device_train_batch_size=4, gradient_accumulation_steps=4, lr_scheduler_type="cosine",
                    warmup_ratio=0.05, logging_steps=5, save_strategy="no", bf16=True,
                    gradient_checkpointing=True, report_to="none", seed=args.seed,
                    completion_only_loss=True, max_length=4096)
    peft_cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=Dataset.from_list(data),
                         processing_class=tok, peft_config=peft_cfg)
    trainer.train()
    adapter = os.path.join(args.out, "adapter")
    trainer.save_model(adapter)
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(os.path.join(args.out, "merged"), safe_serialization=True)
    tok.save_pretrained(os.path.join(args.out, "merged"))
    print("saved", adapter, "and merged model", flush=True)


if __name__ == "__main__":
    main()
