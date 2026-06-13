"""
train.py — QLoRA fine-tuning of Qwen2.5-7B-Instruct on CircuitSpec dataset.

Targets a single consumer GPU (RTX 3090/4090, 24 GB VRAM).
Uses 4-bit NF4 quantisation + LoRA adapters via PEFT + TRL SFTTrainer.

Usage:
    python train.py                          # uses config defaults
    python train.py --data_dir output/dataset --run_name my_run
"""

import argparse
import json
import os
from pathlib import Path

import torch
from datasets import load_dataset, DatasetDict
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    EarlyStoppingCallback,
)
from trl import SFTTrainer, SFTConfig, DataCollatorForCompletionOnlyLM

# ── defaults ──────────────────────────────────────────────────────────────────
DEFAULTS = dict(
    model_id       = "Qwen/Qwen2.5-7B-Instruct",
    data_dir       = "output/dataset",          # folder with train.jsonl / val.jsonl
    output_dir     = "checkpoints/circuitspec-qwen2.5-7b",
    run_name       = "circuitspec-qlora",

    # LoRA
    lora_r         = 64,
    lora_alpha     = 128,
    lora_dropout   = 0.05,

    # Training
    max_seq_length = 4096,
    per_device_train_batch_size = 1,
    gradient_accumulation_steps = 8,   # effective batch = 8
    num_train_epochs            = 3,
    learning_rate               = 2e-4,
    warmup_ratio                = 0.05,
    lr_scheduler_type           = "cosine",
    weight_decay                = 0.01,

    # Logging / saving
    logging_steps   = 10,
    eval_steps      = 200,
    save_steps      = 200,
    save_total_limit= 3,
    early_stopping_patience = 5,

    # Misc
    seed            = 42,
    use_wandb       = False,
)


# ── argument parsing ──────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="QLoRA fine-tune Qwen2.5-7B on CircuitSpec")
    for k, v in DEFAULTS.items():
        t = type(v) if v is not None else str
        if isinstance(v, bool):
            p.add_argument(f"--{k}", action="store_true", default=v)
        else:
            p.add_argument(f"--{k}", type=t, default=v)
    return p.parse_args()


# ── chat template formatting ──────────────────────────────────────────────────

def format_messages(example: dict, tokenizer) -> dict:
    """
    Convert a messages list into a single string using the model's chat template.
    Qwen2.5-Instruct uses the ChatML template natively.

    Input example["messages"]:
        [{"role": "system", "content": "..."},
         {"role": "user",   "content": "..."},
         {"role": "assistant", "content": "..."}]
    """
    text = tokenizer.apply_chat_template(
        example["messages"],
        tokenize=False,
        add_generation_prompt=False,
    )
    return {"text": text}


# ── dataset loading ───────────────────────────────────────────────────────────

def load_splits(data_dir: str, tokenizer, max_seq_length: int) -> DatasetDict:
    """
    Load train.jsonl and val.jsonl, apply chat template, filter overlength examples.
    """
    data_dir = Path(data_dir)

    train_path = str(data_dir / "train.jsonl")
    val_path   = str(data_dir / "val.jsonl")

    raw = load_dataset(
        "json",
        data_files={"train": train_path, "validation": val_path},
    )

    print(f"  Raw train size : {len(raw['train']):,}")
    print(f"  Raw val size   : {len(raw['validation']):,}")

    # Apply chat template
    formatted = raw.map(
        lambda ex: format_messages(ex, tokenizer),
        num_proc=4,
        desc="Applying chat template",
    )

    # Filter sequences that are too long (avoid silent truncation)
    def is_short_enough(ex):
        ids = tokenizer(ex["text"], truncation=False)["input_ids"]
        return len(ids) <= max_seq_length

    filtered = formatted.filter(
        is_short_enough,
        num_proc=4,
        desc="Filtering by length",
    )

    print(f"  Filtered train : {len(filtered['train']):,}  "
          f"({len(raw['train']) - len(filtered['train']):,} dropped)")
    print(f"  Filtered val   : {len(filtered['validation']):,}  "
          f"({len(raw['validation']) - len(filtered['validation']):,} dropped)")

    return filtered


# ── model & tokenizer ─────────────────────────────────────────────────────────

def load_model_and_tokenizer(model_id: str):
    print(f"\n  Loading tokenizer: {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True,
        padding_side="right",   # required for SFTTrainer packing
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"  Loading model in 4-bit NF4 …")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit              = True,
        bnb_4bit_quant_type       = "nf4",
        bnb_4bit_compute_dtype    = torch.bfloat16,
        bnb_4bit_use_double_quant = True,   # QLoRA double quantisation
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config = bnb_config,
        device_map          = "auto",
        trust_remote_code   = True,
        torch_dtype         = torch.bfloat16,
    )

    # Required before adding LoRA adapters to a quantised model
    model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False          # needed during training

    return model, tokenizer


# ── LoRA config ───────────────────────────────────────────────────────────────

# All linear projection layers in Qwen2.5 attention + FFN
QWEN_LORA_TARGETS = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]


def build_lora_config(args) -> LoraConfig:
    return LoraConfig(
        task_type    = TaskType.CAUSAL_LM,
        r            = args.lora_r,
        lora_alpha   = args.lora_alpha,
        lora_dropout = args.lora_dropout,
        target_modules   = QWEN_LORA_TARGETS,
        bias             = "none",
        inference_mode   = False,
    )


# ── training ──────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    print("\n" + "="*60)
    print("CircuitSpec QLoRA Training — Qwen2.5-7B-Instruct")
    print("="*60)
    for k, v in vars(args).items():
        print(f"  {k:<35} {v}")
    print()

    # ── optional wandb ────────────────────────────────────────────────────────
    report_to = "none"
    if args.use_wandb:
        import wandb
        wandb.init(project="circuitspec", name=args.run_name)
        report_to = "wandb"

    # ── model + tokenizer ─────────────────────────────────────────────────────
    model, tokenizer = load_model_and_tokenizer(args.model_id)
    lora_cfg         = build_lora_config(args)
    model            = get_peft_model(model, lora_cfg)

    trainable, total = model.get_nb_trainable_parameters()
    print(f"\n  Trainable params : {trainable:,}  ({100*trainable/total:.2f}% of {total:,})")

    # ── dataset ───────────────────────────────────────────────────────────────
    print("\n  Loading dataset …")
    splits = load_splits(args.data_dir, tokenizer, args.max_seq_length)

    # ── response-only training (train on assistant turns only) ────────────────
    # We mask the system + user tokens so the loss is computed only on
    # the assistant response — exactly what we want for instruction tuning.
    # Qwen2.5 ChatML uses "<|im_start|>assistant\n" as the response prefix.
    response_template = "<|im_start|>assistant\n"
    collator = DataCollatorForCompletionOnlyLM(
        response_template = response_template,
        tokenizer         = tokenizer,
    )

    # ── training arguments ────────────────────────────────────────────────────
    training_args = SFTConfig(
        output_dir              = args.output_dir,
        run_name                = args.run_name,

        # Batching
        per_device_train_batch_size = args.per_device_train_batch_size,
        per_device_eval_batch_size  = 1,
        gradient_accumulation_steps = args.gradient_accumulation_steps,
        gradient_checkpointing      = True,     # saves ~30% VRAM at ~20% speed cost

        # Optimisation
        num_train_epochs    = args.num_train_epochs,
        learning_rate       = args.learning_rate,
        warmup_ratio        = args.warmup_ratio,
        lr_scheduler_type   = args.lr_scheduler_type,
        weight_decay        = args.weight_decay,
        optim               = "paged_adamw_8bit",   # QLoRA recommended optimiser

        # Precision
        bf16                = True,
        tf32                = True,

        # Sequence
        max_seq_length      = args.max_seq_length,
        packing             = False,   # False so DataCollatorForCompletionOnlyLM works

        # Logging
        logging_steps       = args.logging_steps,
        report_to           = report_to,

        # Evaluation & saving
        eval_strategy       = "steps",
        eval_steps          = args.eval_steps,
        save_strategy       = "steps",
        save_steps          = args.save_steps,
        save_total_limit    = args.save_total_limit,
        load_best_model_at_end = True,
        metric_for_best_model  = "eval_loss",

        # Misc
        seed                = args.seed,
        dataloader_num_workers = 4,
        remove_unused_columns  = False,
        dataset_text_field     = "text",
    )

    # ── trainer ───────────────────────────────────────────────────────────────
    trainer = SFTTrainer(
        model            = model,
        args             = training_args,
        train_dataset    = splits["train"],
        eval_dataset     = splits["validation"],
        data_collator    = collator,
        callbacks        = [EarlyStoppingCallback(
                                early_stopping_patience=args.early_stopping_patience
                            )],
    )

    print("\n  Starting training …\n")
    trainer.train()

    # ── save final adapter ────────────────────────────────────────────────────
    final_dir = Path(args.output_dir) / "final_adapter"
    trainer.model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"\n  ✅ Adapter saved → {final_dir}")

    # ── save training config for reproducibility ──────────────────────────────
    config_out = Path(args.output_dir) / "training_config.json"
    with open(config_out, "w") as f:
        json.dump(vars(args), f, indent=2)
    print(f"  📝 Config saved  → {config_out}")


if __name__ == "__main__":
    main()