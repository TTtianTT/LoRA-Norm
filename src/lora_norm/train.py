"""Train a LoRA adapter with chat-template supervised fine-tuning.

    accelerate launch -m lora_norm.train \
        --base_model meta-llama/Llama-3.1-8B-Instruct --task math \
        --output_dir runs/llama31-math/seed42 --num_train_epochs 3 --bf16

Examples are rendered with the tokenizer's chat template and only the
assistant response is supervised.
"""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path
from typing import Any

DEFAULT_TARGET_MODULES = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LoRA supervised fine-tuning with chat templates.")

    parser.add_argument("--base_model", type=str, required=True, help="Hugging Face model id or local path.")
    parser.add_argument("--task", type=str, required=True, choices=["code", "math", "if"])
    parser.add_argument("--output_dir", type=str, required=True, help="Where to write the adapter and logs.")
    parser.add_argument(
        "--dataset_path",
        type=str,
        default=None,
        help="Optional local .json/.jsonl/.parquet file or directory used instead of the Hub dataset.",
    )
    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=None,
        help="If set, keep this many examples after a deterministic shuffle.",
    )
    parser.add_argument("--dataset_seed", type=int, default=42, help="Seed of the subsampling shuffle.")

    # Training budget
    budget = parser.add_mutually_exclusive_group(required=True)
    budget.add_argument("--num_train_epochs", type=float, default=None)
    budget.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--per_device_train_batch_size", type=int, default=16)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)

    # Optimization
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr_scheduler_type", type=str, default="cosine")
    parser.add_argument(
        "--min_lr_ratio",
        type=float,
        default=None,
        help="Final LR as a fraction of --lr; requires --lr_scheduler_type cosine_with_min_lr.",
    )
    parser.add_argument("--warmup_steps", type=int, default=0)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Max gradient norm.")

    # Sequence / precision / reproducibility
    parser.add_argument("--max_seq_len", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--bf16", action="store_true")
    precision.add_argument("--fp16", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument(
        "--chat_template_mode",
        type=str,
        default="auto",
        choices=["auto", "thinking", "non_thinking"],
        help="Thinking mode passed to tokenizer.apply_chat_template (use non_thinking for Qwen3).",
    )

    # Checkpointing / logging
    parser.add_argument("--save_strategy", choices=["no", "steps", "epoch"], default="epoch")
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--save_total_limit", type=int, default=None)
    parser.add_argument("--logging_steps", type=int, default=10)

    # LoRA
    parser.add_argument("--r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--target_modules",
        type=str,
        default=DEFAULT_TARGET_MODULES,
        help="Comma-separated module names, or 'all' for every linear layer except the output head.",
    )
    return parser


def _min_lr_scheduler_kwargs(lr_scheduler_type: str, min_lr_ratio: float | None) -> dict[str, float]:
    """Name the min-LR argument the way the installed transformers version expects it."""
    if min_lr_ratio is None:
        return {}
    if lr_scheduler_type != "cosine_with_min_lr":
        raise ValueError("--min_lr_ratio requires --lr_scheduler_type cosine_with_min_lr.")
    from transformers.optimization import get_cosine_with_min_lr_schedule_with_warmup

    params = inspect.signature(get_cosine_with_min_lr_schedule_with_warmup).parameters
    for name in ("min_lr_rate", "min_lr_ratio"):
        if name in params:
            return {name: min_lr_ratio}
    raise RuntimeError("The installed transformers version does not support a relative minimum LR.")


def load_train_dataset(args: argparse.Namespace, logger: Any):
    """Load, validate, subsample and structure the task's training split."""
    from lora_norm.data.registry import get_task_plugin

    task = get_task_plugin(args.task)
    dataset = task.load("train", dataset_path=args.dataset_path)

    def is_valid(example: dict[str, Any]) -> bool:
        try:
            task.format_example(example)
            return True
        except ValueError:
            return False

    before = len(dataset)
    dataset = dataset.filter(is_valid, desc=f"Filtering invalid {args.task} examples")
    if len(dataset) == 0:
        raise RuntimeError(f"All {args.task} examples were filtered out; check the dataset fields.")
    logger.info("Kept %d/%d valid %s examples.", len(dataset), before, args.task)

    if args.max_train_samples is not None and len(dataset) > args.max_train_samples:
        dataset = dataset.shuffle(seed=args.dataset_seed).select(range(args.max_train_samples))
        logger.info("Subsampled to %d examples with dataset_seed=%d.", len(dataset), args.dataset_seed)

    return dataset.map(
        task.format_example,
        remove_columns=dataset.column_names,
        desc=f"Structuring {args.task} examples",
    )


def tokenize_dataset(dataset, tokenizer: Any, args: argparse.Namespace, logger: Any):
    """Render chat templates, mask the prompt, and drop examples left without supervision."""
    from lora_norm.data.chat_sft import format_sft_debug_sample, preprocess_chat_example

    dataset = dataset.map(
        lambda example: preprocess_chat_example(
            tokenizer=tokenizer,
            example=example,
            max_seq_len=args.max_seq_len,
            chat_template_mode=args.chat_template_mode,
        ),
        remove_columns=dataset.column_names,
        desc="Applying chat template",
    )

    before = len(dataset)
    dataset = dataset.filter(
        lambda example: example["supervised_token_count"] > 0,
        desc="Dropping examples truncated before the response",
    )
    if len(dataset) == 0:
        raise RuntimeError("No training example keeps supervised response tokens after truncation.")
    logger.info("Prepared %d tokenized examples (%d dropped by truncation).", len(dataset), before - len(dataset))
    logger.info("\n%s", format_sft_debug_sample(tokenizer, dataset[0]))

    return dataset.select_columns(["input_ids", "attention_mask", "labels"])


def main() -> None:
    args = build_arg_parser().parse_args()

    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    from lora_norm.data.chat_sft import CompletionOnlyDataCollator, ensure_chat_template
    from lora_norm.utils import is_rank0, save_json, seed_everything, setup_logging

    output_dir = str(Path(args.output_dir))
    logger = setup_logging(output_dir)
    logger.info("Training LoRA: base_model=%s task=%s seed=%d", args.base_model, args.task, args.seed)
    scheduler_kwargs = _min_lr_scheduler_kwargs(args.lr_scheduler_type, args.min_lr_ratio)
    if is_rank0():
        save_json(Path(output_dir) / "run_args.json", vars(args))

    seed_everything(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    ensure_chat_template(tokenizer, args.base_model)

    train_dataset = tokenize_dataset(load_train_dataset(args, logger), tokenizer, args, logger)

    if args.bf16:
        dtype = torch.bfloat16
    elif args.fp16:
        dtype = torch.float16
    else:
        dtype = torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=dtype, low_cpu_mem_usage=True)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        model.config.use_cache = False

    target_modules: list[str] | str = [name.strip() for name in args.target_modules.split(",") if name.strip()]
    if target_modules == ["all"]:
        target_modules = "all-linear"
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=target_modules,
        ),
    )
    model.print_trainable_parameters()

    training_kwargs: dict[str, Any] = dict(
        output_dir=output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.lr,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        adam_beta1=args.adam_beta1,
        adam_beta2=args.adam_beta2,
        max_grad_norm=args.grad_clip,
        logging_steps=args.logging_steps,
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        bf16=args.bf16,
        fp16=args.fp16,
        seed=args.seed,
        data_seed=args.seed,
        report_to=[],
        ddp_find_unused_parameters=False,
        remove_unused_columns=False,
    )
    if args.max_steps is not None:
        training_kwargs["max_steps"] = args.max_steps
    else:
        training_kwargs["num_train_epochs"] = args.num_train_epochs
    if scheduler_kwargs:
        training_kwargs["lr_scheduler_kwargs"] = scheduler_kwargs

    trainer = Trainer(
        model=model,
        args=TrainingArguments(**training_kwargs),
        train_dataset=train_dataset,
        data_collator=CompletionOnlyDataCollator(tokenizer, pad_to_multiple_of=8),
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    if is_rank0():
        logger.info("Saving adapter and tokenizer to %s", output_dir)
        trainer.save_model(output_dir)
        tokenizer.save_pretrained(output_dir)


if __name__ == "__main__":
    main()
