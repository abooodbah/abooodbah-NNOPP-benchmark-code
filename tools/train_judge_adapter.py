"""Train one judge adapter judge adapter with bf16 LoRA."""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from judge_common import ROLE_SPECS, RUN_ID, load_role_dataset, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--workspace-root", default=".")
    parser.add_argument("--model-role", choices=sorted(ROLE_SPECS), required=True)
    parser.add_argument("--base-model-path", required=True)
    parser.add_argument("--output-root", default="artifacts/judge_adapters")
    parser.add_argument("--runtime-root", default="runtime/judge")
    parser.add_argument("--run-id", default=RUN_ID)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--train-batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=110)
    parser.add_argument("--logging-steps", type=int, default=5)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def discover_lora_modules(model: torch.nn.Module) -> list[str]:
    candidate_suffixes = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "out_proj",
    ]
    discovered: set[str] = set()
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        leaf = name.split(".")[-1]
        if leaf in candidate_suffixes:
            discovered.add(leaf)
    if not discovered:
        raise RuntimeError("Unable to discover LoRA target modules from the loaded base model.")
    return sorted(discovered)


@dataclass
class EncodedExample:
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]


class SftDataset(Dataset[EncodedExample]):
    def __init__(self, records: list[dict[str, Any]], tokenizer: Any, max_length: int) -> None:
        self.examples: list[EncodedExample] = []
        eos_id = tokenizer.eos_token_id
        if eos_id is None:
            raise ValueError("Tokenizer must define an eos_token_id.")
        for record in records:
            prompt_ids = tokenizer.encode(record["prompt_text"], add_special_tokens=True)
            completion_ids = tokenizer.encode(record["completion_text"], add_special_tokens=False)
            input_ids = prompt_ids + completion_ids + [eos_id]
            if len(input_ids) > max_length:
                raise ValueError(
                    f"Example {record['example_id']} length {len(input_ids)} exceeds max_length={max_length}."
                )
            labels = ([-100] * len(prompt_ids)) + completion_ids + [eos_id]
            self.examples.append(
                EncodedExample(
                    input_ids=input_ids,
                    attention_mask=[1] * len(input_ids),
                    labels=labels,
                )
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        example = self.examples[index]
        return {
            "input_ids": example.input_ids,
            "attention_mask": example.attention_mask,
            "labels": example.labels,
        }


class DataCollatorForCausalJson:
    def __init__(self, tokenizer: Any) -> None:
        self.pad_id = tokenizer.pad_token_id
        if self.pad_id is None:
            raise ValueError("Tokenizer must define a pad token before training.")

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(feature["input_ids"]) for feature in features)
        batch = {"input_ids": [], "attention_mask": [], "labels": []}
        for feature in features:
            pad_len = max_len - len(feature["input_ids"])
            batch["input_ids"].append(feature["input_ids"] + ([self.pad_id] * pad_len))
            batch["attention_mask"].append(feature["attention_mask"] + ([0] * pad_len))
            batch["labels"].append(feature["labels"] + ([-100] * pad_len))
        return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}


def main() -> None:
    args = parse_args()
    workspace_root = Path(args.workspace_root).resolve()
    dataset_dir = (workspace_root / args.dataset_dir).resolve()
    output_root = (workspace_root / args.output_root).resolve()
    runtime_root = (workspace_root / args.runtime_root).resolve()

    set_seed(args.seed)

    train_records = load_role_dataset(dataset_dir, args.model_role, "train")
    dev_records = load_role_dataset(dataset_dir, args.model_role, "dev")
    role_spec = ROLE_SPECS[args.model_role]

    tokenizer = AutoTokenizer.from_pretrained(args.base_model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_dataset = SftDataset(train_records, tokenizer, args.max_length)
    dev_dataset = SftDataset(dev_records, tokenizer, args.max_length)

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    target_modules = discover_lora_modules(model)
    lora_config = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_config)

    role_output_dir = output_root / args.model_role / role_spec["model_slug"] / args.run_id
    role_output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(role_output_dir / "trainer_state"),
        remove_unused_columns=False,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        logging_steps=args.logging_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=True,
        max_grad_norm=1.0,
        report_to=[],
        seed=args.seed,
        data_seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=dev_dataset,
        data_collator=DataCollatorForCausalJson(tokenizer),
    )
    train_result = trainer.train()
    eval_metrics = trainer.evaluate()

    model.save_pretrained(role_output_dir)
    tokenizer.save_pretrained(role_output_dir)

    trainable_parameters = {}
    if hasattr(model, "get_nb_trainable_parameters"):
        trainable, total = model.get_nb_trainable_parameters()
        trainable_parameters = {
            "trainable_parameters": trainable,
            "total_parameters": total,
            "trainable_fraction": trainable / total if total else None,
        }

    runtime_manifest = {
        "run_id": args.run_id,
        "model_role": args.model_role,
        "base_model_path": args.base_model_path,
        "base_model_id": role_spec["hf_id"],
        "remote_snapshot_path": role_spec["remote_snapshot_path"],
        "expected_snapshot_commit": role_spec["expected_snapshot_commit"],
        "adapter_output_dir": str(role_output_dir),
        "train_records": len(train_records),
        "dev_records": len(dev_records),
        "seed": args.seed,
        "epochs": args.epochs,
        "train_batch_size": args.train_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "max_length": args.max_length,
        "lora_target_modules": target_modules,
        "trainable_parameters": trainable_parameters,
        "train_metrics": train_result.metrics,
        "eval_metrics": eval_metrics,
    }
    write_json(runtime_root / f"{args.run_id}_{args.model_role}_train_manifest.json", runtime_manifest)


if __name__ == "__main__":
    main()
