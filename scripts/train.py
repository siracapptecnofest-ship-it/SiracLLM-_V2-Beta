"""
train.py — SiracLLM V2 Beta
Safe LoRA fine-tuning for HuggingFaceTB/SmolVLM-500M-Instruct (Idefics3).

Key fixes over legacy SmolLM2 script:
  1. Uses AutoProcessor + AutoModelForImageTextToText (SmolVLM multimodal architecture).
  2. Refuses legacy SmolLM2-360M-Instruct paths.
  3. Dynamically inspects model.named_modules() and attaches LoRA ONLY to Linear layers
     inside the language/text decoder (explicitly freezing vision_model & connector/projector).
  4. Preserves -100 assistant-only prompt masking with a custom padding collator
     (fixing the DataCollatorForLanguageModeling bug that overwrote labels).
  5. Uses processing_class= on transformers 4.46+/5.x (with safe fallback).
  6. Supports resume_from_checkpoint (auto-detects latest checkpoint on Drive/output_dir).
  7. Grouped 90/10 split (or pre-split train_90.jsonl / val_10.jsonl), LoRA r=16, alpha=32,
     max_epochs=8, early stopping patience=2.
  8. Logs honest status: if no image-text pairs are supplied, records that ONLY text
     decoder LoRA training occurred and vision/projector weights remain frozen.
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import math
import os
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OFFICIAL_MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"

# Never attach LoRA to these module subtrees during text-only fine-tuning
EXCLUDED_TOWER_KEYWORDS = (
    "vision_model",
    "vision_tower",
    "connector",
    "multi_modal_projector",
    "modality_projection",
    "lm_head",
    "embed_tokens",
)
PREFERRED_LINEAR_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@dataclass
class TrainConfig:
    model_path: str = str(PROJECT_ROOT / "models" / "SmolVLM-500M-Instruct")
    train_data_path: str = str(PROJECT_ROOT / "datasets" / "train_90.jsonl")
    val_data_path: str = str(PROJECT_ROOT / "datasets" / "val_10.jsonl")
    fallback_data_path: str = str(PROJECT_ROOT / "datasets" / "combined_v2_clean.jsonl")
    output_dir: str = str(PROJECT_ROOT / "outputs" / "siracllm-v2-vlm-lora")
    logs_dir: str = str(PROJECT_ROOT / "outputs" / "logs")

    # LoRA config (matches project spec)
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    include_mlp: bool = True  # q/k/v/o + gate/up/down inside language model only

    # Training hyperparameters (Colab T4 15-16 GB friendly)
    batch_size: int = 4
    grad_accum: int = 4  # effective batch size = 16
    learning_rate: float = 2e-4
    num_epochs: int = 8
    max_length: int = 512
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    eval_ratio: float = 0.10
    early_stopping_patience: int = 2
    logging_steps: int = 10
    save_total_limit: int = 3
    seed: int = 42
    gradient_checkpointing: bool = True
    resume: str = "auto"  # "auto", "none", or explicit checkpoint path
    dry_run: bool = False


class CausalLabelPaddingCollator:
    """Pad input_ids, attention_mask, and PRE-MASKED labels (using -100 for pad)."""

    def __init__(self, pad_token_id: int, pad_to_multiple_of: int = 8) -> None:
        self.pad_token_id = int(pad_token_id)
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, Any]:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of:
            rem = max_len % self.pad_to_multiple_of
            if rem:
                max_len += self.pad_to_multiple_of - rem

        batch_ids, batch_mask, batch_labels = [], [], []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            batch_mask.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def discover_text_lora_targets(model: Any, include_mlp: bool = True) -> list[str]:
    """
    Inspect model.named_modules() and return exact full module names for nn.Linear
    layers ONLY inside the language decoder (never vision encoder or connector).
    """
    import torch.nn as nn

    allowed_suffixes = (
        PREFERRED_LINEAR_SUFFIXES
        if include_mlp
        else ("q_proj", "k_proj", "v_proj", "o_proj")
    )
    matched: list[str] = []
    skipped_vision: list[str] = []

    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        leaf = name.split(".")[-1]
        if leaf not in allowed_suffixes:
            continue
        low = name.lower()
        if any(kw in low for kw in EXCLUDED_TOWER_KEYWORDS):
            skipped_vision.append(name)
            continue
        matched.append(name)

    if not matched:
        raise RuntimeError(
            "Could not discover any language-model Linear LoRA target modules! "
            "Inspect SmolVLM module names manually before training."
        )

    logger.info(
        "Discovered %d language-decoder LoRA targets (excluded %d vision/connector Linear layers).",
        len(matched), len(skipped_vision),
    )
    logger.info("Sample included target: %s | Sample excluded: %s", matched[0], skipped_vision[0] if skipped_vision else "none")
    return matched


def summarize_trainable_by_component(model: Any) -> dict[str, dict[str, int]]:
    stats: dict[str, dict[str, int]] = {}
    for name, p in model.named_parameters():
        low = name.lower()
        if "vision" in low:
            bucket = "vision_encoder"
        elif "connector" in low or "projector" in low:
            bucket = "connector_projector"
        elif "text_model" in low or "language_model" in low or "lm_head" in low:
            bucket = "language_decoder"
        else:
            bucket = "other"
        entry = stats.setdefault(bucket, {"trainable": 0, "frozen": 0})
        if p.requires_grad:
            entry["trainable"] += p.numel()
        else:
            entry["frozen"] += p.numel()
    return stats


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8-sig") as f:
        for lineno, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            rows.append(json.loads(s))
    return rows


def _grouped_split(rows: list[dict[str, Any]], eval_ratio: float, seed: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    groups: dict[str, list[dict]] = {}
    for r in rows:
        k = (r.get("instruction") or "").strip().casefold()
        groups.setdefault(k, []).append(r)
    keys = sorted(groups.keys())
    rng.shuffle(keys)
    target_val = max(1, round(len(rows) * eval_ratio))
    train_rows, val_rows = [], []
    for k in keys:
        bucket = groups[k]
        if len(val_rows) < target_val and len(val_rows) + len(bucket) <= target_val + 1:
            val_rows.extend(bucket)
        else:
            train_rows.extend(bucket)
    return train_rows, val_rows


def _record_to_messages(rec: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    """Return (prompt_messages, full_messages) compatible with SmolVLM AutoProcessor."""
    if "messages" in rec:
        msgs = rec["messages"]
        prompt_msgs = [m for m in msgs if m["role"] != "assistant"]
        return prompt_msgs, msgs
    inst = (rec.get("instruction") or "").strip()
    inp = (rec.get("input") or "").strip()
    out = (rec.get("output") or "").strip()
    user_text = f"{inst}\n\n{inp}".strip() if inp else inst
    prompt_msgs = [{"role": "user", "content": [{"type": "text", "text": user_text}]}]
    full_msgs = prompt_msgs + [{"role": "assistant", "content": [{"type": "text", "text": out}]}]
    return prompt_msgs, full_msgs


def tokenize_record(rec: dict[str, Any], processor: Any, max_length: int) -> dict[str, list[int]]:
    """Tokenize using SmolVLM chat template and mask prompt tokens with -100."""
    prompt_msgs, full_msgs = _record_to_messages(rec)
    prompt_str = processor.apply_chat_template(prompt_msgs, add_generation_prompt=True)
    full_str = processor.apply_chat_template(full_msgs, add_generation_prompt=False)

    tok = processor.tokenizer
    prompt_ids = tok(prompt_str, add_special_tokens=False)["input_ids"]
    full_ids = tok(full_str, add_special_tokens=False)["input_ids"]

    # Ensure EOS token terminates assistant turn
    if tok.eos_token_id is not None and (not full_ids or full_ids[-1] != tok.eos_token_id):
        full_ids = full_ids + [tok.eos_token_id]

    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    if len(full_ids) > max_length:
        full_ids = full_ids[:max_length]
        labels = labels[:max_length]

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


def _find_latest_checkpoint(output_dir: Path) -> str | None:
    if not output_dir.exists():
        return None
    ckpts = []
    for p in output_dir.iterdir():
        if p.is_dir() and re.match(r"^checkpoint-\d+$", p.name):
            step = int(p.name.split("-")[1])
            ckpts.append((step, p))
    if not ckpts:
        return None
    ckpts.sort(key=lambda x: x[0])
    return str(ckpts[-1][1])


def _load_vlm_class():
    try:
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText
    except ImportError:
        from transformers import AutoModelForVision2Seq
        return AutoModelForVision2Seq


def train(cfg: TrainConfig) -> dict[str, Any]:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoProcessor, EarlyStoppingCallback, Trainer, TrainingArguments

    if "smollm2-360m" in cfg.model_path.lower() or "smollm-360m" in cfg.model_path.lower():
        raise ValueError(f"Refusing forbidden legacy model path: {cfg.model_path}")

    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    # 1) Load datasets (prefer pre-split 90/10 files)
    train_p, val_p = Path(cfg.train_data_path), Path(cfg.val_data_path)
    if train_p.is_file() and val_p.is_file():
        train_rows = _load_jsonl(train_p)
        val_rows = _load_jsonl(val_p)
        split_source = f"pre-split ({train_p.name} / {val_p.name})"
    else:
        raw_rows = _load_jsonl(Path(cfg.fallback_data_path))
        train_rows, val_rows = _grouped_split(raw_rows, cfg.eval_ratio, cfg.seed)
        split_source = f"grouped {int((1-cfg.eval_ratio)*100)}/{int(cfg.eval_ratio*100)} from {cfg.fallback_data_path}"

    has_image_pairs = any("image" in r or "images" in r for r in train_rows + val_rows)
    logger.info("Dataset: %d train / %d val (%s) | image-text pairs present: %s", len(train_rows), len(val_rows), split_source, has_image_pairs)
    if not has_image_pairs:
        logger.warning(
            "TEXT-ONLY DATASET DETECTED: Vision encoder and projector will remain FROZEN. "
            "Do not claim visual fine-tuning occurred."
        )

    # 2) Load processor & SmolVLM base model
    processor = AutoProcessor.from_pretrained(cfg.model_path)
    tokenizer = processor.tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    has_cuda = torch.cuda.is_available()
    use_bf16 = has_cuda and torch.cuda.is_bf16_supported()
    use_fp16 = has_cuda and not use_bf16
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)

    model_cls = _load_vlm_class()
    try:
        model = model_cls.from_pretrained(cfg.model_path, dtype=dtype, low_cpu_mem_usage=True, attn_implementation="sdpa")
    except TypeError:
        model = model_cls.from_pretrained(cfg.model_path, torch_dtype=dtype, low_cpu_mem_usage=True)

    # Freeze everything first, then attach LoRA only to language decoder Linear layers
    for p in model.parameters():
        p.requires_grad = False

    target_modules = discover_text_lora_targets(model, include_mlp=cfg.include_mlp)
    peft_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=target_modules,
        bias="none",
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

    comp_stats = summarize_trainable_by_component(model)
    logger.info("Trainable/frozen parameters by component:\n%s", json.dumps(comp_stats, indent=2))
    assert comp_stats.get("vision_encoder", {}).get("trainable", 0) == 0, "Vision encoder MUST stay frozen!"
    assert comp_stats.get("connector_projector", {}).get("trainable", 0) == 0, "Connector MUST stay frozen!"

    if cfg.gradient_checkpointing and has_cuda:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    # 3) Tokenize & verify masking on sample 0
    train_tok_rows = [tokenize_record(r, processor, cfg.max_length) for r in train_rows]
    val_tok_rows = [tokenize_record(r, processor, cfg.max_length) for r in val_rows]

    supervised_counts = [sum(1 for y in r["labels"] if y != -100) for r in train_tok_rows]
    zero_sup = sum(1 for c in supervised_counts if c == 0)
    if zero_sup > 0:
        logger.warning("%d training rows have 0 supervised assistant tokens (likely truncated).", zero_sup)
    train_tok_rows = [r for r, c in zip(train_tok_rows, supervised_counts) if c > 0]

    train_ds = Dataset.from_list(train_tok_rows)
    val_ds = Dataset.from_list(val_tok_rows)
    collator = CausalLabelPaddingCollator(pad_token_id=tokenizer.pad_token_id, pad_to_multiple_of=8)

    if cfg.dry_run:
        batch = collator(train_tok_rows[:2])
        logger.info(
            "DRY RUN OK: batch input_ids=%s labels=%s supervised_tokens=%d",
            tuple(batch["input_ids"].shape),
            tuple(batch["labels"].shape),
            int((batch["labels"] != -100).sum().item()),
        )
        return {
            "dry_run": True,
            "train_count": len(train_tok_rows),
            "val_count": len(val_tok_rows),
            "target_modules_count": len(target_modules),
            "component_stats": comp_stats,
        }

    # 4) Configure TrainingArguments (epoch-level eval/save for clean 419-row dataset + Drive checkpointing)
    out_dir = Path(cfg.output_dir)
    logs_dir = Path(cfg.logs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    args_dict = dict(
        output_dir=str(out_dir),
        num_train_epochs=cfg.num_epochs,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.learning_rate,
        warmup_ratio=cfg.warmup_ratio,
        weight_decay=cfg.weight_decay,
        max_grad_norm=cfg.max_grad_norm,
        logging_steps=cfg.logging_steps,
        logging_dir=str(logs_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=cfg.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=use_fp16,
        bf16=use_bf16,
        dataloader_num_workers=0,
        report_to="none",
        seed=cfg.seed,
        remove_unused_columns=False,
    )
    # Handle transformers 4.x/5.x warmup_ratio deprecation cleanly if needed
    ta_sig = inspect.signature(TrainingArguments.__init__).parameters
    if "warmup_ratio" not in ta_sig and "warmup_steps" in ta_sig:
        steps_per_epoch = max(1, math.ceil(len(train_ds) / (cfg.batch_size * cfg.grad_accum)))
        args_dict["warmup_steps"] = max(1, int(steps_per_epoch * cfg.num_epochs * cfg.warmup_ratio))
        args_dict.pop("warmup_ratio", None)
    if "logging_dir" not in ta_sig:
        args_dict.pop("logging_dir", None)

    training_args = TrainingArguments(**args_dict)

    # transformers 5.x uses processing_class= instead of tokenizer=
    trainer_sig = inspect.signature(Trainer.__init__).parameters
    tok_kwarg = {"processing_class": tokenizer} if "processing_class" in trainer_sig else {"tokenizer": tokenizer}

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg.early_stopping_patience)],
        **tok_kwarg,
    )

    resume_ckpt = None
    if cfg.resume == "auto":
        resume_ckpt = _find_latest_checkpoint(out_dir)
    elif cfg.resume not in ("none", "", None):
        resume_ckpt = cfg.resume

    if resume_ckpt:
        logger.info("Resuming training from checkpoint: %s", resume_ckpt)

    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
    eval_metrics = trainer.evaluate()
    if "eval_loss" in eval_metrics and eval_metrics["eval_loss"] < 20:
        eval_metrics["eval_perplexity"] = math.exp(eval_metrics["eval_loss"])

    # 5) Save final LoRA adapter, processor, tokenizer, config, and logs
    model.save_pretrained(str(out_dir))
    processor.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    summary = {
        "official_base_model": OFFICIAL_MODEL_ID,
        "training_mode": "text_only_language_decoder_lora",
        "visual_fine_tuning_completed": has_image_pairs,
        "config": asdict(cfg),
        "target_modules_count": len(target_modules),
        "component_params": comp_stats,
        "train_metrics": train_result.metrics,
        "eval_metrics": eval_metrics,
        "log_history": trainer.state.log_history,
        "resumed_from": resume_ckpt,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (logs_dir / "smolvlm_lora_log_history.json").write_text(json.dumps(trainer.state.log_history, indent=2), encoding="utf-8")
    logger.info("Training complete! Adapter saved to %s | Eval metrics: %s", out_dir, eval_metrics)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SiracLLM V2 Beta — SmolVLM-500M-Instruct LoRA Trainer")
    p.add_argument("--model-path", default=TrainConfig.model_path)
    p.add_argument("--train-data", default=TrainConfig.train_data_path)
    p.add_argument("--val-data", default=TrainConfig.val_data_path)
    p.add_argument("--output-dir", default=TrainConfig.output_dir)
    p.add_argument("--logs-dir", default=TrainConfig.logs_dir)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", default="auto")
    p.add_argument("--no-mlp", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = _build_parser().parse_args(argv)
    cfg = TrainConfig(
        model_path=args.model_path,
        train_data_path=args.train_data,
        val_data_path=args.val_data,
        output_dir=args.output_dir,
        logs_dir=args.logs_dir,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        include_mlp=not args.no_mlp,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        learning_rate=args.lr,
        num_epochs=args.epochs,
        max_length=args.max_length,
        early_stopping_patience=args.patience,
        seed=args.seed,
        resume=args.resume,
        dry_run=args.dry_run,
    )
    train(cfg)


if __name__ == "__main__":
    main()
