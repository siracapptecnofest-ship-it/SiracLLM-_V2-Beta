"""
merge_and_verify.py — SiracLLM V2 Beta
Merges the trained LoRA adapter into HuggingFaceTB/SmolVLM-500M-Instruct,
and strictly verifies that:
  1. Vision encoder weights are IDENTICAL to the base model (preserved).
  2. Connector / projector weights are IDENTICAL to the base model (preserved).
  3. Language decoder weights ACTUALLY CHANGED (LoRA merged cleanly).
  4. Processor, tokenizer, and config are saved alongside merged weights.

Never overwrites the base model or the LoRA adapter directory.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE = PROJECT_ROOT / "models" / "SmolVLM-500M-Instruct"
DEFAULT_ADAPTER = PROJECT_ROOT / "outputs" / "siracllm-v2-vlm-lora"
DEFAULT_MERGED = PROJECT_ROOT / "outputs" / "merged-v2"


def _load_vlm_class():
    try:
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText
    except ImportError:
        from transformers import AutoModelForVision2Seq
        return AutoModelForVision2Seq


def merge_and_verify(base_path: Path, adapter_path: Path, merged_path: Path) -> dict:
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor

    if not base_path.exists():
        raise FileNotFoundError(f"Base model not found: {base_path}")
    if not (adapter_path / "adapter_config.json").is_file():
        raise FileNotFoundError(f"LoRA adapter config not found: {adapter_path / 'adapter_config.json'}")
    if merged_path.resolve() in (base_path.resolve(), adapter_path.resolve()):
        raise ValueError("merged_path must be a separate directory; refusing to overwrite base or adapter.")

    adapter_cfg = json.loads((adapter_path / "adapter_config.json").read_text(encoding="utf-8"))
    if "smollm2-360m" in str(adapter_cfg.get("base_model_name_or_path", "")).lower():
        raise ValueError("Refusing incompatible SmolLM2 adapter!")

    model_cls = _load_vlm_class()
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    logger.info("Loading base model from %s (dtype=%s)...", base_path, dtype)
    try:
        base_model = model_cls.from_pretrained(str(base_path), dtype=dtype, low_cpu_mem_usage=True)
    except TypeError:
        base_model = model_cls.from_pretrained(str(base_path), torch_dtype=dtype, low_cpu_mem_usage=True)

    # Snapshot references for exact component comparison
    base_vision = {k: v.detach().cpu().clone() for k, v in base_model.named_parameters() if "vision" in k.lower()}
    base_conn = {k: v.detach().cpu().clone() for k, v in base_model.named_parameters() if ("connector" in k.lower() or "projector" in k.lower())}
    base_text_sample = {
        k: v.detach().cpu().clone()
        for k, v in base_model.named_parameters()
        if ("text_model" in k.lower() or "language_model" in k.lower()) and "q_proj" in k
    }

    logger.info("Attaching LoRA adapter from %s...", adapter_path)
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_path))
    merged = peft_model.merge_and_unload()

    # Verify preservation & merge delta
    vision_max_diff = max(
        (v.detach().cpu().float() - base_vision[k].float()).abs().max().item()
        for k, v in merged.named_parameters()
        if k in base_vision
    ) if base_vision else -1.0

    conn_max_diff = max(
        (v.detach().cpu().float() - base_conn[k].float()).abs().max().item()
        for k, v in merged.named_parameters()
        if k in base_conn
    ) if base_conn else -1.0

    text_max_diff = max(
        (v.detach().cpu().float() - base_text_sample[k].float()).abs().max().item()
        for k, v in merged.named_parameters()
        if k in base_text_sample
    ) if base_text_sample else 0.0

    logger.info("Diff check — vision_max_diff=%.8f | connector_max_diff=%.8f | text_q_proj_max_diff=%.8f",
                vision_max_diff, conn_max_diff, text_max_diff)

    if vision_max_diff > 1e-6:
        raise RuntimeError(f"Vision encoder changed unexpectedly during merge! max_diff={vision_max_diff}")
    if conn_max_diff > 1e-6:
        raise RuntimeError(f"Connector/projector changed unexpectedly during merge! max_diff={conn_max_diff}")
    if text_max_diff == 0.0:
        raise RuntimeError("No change detected in text decoder weights after LoRA merge!")

    # Save merged model + processor + tokenizer
    merged_path.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_path), safe_serialization=True)
    processor = AutoProcessor.from_pretrained(str(base_path))
    processor.save_pretrained(str(merged_path))
    processor.tokenizer.save_pretrained(str(merged_path))

    total_bytes = sum(p.stat().st_size for p in merged_path.rglob("*") if p.is_file())
    report = {
        "ok": True,
        "base_path": str(base_path),
        "adapter_path": str(adapter_path),
        "merged_path": str(merged_path),
        "architecture": merged.__class__.__name__,
        "model_type": getattr(merged.config, "model_type", None),
        "vision_tensors_checked": len(base_vision),
        "vision_max_diff": vision_max_diff,
        "connector_tensors_checked": len(base_conn),
        "connector_max_diff": conn_max_diff,
        "text_q_proj_tensors_checked": len(base_text_sample),
        "text_q_proj_max_diff": text_max_diff,
        "merged_size_mb": round(total_bytes / (1024 * 1024), 2),
    }
    (merged_path / "merge_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Merged model saved and verified: %s (%.2f MB)", merged_path, report["merged_size_mb"])
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    p = argparse.ArgumentParser(description="Merge SmolVLM LoRA adapter and verify multimodal preservation")
    p.add_argument("--base-path", type=Path, default=DEFAULT_BASE)
    p.add_argument("--adapter-path", type=Path, default=DEFAULT_ADAPTER)
    p.add_argument("--merged-path", type=Path, default=DEFAULT_MERGED)
    args = p.parse_args()
    merge_and_verify(args.base_path, args.adapter_path, args.merged_path)


if __name__ == "__main__":
    main()
