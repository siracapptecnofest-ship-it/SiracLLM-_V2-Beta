"""
download_model.py — SiracLLM V2 Beta
Downloads and verifies the OFFICIAL base model: HuggingFaceTB/SmolVLM-500M-Instruct.

NEVER silently falls back to SmolLM2-360M-Instruct or any other model.

Usage:
    python scripts/download_model.py
    python scripts/download_model.py --local-dir models/SmolVLM-500M-Instruct
    python scripts/download_model.py --inspect-arch --run-smoke-test
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OFFICIAL_MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"
DEFAULT_LOCAL_DIR = PROJECT_ROOT / "models" / "SmolVLM-500M-Instruct"

FORBIDDEN_BASE_SUBSTRINGS = ("smollm2-360m", "smollm-360m")

# Required config / tokenizer / processor files for SmolVLM (Idefics3 architecture)
REQUIRED_META_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
PROCESSOR_CANDIDATES = (
    "processor_config.json",
    "preprocessor_config.json",
)
IGNORE_PATTERNS = (
    "*.onnx",
    "*.tflite",
    "*.msgpack",
    "*.h5",
    "*.ot",
)


@dataclass
class DownloadConfig:
    model_id: str = OFFICIAL_MODEL_ID
    local_dir: Path = DEFAULT_LOCAL_DIR
    revision: str | None = None
    force: bool = False
    inspect_arch: bool = False
    run_smoke_test: bool = False


def _validate_model_id(model_id: str) -> None:
    low = model_id.lower()
    if any(bad in low for bad in FORBIDDEN_BASE_SUBSTRINGS):
        raise ValueError(
            f"Refusing forbidden legacy base model '{model_id}'. "
            f"SiracLLM V2 Beta MUST use '{OFFICIAL_MODEL_ID}'."
        )


def _check_weights(local_dir: Path) -> tuple[bool, list[str]]:
    """Verify either single model.safetensors or complete sharded safetensors."""
    single = local_dir / "model.safetensors"
    if single.is_file() and single.stat().st_size > 0:
        return True, ["model.safetensors"]

    index_file = local_dir / "model.safetensors.index.json"
    if index_file.is_file():
        data = json.loads(index_file.read_text(encoding="utf-8"))
        shards = sorted(set(data.get("weight_map", {}).values()))
        missing = [s for s in shards if not (local_dir / s).is_file()]
        if missing:
            return False, missing
        return True, shards

    return False, ["model.safetensors (or model.safetensors.index.json + shards)"]


def verify_local_model(local_dir: Path) -> dict:
    """Inspect all required files for SmolVLM-500M-Instruct."""
    missing_meta = [f for f in REQUIRED_META_FILES if not (local_dir / f).is_file()]
    present_proc = [f for f in PROCESSOR_CANDIDATES if (local_dir / f).is_file()]
    weights_ok, weight_info = _check_weights(local_dir)

    config_info = {}
    cfg_path = local_dir / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        config_info = {
            "model_type": cfg.get("model_type"),
            "architectures": cfg.get("architectures"),
            "has_vision_config": "vision_config" in cfg,
            "has_text_config": "text_config" in cfg,
        }

    files_summary = []
    total_bytes = 0
    if local_dir.exists():
        for p in sorted(local_dir.rglob("*")):
            if p.is_file() and ".cache" not in p.parts:
                sz = p.stat().st_size
                total_bytes += sz
                files_summary.append({"file": str(p.relative_to(local_dir)), "bytes": sz})

    ok = (
        not missing_meta
        and bool(present_proc)
        and weights_ok
        and config_info.get("has_vision_config", False)
        and config_info.get("has_text_config", False)
    )
    return {
        "ok": ok,
        "local_dir": str(local_dir),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "missing_meta": missing_meta,
        "processor_files_present": present_proc,
        "weights_ok": weights_ok,
        "weights_info": weight_info,
        "config_info": config_info,
        "file_count": len(files_summary),
        "files": files_summary,
    }


def _load_vlm_class():
    """Prefer AutoModelForImageTextToText (transformers 4.49+/5.x), fallback to AutoModelForVision2Seq."""
    try:
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText, "AutoModelForImageTextToText"
    except ImportError:
        from transformers import AutoModelForVision2Seq
        return AutoModelForVision2Seq, "AutoModelForVision2Seq"


def inspect_and_smoke_test(local_dir: Path, run_smoke_test: bool = True) -> dict:
    """Load SmolVLM processor + model, verify architecture components, and optionally run small inference."""
    import torch
    from PIL import Image
    from transformers import AutoProcessor

    model_cls, cls_name = _load_vlm_class()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32

    logger.info("Loading processor from %s", local_dir)
    processor = AutoProcessor.from_pretrained(str(local_dir))

    logger.info("Loading model with %s (device=%s, dtype=%s)", cls_name, device, dtype)
    kwargs = {"low_cpu_mem_usage": True}
    try:
        model = model_cls.from_pretrained(str(local_dir), dtype=dtype, **kwargs)
    except TypeError:
        model = model_cls.from_pretrained(str(local_dir), torch_dtype=dtype, **kwargs)
    model = model.to(device).eval()

    total_params = sum(p.numel() for p in model.parameters())
    component_params: dict[str, int] = {}
    for name, p in model.named_parameters():
        top = ".".join(name.split(".")[:2])
        component_params[top] = component_params.get(top, 0) + p.numel()

    has_vision = any("vision" in k.lower() for k in component_params)
    has_connector = any("connector" in k.lower() or "projector" in k.lower() for k in component_params)
    has_text = any("text" in k.lower() or "language" in k.lower() for k in component_params)

    report = {
        "loader_class": cls_name,
        "python_class": model.__class__.__name__,
        "model_type": getattr(model.config, "model_type", None),
        "device": device,
        "dtype": str(dtype),
        "total_params": total_params,
        "component_params": component_params,
        "has_vision_encoder": has_vision,
        "has_connector_projector": has_connector,
        "has_language_decoder": has_text,
    }

    if not (has_vision and has_connector and has_text):
        raise RuntimeError(
            f"Architecture verification failed! Expected vision, connector, and text components. Got: {list(component_params)}"
        )

    if run_smoke_test:
        # 1) Text-only inference check
        messages_text = [{"role": "user", "content": [{"type": "text", "text": "Reply with one word: hello"}]}]
        prompt = processor.apply_chat_template(messages_text, add_generation_prompt=True)
        inputs = processor(text=prompt, return_tensors="pt").to(device)
        with torch.inference_mode():
            out_ids = model.generate(**inputs, max_new_tokens=16, do_sample=False)
        gen_text = processor.batch_decode(out_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

        # 2) Image + text inference check (tiny synthetic solid-red image solely to test vision forward path)
        img = Image.new("RGB", (256, 256), color=(220, 40, 40))
        messages_vis = [{
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": "What single color fills this image?"},
            ],
        }]
        vis_prompt = processor.apply_chat_template(messages_vis, add_generation_prompt=True)
        vis_inputs = processor(text=vis_prompt, images=[img], return_tensors="pt").to(device)
        with torch.inference_mode():
            vis_out = model.generate(**vis_inputs, max_new_tokens=16, do_sample=False)
        gen_vis = processor.batch_decode(vis_out[:, vis_inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

        report["smoke_test_text_output"] = gen_text
        report["smoke_test_vision_output"] = gen_vis

    return report


def download(cfg: DownloadConfig) -> int:
    """Download and verify SmolVLM-500M-Instruct. Exit codes: 0=ok, 1=error, 2=missing dep."""
    _validate_model_id(cfg.model_id)

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        logger.error("huggingface_hub is not installed. Run: pip install huggingface_hub")
        return 2

    if not cfg.force and cfg.local_dir.exists():
        check = verify_local_model(cfg.local_dir)
        if check["ok"]:
            logger.info("Base model already present and verified: %s (%.2f MB)", cfg.local_dir, check["total_mb"])
        else:
            logger.warning("Incomplete local model (%s). Re-downloading.", check["missing_meta"] or check["weights_info"])
            cfg.force = True

    if cfg.force or not cfg.local_dir.exists():
        cfg.local_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading %s -> %s", cfg.model_id, cfg.local_dir)
        try:
            snapshot_download(
                repo_id=cfg.model_id,
                local_dir=str(cfg.local_dir),
                revision=cfg.revision,
                ignore_patterns=list(IGNORE_PATTERNS),
            )
        except Exception as exc:
            logger.exception("Download failed for %s: %s", cfg.model_id, exc)
            return 1

    check = verify_local_model(cfg.local_dir)
    if not check["ok"]:
        logger.error("Model verification FAILED:\n%s", json.dumps(check, indent=2))
        return 1

    logger.info(
        "Model files verified: %d files, %.2f MB, config=%s",
        check["file_count"], check["total_mb"], check["config_info"],
    )

    if cfg.inspect_arch or cfg.run_smoke_test:
        try:
            arch = inspect_and_smoke_test(cfg.local_dir, run_smoke_test=cfg.run_smoke_test)
            logger.info("Architecture & smoke test:\n%s", json.dumps(arch, indent=2))
            report_path = PROJECT_ROOT / "outputs" / "reports" / "smolvlm_base_verification.json"
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(
                json.dumps({"files": check, "architecture": arch}, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.exception("Architecture verification / smoke test FAILED: %s", exc)
            return 1

    return 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SiracLLM V2 Beta — SmolVLM-500M-Instruct downloader & verifier")
    p.add_argument("--model-id", default=OFFICIAL_MODEL_ID)
    p.add_argument("--local-dir", type=Path, default=DEFAULT_LOCAL_DIR)
    p.add_argument("--revision", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--inspect-arch", action="store_true")
    p.add_argument("--run-smoke-test", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = _build_parser().parse_args(argv)
    return download(
        DownloadConfig(
            model_id=args.model_id,
            local_dir=args.local_dir,
            revision=args.revision,
            force=args.force,
            inspect_arch=args.inspect_arch,
            run_smoke_test=args.run_smoke_test,
        )
    )


if __name__ == "__main__":
    sys.exit(main())
