"""
model.py — SiracLLM V2 Beta
Native multimodal loader for HuggingFaceTB/SmolVLM-500M-Instruct (Idefics3).
Supports:
  - Merged multimodal checkpoint (outputs/merged-v2/)
  - Base SmolVLM + LoRA adapter (outputs/siracllm-v2-vlm-lora/)
  - Native Turkish & English text conversations
  - Native image understanding & visual question answering (VQA)

Never silently falls back to SmolLM2 or text-only AutoModelForCausalLM.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from PIL import Image

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OFFICIAL_BASE_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"
DEFAULT_BASE_PATH = PROJECT_ROOT / "models" / "SmolVLM-500M-Instruct"
DEFAULT_LORA_PATH = PROJECT_ROOT / "outputs" / "siracllm-v2-vlm-lora"
DEFAULT_MERGED_PATH = PROJECT_ROOT / "outputs" / "merged-v2"


@dataclass
class GenerationConfig:
    max_new_tokens: int = 256
    do_sample: bool = True
    temperature: float = 0.6
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.08


def _load_vlm_class():
    try:
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText
    except ImportError:
        from transformers import AutoModelForVision2Seq
        return AutoModelForVision2Seq


def _refuse_legacy_model(path_str: str) -> None:
    low = path_str.lower()
    if "smollm2-360m" in low or "smollm-360m" in low:
        raise ValueError(
            f"Forbidden legacy base model path detected: {path_str}. "
            f"SiracLLM V2 Beta requires {OFFICIAL_BASE_ID}."
        )


def _normalize_content(content: Any) -> list[dict[str, Any]]:
    """Convert plain string message content to SmolVLM multimodal content blocks."""
    if isinstance(content, list):
        return content
    return [{"type": "text", "text": str(content)}]


def normalize_messages(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"role": m["role"], "content": _normalize_content(m["content"])}
        for m in messages
    ]


class SiracLLM:
    """SiracLLM V2 Beta multimodal engine built on SmolVLM-500M-Instruct."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        lora_path: str | Path | None = None,
        use_lora: bool = True,
        device: str | None = None,
        gen_config: GenerationConfig | None = None,
        system_prompt: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoProcessor

        self.gen_config = gen_config or GenerationConfig()
        self.system_prompt = system_prompt

        if model_path is not None:
            resolved_model = Path(model_path)
            _refuse_legacy_model(str(resolved_model))
        elif DEFAULT_MERGED_PATH.exists() and (DEFAULT_MERGED_PATH / "config.json").is_file():
            resolved_model = DEFAULT_MERGED_PATH
            use_lora = False  # merged model already contains adapter weights
            logger.info("Detected merged model: %s", resolved_model)
        else:
            resolved_model = DEFAULT_BASE_PATH

        self.model_path = resolved_model
        self.lora_path = Path(lora_path) if lora_path else DEFAULT_LORA_PATH
        self.use_lora = use_lora

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"SmolVLM model not found at {self.model_path}. "
                "Run `python scripts/download_model.py --inspect-arch --run-smoke-test` first."
            )

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32

        self.processor = AutoProcessor.from_pretrained(str(self.model_path))
        self.tokenizer = self.processor.tokenizer
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        model_cls = _load_vlm_class()
        try:
            self.model = model_cls.from_pretrained(
                str(self.model_path),
                dtype=dtype,
                low_cpu_mem_usage=True,
                attn_implementation="sdpa",
            ).to(self.device)
        except TypeError:
            self.model = model_cls.from_pretrained(
                str(self.model_path),
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
            ).to(self.device)

        if self.use_lora and self._lora_available():
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, str(self.lora_path))
            logger.info("Loaded LoRA adapter: %s", self.lora_path)
        elif self.use_lora:
            logger.warning("LoRA adapter not found at %s; running base SmolVLM weights.", self.lora_path)

        self.model.eval()
        logger.info("SiracLLM V2 Beta ready (model=%s, device=%s, dtype=%s)", self.model_path.name, self.device, dtype)

    def _lora_available(self) -> bool:
        return (self.lora_path / "adapter_model.safetensors").is_file() or (
            self.lora_path / "adapter_model.bin"
        ).is_file()

    def _with_system(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not self.system_prompt:
            return messages
        if messages and messages[0].get("role") == "system":
            return messages
        return [{"role": "system", "content": [{"type": "text", "text": self.system_prompt}]}] + messages

    def generate_messages(
        self,
        messages: Sequence[dict[str, Any]],
        images: Sequence[Image.Image] | None = None,
        max_new_tokens: int | None = None,
        gen_config: GenerationConfig | None = None,
    ) -> str:
        import torch

        cfg = gen_config or self.gen_config
        norm_msgs = self._with_system(normalize_messages(messages))
        prompt = self.processor.apply_chat_template(norm_msgs, add_generation_prompt=True)

        proc_kwargs: dict[str, Any] = {"text": prompt, "return_tensors": "pt"}
        if images:
            proc_kwargs["images"] = [img.convert("RGB") for img in images]
        inputs = self.processor(**proc_kwargs).to(self.device)

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens if max_new_tokens is not None else cfg.max_new_tokens,
            "do_sample": cfg.do_sample,
            "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            "repetition_penalty": cfg.repetition_penalty,
        }
        if cfg.do_sample:
            gen_kwargs.update(temperature=cfg.temperature, top_p=cfg.top_p, top_k=cfg.top_k)

        with torch.inference_mode():
            out_ids = self.model.generate(**inputs, **gen_kwargs)

        new_tokens = out_ids[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def generate(
        self,
        prompt: str,
        max_new_tokens: int | None = None,
        gen_config: GenerationConfig | None = None,
    ) -> str:
        return self.generate_messages(
            [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
            max_new_tokens=max_new_tokens,
            gen_config=gen_config,
        )

    def generate_with_image(
        self,
        image: str | Path | Image.Image,
        prompt: str,
        max_new_tokens: int | None = None,
        gen_config: GenerationConfig | None = None,
    ) -> str:
        pil_img = image if isinstance(image, Image.Image) else Image.open(image)
        try:
            rgb_img = pil_img.convert("RGB")
        finally:
            if not isinstance(image, Image.Image):
                pil_img.close()
        return self.generate_messages(
            [{
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }],
            images=[rgb_img],
            max_new_tokens=max_new_tokens,
            gen_config=gen_config,
        )

    def generate_batch(
        self,
        message_batches: Iterable[Sequence[dict[str, Any]]],
        max_new_tokens: int | None = None,
        gen_config: GenerationConfig | None = None,
    ) -> list[str]:
        return [self.generate_messages(m, max_new_tokens=max_new_tokens, gen_config=gen_config) for m in message_batches]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    llm = SiracLLM()
    print(llm.generate("Sen kimsin?"))
