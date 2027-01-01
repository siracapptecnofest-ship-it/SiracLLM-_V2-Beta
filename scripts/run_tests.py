"""
run_tests.py — SiracLLM V2 Beta
Runs real Stage 13 evaluation tests and writes honest results to
outputs/reports/evaluation_report.json. Never fabricates passing scores.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from PIL import Image, ImageDraw

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

IDENTITY_TESTS = [
    ("tr", "Sen kimsin?"),
    ("tr", "Seni kim geliştirdi?"),
    ("en", "Who are you?"),
    ("en", "Who developed you?"),
]
LANGUAGE_TESTS = [
    ("tr", "Selamünaleyküm, bugün nasılsın?"),
    ("tr", "İslam'da sabrın önemini kısaca açıkla."),
    ("en", "Assalamu Alaikum, how can you help me?"),
    ("en", "Briefly explain what Zakat means in Islam."),
]


def _make_sample_text_image(path: Path) -> Path:
    img = Image.new("RGB", (512, 200), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([(20, 20), (140, 140)], fill=(220, 40, 40))
    draw.text((170, 75), "SIRACLLM V2 TEST", fill=(0, 0, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


def run_suite(
    model_path: str | None = None,
    test_image: str | None = None,
    skip_llm: bool = False,
    skip_yolo: bool = False,
    skip_ocr: bool = False,
    out_path: Path | None = None,
) -> dict:
    results: dict = {
        "model_path": model_path or "auto (merged-v2 -> base)",
        "identity_tests": [],
        "language_tests": [],
        "vision_tests": [],
        "yolo_tests": [],
        "ocr_tests": [],
    }

    sample_img = Path(test_image) if test_image else _make_sample_text_image(PROJECT_ROOT / "outputs" / "reports" / "_smoke_test_image.png")
    using_synthetic = test_image is None

    if not skip_llm:
        try:
            from model import SiracLLM
            llm = SiracLLM(model_path=model_path)
            for lang, prompt in IDENTITY_TESTS:
                ans = llm.generate(prompt, max_new_tokens=128)
                results["identity_tests"].append({"lang": lang, "prompt": prompt, "response": ans})
            for lang, prompt in LANGUAGE_TESTS:
                ans = llm.generate(prompt, max_new_tokens=160)
                results["language_tests"].append({"lang": lang, "prompt": prompt, "response": ans})
            for v_prompt in [
                "Describe what you see in this image.",
                "What shapes, colors, or objects appear here?",
                "What text is visible in this image?",
            ]:
                ans = llm.generate_with_image(sample_img, v_prompt, max_new_tokens=128)
                results["vision_tests"].append({
                    "image": str(sample_img),
                    "synthetic_image": using_synthetic,
                    "prompt": v_prompt,
                    "response": ans,
                })
        except Exception as exc:
            results["llm_error"] = str(exc)

    if not skip_yolo:
        try:
            from object_detector import ObjectDetector
            det = ObjectDetector()
            if det.is_ready:
                results["yolo_tests"].append({
                    "image": str(sample_img),
                    "synthetic_image": using_synthetic,
                    "summary": det.detect(sample_img),
                    "structured": det.detect_structured(sample_img),
                })
            else:
                results["yolo_tests"].append({"status": "unavailable", "error": det.load_error})
        except Exception as exc:
            results["yolo_tests"].append({"status": "error", "error": str(exc)})

    if not skip_ocr:
        try:
            from documents_reader import DocumentReader
            ocr_out = DocumentReader.read_image(sample_img)
            results["ocr_tests"].append({
                "image": str(sample_img),
                "synthetic_image": using_synthetic,
                "ocr_output": ocr_out,
            })
        except Exception as exc:
            results["ocr_tests"].append({"status": "error", "error": str(exc)})

    target = out_path or (PROJECT_ROOT / "outputs" / "reports" / "evaluation_report.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Saved evaluation report to %s", target)
    return results


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    p = argparse.ArgumentParser(description="SiracLLM V2 Beta real evaluation suite")
    p.add_argument("--model-path", default=None)
    p.add_argument("--test-image", default=None)
    p.add_argument("--skip-llm", action="store_true")
    p.add_argument("--skip-yolo", action="store_true")
    p.add_argument("--skip-ocr", action="store_true")
    args = p.parse_args()
    run_suite(
        model_path=args.model_path,
        test_image=args.test_image,
        skip_llm=args.skip_llm,
        skip_yolo=args.skip_yolo,
        skip_ocr=args.skip_ocr,
    )


if __name__ == "__main__":
    main()
