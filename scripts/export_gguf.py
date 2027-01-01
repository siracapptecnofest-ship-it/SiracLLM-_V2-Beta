"""
export_gguf.py — SiracLLM V2 Beta
Verifies llama.cpp SmolVLM support and exports:
  1. outputs/gguf/SiracLLM-V2-Beta-F16.gguf        (intermediate full-precision main model)
  2. outputs/gguf/mmproj-SiracLLM-V2-Beta-f16.gguf (matching multimodal projector, kept F16)
  3. outputs/gguf/SiracLLM-V2-Beta-Q4_K_M.gguf     (final quantized main model)

Never fabricates a GGUF or reports success if llama.cpp lacks support or any step fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MERGED = PROJECT_ROOT / "outputs" / "merged-v2"
DEFAULT_OUT_DIR = PROJECT_ROOT / "outputs" / "gguf"
DEFAULT_LLAMA_CPP = Path("/content/llama.cpp")

F16_NAME = "SiracLLM-V2-Beta-F16.gguf"
Q4_NAME = "SiracLLM-V2-Beta-Q4_K_M.gguf"
MMPROJ_NAME = "mmproj-SiracLLM-V2-Beta-f16.gguf"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _run(cmd: list[str]) -> None:
    logger.info("Running: %s", " ".join(cmd))
    res = subprocess.run(cmd, check=False, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed (exit {res.returncode}): {' '.join(cmd)}")


def check_llama_cpp_support(llama_dir: Path) -> dict:
    converter = llama_dir / "convert_hf_to_gguf.py"
    if not converter.is_file():
        raise FileNotFoundError(f"convert_hf_to_gguf.py not found in {llama_dir}")

    src = converter.read_text(encoding="utf-8", errors="ignore")
    supports_smolvlm = "SmolVLM" in src or "Idefics3" in src
    supports_mmproj = "--mmproj" in src

    quantize_bin = next(
        (p for p in [
            llama_dir / "build" / "bin" / "llama-quantize",
            llama_dir / "llama-quantize",
        ] if p.is_file()),
        None,
    )
    mtmd_bin = next(
        (p for p in [
            llama_dir / "build" / "bin" / "llama-mtmd-cli",
            llama_dir / "llama-mtmd-cli",
        ] if p.is_file()),
        None,
    )

    info = {
        "llama_dir": str(llama_dir),
        "converter": str(converter),
        "supports_smolvlm_or_idefics3": supports_smolvlm,
        "supports_mmproj_flag": supports_mmproj,
        "quantize_bin": str(quantize_bin) if quantize_bin else None,
        "mtmd_cli_bin": str(mtmd_bin) if mtmd_bin else None,
    }
    if not supports_smolvlm:
        raise RuntimeError(f"This llama.cpp version does NOT mention SmolVLM/Idefics3 in {converter}. Update llama.cpp first.")
    if not supports_mmproj:
        raise RuntimeError(f"This llama.cpp version does NOT support --mmproj in {converter}. Update llama.cpp first.")
    return info


def export_all(merged_dir: Path, out_dir: Path, llama_dir: Path, check_only: bool = False) -> dict:
    if not (merged_dir / "config.json").is_file():
        raise FileNotFoundError(f"Merged model config.json not found at {merged_dir}")

    support = check_llama_cpp_support(llama_dir)
    logger.info("llama.cpp verification OK: %s", json.dumps(support, indent=2))
    if check_only:
        return {"check_only": True, "support": support}

    if not support["quantize_bin"]:
        raise FileNotFoundError("llama-quantize binary not built yet! Build llama.cpp with cmake first.")

    out_dir.mkdir(parents=True, exist_ok=True)
    f16_path = out_dir / F16_NAME
    q4_path = out_dir / Q4_NAME
    mmproj_path = out_dir / MMPROJ_NAME

    # 1) Main model -> F16 GGUF
    _run([
        sys.executable, support["converter"],
        str(merged_dir),
        "--outtype", "f16",
        "--outfile", str(f16_path),
    ])
    if not f16_path.is_file() or f16_path.stat().st_size == 0:
        raise RuntimeError(f"F16 GGUF missing or empty: {f16_path}")

    # 2) Matching multimodal projector -> F16 mmproj GGUF
    _run([
        sys.executable, support["converter"],
        str(merged_dir),
        "--mmproj",
        "--outtype", "f16",
        "--outfile", str(mmproj_path),
    ])
    if not mmproj_path.is_file() or mmproj_path.stat().st_size == 0:
        raise RuntimeError(f"mmproj GGUF missing or empty: {mmproj_path}")

    # 3) Quantize main model F16 -> Q4_K_M
    _run([
        support["quantize_bin"],
        str(f16_path),
        str(q4_path),
        "Q4_K_M",
    ])
    if not q4_path.is_file() or q4_path.stat().st_size == 0:
        raise RuntimeError(f"Q4_K_M GGUF missing or empty: {q4_path}")

    manifest = {
        "ok": True,
        "source_merged_dir": str(merged_dir),
        "llama_cpp": support,
        "artifacts": {
            "f16_main": {"path": str(f16_path), "bytes": f16_path.stat().st_size, "mb": round(f16_path.stat().st_size / 1048576, 2), "sha256": _sha256(f16_path)},
            "q4_k_m_main": {"path": str(q4_path), "bytes": q4_path.stat().st_size, "mb": round(q4_path.stat().st_size / 1048576, 2), "sha256": _sha256(q4_path)},
            "mmproj_f16": {"path": str(mmproj_path), "bytes": mmproj_path.stat().st_size, "mb": round(mmproj_path.stat().st_size / 1048576, 2), "sha256": _sha256(mmproj_path)},
        },
        "note": "YOLOv5n weights are independent and NOT embedded inside the GGUF files.",
    }
    (out_dir / "export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("GGUF + mmproj export COMPLETE:\n%s", json.dumps(manifest["artifacts"], indent=2))
    return manifest


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    p = argparse.ArgumentParser(description="Export merged SmolVLM model to GGUF (F16 + Q4_K_M) and matching F16 mmproj")
    p.add_argument("--merged-dir", type=Path, default=DEFAULT_MERGED)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--llama-dir", type=Path, default=DEFAULT_LLAMA_CPP)
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    export_all(args.merged_dir, args.out_dir, args.llama_dir, check_only=args.check_only)


if __name__ == "__main__":
    main()
