# SiracLLM V2 Beta

**Developer:** Muhammed Siraç  
**Project Origin:** Syria  
**Official Base Model:** [`HuggingFaceTB/SmolVLM-500M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct) *(Idefics3 architecture, ~500M params)*

> **Migration Notice:** The legacy `HuggingFaceTB/SmolLM2-360M-Instruct` base model is **NOT used** anywhere in this training pipeline. All scripts strictly verify against legacy SmolLM2 paths and refuse silent fallback.

---

## Project Architecture (Modular)

| Component | Path | Status |
| :--- | :--- | :--- |
| **Multimodal VLM (Core)** | `scripts/model.py`, `scripts/download_model.py` | Ready (native SmolVLM `AutoProcessor` + `AutoModelForImageTextToText`) |
| **LoRA Trainer (Text Decoder Only)** | `scripts/train.py` | Ready (`r=16`, `alpha=32`, max `8` epochs, early stopping, resumable, vision/projector frozen) |
| **Merge & Preservation Check** | `scripts/merge_and_verify.py` | Ready (verifies exact vision/connector equality + text delta) |
| **GGUF + mmproj Exporter** | `scripts/export_gguf.py` | Ready (verifies `llama.cpp` support; exports F16, Q4_K_M, and matching F16 `mmproj`) |
| **Colab T4 Notebook** | `SiracLLM_V2_Beta_Training.ipynb` | Ready (Stages 1–13, Google Drive persistence, auto-resume) |
| **Chat Interface (Native TR/EN + VQA)** | `scripts/chat.py` | Ready (optional `--use-translator` MarianMT fallback preserved) |
| **MarianMT Translation Fallback** | `scripts/translate.py` | Preserved verbatim (optional) |
| **OCR & Document Reader** | `scripts/documents_reader.py` | Preserved verbatim (`PyMuPDF` + external `Tesseract` `tur+eng`) |
| **Independent Object Detector** | `scripts/object_detector.py`, `vision/yolov5n.pt` | Fixed path (`yolov5n.pt`, 80-class COCO pretrained); **custom YOLO training skipped** (no labeled dataset / `sirac_yolo.yaml`) |
| **Dataset Tools** | `scripts/prepare_dataset.py`, `scripts/validate_dataset.py` | Ready (never alters original `combined.jsonl`) |
| **Evaluation Suite** | `scripts/run_tests.py` | Ready (writes honest results to `outputs/reports/evaluation_report.json`) |

---

## Datasets & Cleaning Audit

Original backups are preserved byte-for-byte (`datasets/combined.jsonl` and `datasets/random_data.jsonl`).

| File | Records | Notes |
| :--- | :---: | :--- |
| `datasets/combined.jsonl` | 491 | **Untouched original backup** (SHA-256 preserved) |
| `datasets/random_data.jsonl` | 0 valid / 115 lines | **Untouched backup — CORRUPTED** (105 JSON errors, wrong schema). Excluded. |
| `datasets/combined_v2_clean.jsonl` | **465** | NEW cleaned dataset: 22 placeholder records excluded, 4 stale SmolLM2/360M-specific records excluded (`L54`, `L83`, `L140`, `L357`), 16 records accurately updated to `SmolVLM-500M-Instruct` (~500M). **0 placeholders, 0 SmolLM2 refs.** |
| `datasets/train_90.jsonl` | **419** | Grouped 90% train split (`seed=42`, zero instruction leakage) |
| `datasets/val_10.jsonl` | **46** | Grouped 10% validation split (`seed=42`, zero instruction leakage) |
| `datasets/train_smolvlm_messages.jsonl` | 419 | SmolVLM multimodal chat-messages format (text-only) |
| `datasets/val_smolvlm_messages.jsonl` | 46 | SmolVLM multimodal chat-messages format (text-only) |

Full line-by-line audit: `metadata/dataset_cleaning_report.json`.

> **Honest Limitations:**
> - **Visual fine-tuning:** No genuine image-text instruction pairs exist in the supplied data; LoRA trains **only the language decoder** while the pretrained SmolVLM vision encoder and projector stay **frozen**.
> - **Custom YOLOv5n training:** Skipped because no labeled images or `sirac_yolo.yaml` were provided. `vision/yolov5n.pt` remains an independent 80-class COCO detector.
> - **OCR:** Performed externally by Tesseract (`tur+eng`) + PyMuPDF via `scripts/documents_reader.py`, not claimed as native model OCR.
> - **GGUF / Training Status:** Training, merge, GGUF export, and `mmproj` export have **not** yet been executed (awaiting user approval and Colab T4 GPU execution).

---

## Google Colab T4 Shared-File Workflow

1. Upload the `SiracLLM_V2_Beta/` folder (or packaged ZIP) to Google Drive at:
   `MyDrive/SiracLLM_V2_Beta/`
2. Open `SiracLLM_V2_Beta_Training.ipynb` in Google Colab.
3. Select **Runtime → Change runtime type → T4 GPU**.
4. Run Cells 1–5 (Environment Check, Drive Mount, Stage 1–2 Verification, Stage 3–4 Download & Architecture Smoke Test).
5. Review the architecture inspection output, then set `APPROVE_TRAINING = True` to run Stage 6 (LoRA fine-tuning, resumable from Drive checkpoints), Stage 7–8 (Merge & Tensor Preservation Check), Stage 9–11 (llama.cpp build, F16 + Q4_K_M GGUF + F16 `mmproj` export), Stage 12 (YOLOv5n COCO + OCR integration check), and Stage 13 (Real evaluation & deliverables manifest).

---

## Quick CLI Reference

```bash
# Validate cleaned dataset
python scripts/validate_dataset.py --data datasets/combined_v2_clean.jsonl

# Rebuild cleaned dataset & grouped 90/10 splits (preserves original combined.jsonl)
python scripts/prepare_dataset.py

# Download & verify SmolVLM-500M-Instruct (after approval, on Colab/GPU)
python scripts/download_model.py --inspect-arch --run-smoke-test

# Dry-run LoRA target inspection & collation (no training)
python scripts/train.py --dry-run

# Full resumable LoRA training (on Colab T4)
python scripts/train.py --resume auto

# Merge LoRA & verify vision/projector preservation
python scripts/merge_and_verify.py

# Export F16 GGUF, Q4_K_M GGUF, and matching F16 mmproj (requires built llama.cpp)
python scripts/export_gguf.py --llama-dir /content/llama.cpp

# Native TR/EN multimodal chat (default)
python scripts/chat.py

# Optional MarianMT TR↔EN fallback chat
python scripts/chat.py --use-translator

# Real evaluation suite
python scripts/run_tests.py
```

See [POCKETPAL_INTEGRATION.md](POCKETPAL_INTEGRATION.md) for mobile deployment instructions.
