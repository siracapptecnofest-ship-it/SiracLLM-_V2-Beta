# PocketPal Integration Guide — SiracLLM V2 Beta

SiracLLM V2 Beta is distributed as a **two-file multimodal GGUF bundle** produced from the merged `HuggingFaceTB/SmolVLM-500M-Instruct` checkpoint:

| File | Role | Precision |
| :--- | :--- | :--- |
| `SiracLLM-V2-Beta-Q4_K_M.gguf` | Main language model decoder | `Q4_K_M` |
| `mmproj-SiracLLM-V2-Beta-f16.gguf` | Matching multimodal vision projector (from the exact same merged checkpoint) | `F16` |

> **Important:**
> - Always keep **both files together** as a matched pair from the same build. Do not pair `SiracLLM-V2-Beta-Q4_K_M.gguf` with an unrelated `mmproj` file.
> - **YOLOv5n (`vision/yolov5n.pt`)** is a separate independent detector and is **NOT** embedded inside the GGUF.
> - **OCR (`documents_reader.py`)** uses external Tesseract OCR (`tur+eng`) and PyMuPDF; it is **NOT** bundled inside the GGUF.
> - **Status check:** GGUF and `mmproj` files are only finalized **after** you run Stages 9–11 in `SiracLLM_V2_Beta_Training.ipynb` on Google Colab and verify `outputs/gguf/export_manifest.json`.

---

## Step 1 — Copy Deliverables to Your Phone

From Google Drive (`MyDrive/SiracLLM_V2_Beta/outputs/gguf/`), download:
1. `SiracLLM-V2-Beta-Q4_K_M.gguf`
2. `mmproj-SiracLLM-V2-Beta-f16.gguf`

---

## Step 2 — Import into PocketPal AI

1. Open **PocketPal AI** on Android or iOS.
2. Go to **Models** → **+ (Add Model)** → **Add Local Model**.
3. Select `SiracLLM-V2-Beta-Q4_K_M.gguf`.
4. Open the model's **Settings / Vision Projector (mmproj)** option (available in PocketPal versions supporting multimodal GGUF via `llama.cpp` `libmtmd`).
5. Attach **`mmproj-SiracLLM-V2-Beta-f16.gguf`**.
   - If your PocketPal version does not yet show a local `mmproj` selector for custom models, update PocketPal to the latest release supporting SmolVLM / `mmproj`, or run via `llama-mtmd-cli` / `llama-server` on desktop/Termux (see Step 4).

---

## Step 3 — Recommended Generation Settings

- **Context length (`n_ctx`):** `4096` (minimum `2048`; vision tokens consume additional context)
- **Temperature:** `0.5 – 0.7`
- **Top-P:** `0.9`
- **Repeat Penalty:** `1.08 – 1.12`
- **Max tokens:** `256 – 512`
- **Optional System Prompt:**
  ```text
  You are SiracLLM V2 Beta, an experimental multimodal AI assistant developed by Muhammed Siraç in Syria. You respond helpfully and consistently in Turkish and English, discuss Islam respectfully and accurately without fabricating quotes or rulings, and stay honest about your limitations.
  ```

---

## Step 4 — Verify with `llama.cpp` (Desktop / Colab / Termux)

```bash
# Text-only test
./llama.cpp/build/bin/llama-mtmd-cli \
  -m outputs/gguf/SiracLLM-V2-Beta-Q4_K_M.gguf \
  --mmproj outputs/gguf/mmproj-SiracLLM-V2-Beta-f16.gguf \
  -c 4096 -p "Sen kimsin? Seni kim geliştirdi?"

# Vision + text test
./llama.cpp/build/bin/llama-mtmd-cli \
  -m outputs/gguf/SiracLLM-V2-Beta-Q4_K_M.gguf \
  --mmproj outputs/gguf/mmproj-SiracLLM-V2-Beta-f16.gguf \
  --image sample.jpg -c 4096 -p "Describe what you see in this image."
```

## Step 5 — Honest Expectations
- Built on a compact ~500M parameter base (`SmolVLM-500M-Instruct`), so it runs quickly on mobile devices but has smaller reasoning capacity than multi-billion-parameter cloud models.
- Vision understanding comes from the **preserved pretrained SmolVLM vision encoder & projector** (no custom image-text LoRA data was supplied).
- Fine-tuning focused on **Turkish/English identity, conversational behavior, and Islamic knowledge/expressions** from the cleaned dataset (`datasets/combined_v2_clean.jsonl`, 465 records).
