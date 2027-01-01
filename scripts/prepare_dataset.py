"""
prepare_dataset.py — SiracLLM V2 Beta
Safely builds cleaned datasets, grouped 90/10 train/val splits, and
SmolVLM chat-messages JSONL files from datasets/combined.jsonl.

NEVER modifies or overwrites datasets/combined.jsonl or datasets/random_data.jsonl.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
SRC_COMBINED = BASE / "datasets" / "combined.jsonl"
OUT_CLEAN = BASE / "datasets" / "combined_v2_clean.jsonl"
OUT_TRAIN = BASE / "datasets" / "train_90.jsonl"
OUT_VAL = BASE / "datasets" / "val_10.jsonl"
OUT_TRAIN_MSG = BASE / "datasets" / "train_smolvlm_messages.jsonl"
OUT_VAL_MSG = BASE / "datasets" / "val_smolvlm_messages.jsonl"

PLACEHOLDER_RE = re.compile(r"\[[^\]]+\]")
EXCLUDE_SMOLLM_QUESTIONS = (
    "describe the relationship between you and smollm2.",
    "explain what 360 million parameters means.",
    "does your developer own the original smollm2 model?",
)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _to_smolvlm(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        user_text = f"{r['instruction']}\n\n{r['input']}".strip() if r["input"] else r["instruction"]
        out.append({
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": user_text}]},
                {"role": "assistant", "content": [{"type": "text", "text": r["output"]}]},
            ],
            "modality": "text",
        })
    return out


def prepare(seed: int = 42, val_ratio: float = 0.10) -> dict:
    if not SRC_COMBINED.is_file():
        raise FileNotFoundError(f"Source dataset not found: {SRC_COMBINED}")

    cleaned: list[dict] = []
    excluded_placeholders = 0
    excluded_smollm2 = 0
    updated_smolvlm = 0

    with SRC_COMBINED.open("r", encoding="utf-8-sig") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            item = json.loads(s)
            inst = item["instruction"].strip()
            inp = item.get("input", "").strip()
            out = item["output"].strip()
            if not inst or not out:
                continue
            if PLACEHOLDER_RE.search(inst) or PLACEHOLDER_RE.search(out):
                excluded_placeholders += 1
                continue
            if inst.casefold() in EXCLUDE_SMOLLM_QUESTIONS:
                excluded_smollm2 += 1
                continue
            low = f"{inst} {inp} {out}".lower()
            if "smollm" in low or "360m" in low or "360 million" in low:
                out = (
                    out.replace("HuggingFaceTB/SmolLM2-360M-Instruct", "HuggingFaceTB/SmolVLM-500M-Instruct")
                       .replace(
                           "the SmolLM2 360M model, which has approximately 360 million parameters",
                           "the HuggingFaceTB/SmolVLM-500M-Instruct multimodal model, which has approximately 500 million parameters",
                       )
                       .replace("the SmolLM2 base model", "the HuggingFaceTB/SmolVLM-500M-Instruct base model")
                )
                updated_smolvlm += 1
            cleaned.append({"instruction": inst, "input": inp, "output": out})

    _write_jsonl(OUT_CLEAN, cleaned)

    rng = random.Random(seed)
    groups: dict[str, list[dict]] = {}
    for r in cleaned:
        groups.setdefault(r["instruction"].casefold(), []).append(r)

    keys = sorted(groups.keys())
    rng.shuffle(keys)
    target_val = round(len(cleaned) * val_ratio)
    train_rows, val_rows = [], []
    for k in keys:
        bucket = groups[k]
        if len(val_rows) < target_val and len(val_rows) + len(bucket) <= target_val + 1:
            val_rows.extend(bucket)
        else:
            train_rows.extend(bucket)

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    _write_jsonl(OUT_TRAIN, train_rows)
    _write_jsonl(OUT_VAL, val_rows)
    _write_jsonl(OUT_TRAIN_MSG, _to_smolvlm(train_rows))
    _write_jsonl(OUT_VAL_MSG, _to_smolvlm(val_rows))

    stats = {
        "cleaned_total": len(cleaned),
        "excluded_placeholders": excluded_placeholders,
        "excluded_smollm2": excluded_smollm2,
        "updated_smolvlm": updated_smolvlm,
        "train_90": len(train_rows),
        "val_10": len(val_rows),
    }
    print("[SiracLLM] Dataset preparation complete:", json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    prepare()
