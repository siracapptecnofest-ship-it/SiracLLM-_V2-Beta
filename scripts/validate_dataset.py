"""
validate_dataset.py — SiracLLM V2 Beta
Quality validator for JSONL instruction datasets.
Checks: JSON syntax, schema, empty records, duplicates, bracketed placeholders,
stale SmolLM2/360M references, and TR/EN language counts.

Usage:
    python scripts/validate_dataset.py
    python scripts/validate_dataset.py --data datasets/combined_v2_clean.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = PROJECT_ROOT / "datasets" / "combined_v2_clean.jsonl"
REQUIRED_FIELDS = ("instruction", "output")
OPTIONAL_FIELDS = ("input",)
PLACEHOLDER_RE = re.compile(r"\[[^\]]+\]")
STALE_RE = re.compile(r"\b(smollm2?|360m|360 million)\b", re.IGNORECASE)
TR_CHARS = set("çğıöşüÇĞİÖŞÜ")


@dataclass
class ValidationReport:
    total: int = 0
    duplicates: int = 0
    placeholders: int = 0
    stale_refs: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors and self.duplicates == 0 and self.placeholders == 0 and self.stale_refs == 0


def _rough_lang(text: str) -> str:
    if any(c in TR_CHARS for c in text):
        return "tr"
    words = set(re.findall(r"[a-z]+", text.lower()))
    if words & {"bir", "ve", "bu", "için", "evet", "hayır", "tamam", "merhaba", "selam", "sen", "ben", "kim", "nasıl", "ne"}:
        return "tr"
    return "en"


def validate(path: Path, max_errors: int = 50) -> tuple[ValidationReport, list[dict[str, str]]]:
    report = ValidationReport()
    if not path.is_file():
        report.errors.append(f"File not found: {path}")
        return report, []

    records: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()

    with path.open("r", encoding="utf-8-sig") as f:
        for lineno, line in enumerate(f, 1):
            if len(report.errors) >= max_errors:
                report.errors.append(f"Stopped after {max_errors} errors.")
                break
            s = line.strip()
            if not s:
                continue
            try:
                item = json.loads(s)
            except json.JSONDecodeError as exc:
                report.errors.append(f"Line {lineno}: JSON error: {exc}")
                continue
            if not isinstance(item, dict):
                report.errors.append(f"Line {lineno}: not a JSON object")
                continue
            missing = [k for k in REQUIRED_FIELDS if k not in item]
            if missing:
                report.errors.append(f"Line {lineno}: missing {missing}")
                continue
            bad = [k for k in (*REQUIRED_FIELDS, *OPTIONAL_FIELDS) if k in item and not isinstance(item[k], str)]
            if bad:
                report.errors.append(f"Line {lineno}: non-string fields {bad}")
                continue

            inst = item["instruction"].strip()
            inp = item.get("input", "").strip()
            out = item["output"].strip()
            if not inst or not out:
                report.errors.append(f"Line {lineno}: empty instruction or output")
                continue

            key = (inst.casefold(), inp.casefold(), out.casefold())
            if key in seen:
                report.duplicates += 1
            else:
                seen.add(key)

            if PLACEHOLDER_RE.search(inst) or PLACEHOLDER_RE.search(out):
                report.placeholders += 1
            if STALE_RE.search(f"{inst} {inp} {out}"):
                report.stale_refs += 1

            records.append({"instruction": inst, "input": inp, "output": out})
            report.total += 1

    return report, records


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="SiracLLM V2 Beta dataset validator")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--max-errors", type=int, default=50)
    args = p.parse_args(argv)

    report, records = validate(args.data, max_errors=args.max_errors)
    print(f"\n===== SIRACLLM V2 DATASET REPORT: {args.data.name} =====")
    print(f"Total valid records : {report.total}")
    print(f"Duplicates          : {report.duplicates}")
    print(f"Bracket placeholders: {report.placeholders}")
    print(f"Stale SmolLM2 refs  : {report.stale_refs}")
    print(f"Schema/JSON errors  : {len(report.errors)}")
    if records:
        langs = Counter(_rough_lang(r["output"]) for r in records)
        print(f"Output langs (est.) : {dict(langs)}")
    if report.errors:
        for e in report.errors[:10]:
            print(f"  [ERROR] {e}")
    print("STATUS:", "DATASET VALID" if report.ok else "CHECK REQUIRED")
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
