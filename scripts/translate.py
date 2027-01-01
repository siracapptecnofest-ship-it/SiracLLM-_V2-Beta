"""
translate.py — SiraçLLM v2
MarianMT tabanlı TR↔EN çeviri.
Batch + LRU cache + otomatik cihaz seçimi.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass
from typing import Iterable

import torch
from transformers import MarianMTModel, MarianTokenizer

logger = logging.getLogger(__name__)

TR_EN_MODEL = "Helsinki-NLP/opus-mt-tr-en"
EN_TR_MODEL = "Helsinki-NLP/opus-mt-tc-big-en-tr"


@dataclass
class TranslateConfig:
    tr_en_name: str = TR_EN_MODEL
    en_tr_name: str = EN_TR_MODEL
    device: str | None = None  # None → auto
    max_input_length: int = 256
    max_new_tokens: int = 256
    num_beams: int = 1
    cache_size: int = 1024


class _LRUCache:
    """Basit LRU önbellek (tek thread varsayımı)."""

    def __init__(self, max_size: int) -> None:
        self.max_size = max_size
        self._data: OrderedDict[str, str] = OrderedDict()

    def get(self, key: str) -> str | None:
        if key not in self._data:
            return None
        self._data.move_to_end(key)
        return self._data[key]

    def set(self, key: str, value: str) -> None:
        self._data[key] = value
        self._data.move_to_end(key)
        while len(self._data) > self.max_size:
            self._data.popitem(last=False)

    def clear(self) -> None:
        self._data.clear()


class SiracTranslator:
    """TR↔EN çeviri. İki MarianMT modeli taşır; batch + cache destekli."""

    def __init__(self, config: TranslateConfig | None = None) -> None:
        self.config = config or TranslateConfig()
        self.device = self.config.device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        logger.info(
            "[Sirac] Loading TR-EN translator: %s (device=%s)",
            self.config.tr_en_name, self.device,
        )
        self.tr_en_tokenizer = MarianTokenizer.from_pretrained(
            self.config.tr_en_name
        )
        self.tr_en_model = (
            MarianMTModel.from_pretrained(self.config.tr_en_name)
            .to(self.device).eval()
        )

        logger.info(
            "[Sirac] Loading EN-TR translator: %s",
            self.config.en_tr_name,
        )
        self.en_tr_tokenizer = MarianTokenizer.from_pretrained(
            self.config.en_tr_name
        )
        self.en_tr_model = (
            MarianMTModel.from_pretrained(self.config.en_tr_name)
            .to(self.device).eval()
        )

        self._tr_en_cache = _LRUCache(self.config.cache_size)
        self._en_tr_cache = _LRUCache(self.config.cache_size)
        logger.info("[Sirac] Translation engine ready on %s.", self.device)

    # ------------------------------------------------------------------
    # Toplu çeviri
    # ------------------------------------------------------------------
    def _translate_batch(
        self,
        texts: list[str],
        tokenizer: MarianTokenizer,
        model: MarianMTModel,
    ) -> list[str]:
        if not texts:
            return []

        inputs = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.config.max_input_length,
        ).to(self.device)

        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                num_beams=self.config.num_beams,
            )

        return [
            t.strip()
            for t in tokenizer.batch_decode(output, skip_special_tokens=True)
        ]

    # ------------------------------------------------------------------
    # Tek metin (cache'li)
    # ------------------------------------------------------------------
    def to_english(self, text: str) -> str:
        if not text:
            return ""
        cached = self._tr_en_cache.get(text)
        if cached is not None:
            return cached
        result = self._translate_batch(
            [text], self.tr_en_tokenizer, self.tr_en_model
        )[0]
        self._tr_en_cache.set(text, result)
        return result

    def to_turkish(self, text: str) -> str:
        if not text:
            return ""
        cached = self._en_tr_cache.get(text)
        if cached is not None:
            return cached
        result = self._translate_batch(
            [text], self.en_tr_tokenizer, self.en_tr_model
        )[0]
        self._en_tr_cache.set(text, result)
        return result

    # ------------------------------------------------------------------
    # Batch API
    # ------------------------------------------------------------------
    def translate_batch(
        self, texts: Iterable[str], direction: str = "tr-en"
    ) -> list[str]:
        """
        Toplu çeviri. Cache'te olanlar atlanır, yalnızca yeniler modele gider.

        direction: "tr-en" veya "en-tr"
        """
        if direction not in {"tr-en", "en-tr"}:
            raise ValueError(f"Unsupported direction: {direction}")

        tokenizer = (
            self.tr_en_tokenizer if direction == "tr-en" else self.en_tr_tokenizer
        )
        model = self.tr_en_model if direction == "tr-en" else self.en_tr_model
        cache = (
            self._tr_en_cache if direction == "tr-en" else self._en_tr_cache
        )

        texts = list(texts)
        if not texts:
            return []

        results: list[str | None] = [None] * len(texts)
        missing_indices: list[int] = []
        missing_texts: list[str] = []

        for i, t in enumerate(texts):
            if not t:
                results[i] = ""
                continue
            cached = cache.get(t)
            if cached is not None:
                results[i] = cached
            else:
                missing_indices.append(i)
                missing_texts.append(t)

        if missing_texts:
            translated = self._translate_batch(
                missing_texts, tokenizer, model
            )
            for i, src, tgt in zip(
                missing_indices, missing_texts, translated
            ):
                cache.set(src, tgt)
                results[i] = tgt

        return [r or "" for r in results]


# --- CLI (manuel test için) ---
def _cli() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    translator = SiracTranslator()

    while True:
        try:
            text = input("\nTürkçe: ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not text or text.lower() in {"exit", "quit", "çıkış"}:
            break
        english = translator.to_english(text)
        print(f"English: {english}")
        turkish = translator.to_turkish(english)
        print(f"Türkçe: {turkish}")


if __name__ == "__main__":
    _cli()