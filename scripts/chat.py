"""
chat.py — SiracLLM V2 Beta
Primary mode: Native Turkish / English multimodal SmolVLM-500M-Instruct chat.
Optional fallback: MarianMT TR↔EN translation pipeline (preserved from translate.py).

CLI commands:
  /image <path>   Ask a question about an image using SmolVLM directly
  /detect <path>  Run independent YOLOv5n COCO object detection
  /read <path>    Read PDF / TXT / Image via external DocumentReader + Tesseract OCR
  /clear          Clear chat history
  /history        Show recent turns
  /help           Show help
  exit / quit / çıkış
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

try:
    from .model import SiracLLM
    from .documents_reader import DocumentReader, is_error
    from .object_detector import get_default_detector
except ImportError:
    from model import SiracLLM
    from documents_reader import DocumentReader, is_error
    from object_detector import get_default_detector

logger = logging.getLogger(__name__)

DEFAULT_MAX_DOC_CHARS = 8000
DEFAULT_MAX_NEW_TOKENS = 256
DEFAULT_MAX_NEW_TOKENS_DOC = 450
DEFAULT_HISTORY_TURNS = 4


class SiracChat:
    """
    Native TR/EN multimodal chat interface for SiracLLM V2 Beta.

    Set `use_translator=True` (or pass a `SiracTranslator` instance) to enable
    the optional MarianMT TR→EN → LLM → EN→TR fallback pipeline.
    """

    def __init__(
        self,
        llm: "SiracLLM | None" = None,
        translator: Any | None = None,
        use_translator: bool = False,
        max_history: int = DEFAULT_HISTORY_TURNS,
        max_doc_chars: int = DEFAULT_MAX_DOC_CHARS,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        max_new_tokens_doc: int = DEFAULT_MAX_NEW_TOKENS_DOC,
        verbose: bool = False,
    ) -> None:
        self.verbose = verbose
        self.use_translator = use_translator or (translator is not None)
        self.translator = None

        if self.use_translator:
            if translator is not None:
                self.translator = translator
            else:
                try:
                    from .translate import SiracTranslator
                except ImportError:
                    from translate import SiracTranslator
                self.translator = SiracTranslator()
            self._log("Optional MarianMT translation fallback enabled.")
        else:
            self._log("Native TR/EN SmolVLM mode active.")

        self.llm = llm if llm is not None else SiracLLM()
        self.max_history = max_history
        self.max_doc_chars = max_doc_chars
        self.max_new_tokens = max_new_tokens
        self.max_new_tokens_doc = max_new_tokens_doc
        self.history: list[dict[str, Any]] = []

    def _log(self, msg: str) -> None:
        logger.debug(msg)
        if self.verbose:
            print(f"[SiracLLM] {msg}")

    def _trim_history(self) -> None:
        if self.max_history <= 0:
            self.history.clear()
            return
        self.history = self.history[-(self.max_history * 2):]
        while self.history and self.history[0]["role"] != "user":
            self.history.pop(0)

    def clear_history(self) -> None:
        self.history.clear()

    def _to_model_input(self, text: str) -> str:
        if self.translator is not None:
            return self.translator.to_english(text)
        return text

    def _from_model_output(self, text: str) -> str:
        if self.translator is not None:
            return self.translator.to_turkish(text)
        return text

    def chat(self, user_text: str) -> str:
        """Respond natively in TR/EN, or via optional MarianMT fallback if enabled."""
        model_in = self._to_model_input(user_text)
        self.history.append({"role": "user", "content": model_in})
        model_out = self.llm.generate_messages(self.history, max_new_tokens=self.max_new_tokens)
        self.history.append({"role": "assistant", "content": model_out})
        self._trim_history()
        return self._from_model_output(model_out)

    def ask_image(self, image_path: str | Path, question: str) -> str:
        """Native multimodal VQA using SmolVLM directly."""
        q_in = self._to_model_input(question)
        out = self.llm.generate_with_image(image_path, q_in, max_new_tokens=self.max_new_tokens)
        return self._from_model_output(out)

    def detect_objects(self, image_path: str | Path) -> str:
        """Independent YOLOv5n COCO object detection."""
        return get_default_detector().detect(image_path)

    def ask_document(self, content: str, question: str, add_to_history: bool = False) -> str:
        q_in = self._to_model_input(question)
        prompt = (
            "Analyze the following document and answer the user's question using its content.\n\n"
            f"DOCUMENT:\n{content}\n\n"
            f"QUESTION:\n{q_in}"
        )
        out = self.llm.generate_messages(
            [{"role": "user", "content": prompt}],
            max_new_tokens=self.max_new_tokens_doc,
        )
        if add_to_history:
            self.history.append({"role": "user", "content": q_in})
            self.history.append({"role": "assistant", "content": out})
            self._trim_history()
        return self._from_model_output(out)

    def read_document(self, file_path: str | Path, max_chars: int | None = None) -> str:
        limit = self.max_doc_chars if max_chars is None else max_chars
        return DocumentReader.read_document(file_path, max_chars=limit)


HELP_TEXT = """\
Komutlar / Commands:
  /image <yol>    Görsel hakkında soru sor (native SmolVLM VQA)
  /detect <yol>   YOLOv5n (COCO) ile nesne tespiti yap
  /read <yol>     Belge oku (PDF, TXT, görsel OCR) + soru sor
  /clear          Sohbet geçmişini temizle
  /history        Geçmişi göster
  /help           Yardım
  exit / quit / çıkış
"""


def _handle_read(chat: SiracChat, arg: str) -> None:
    path = arg.strip().strip('"').strip("'")
    if not path:
        print("[SiracLLM] Kullanım: /read <dosya yolu>")
        return
    content = chat.read_document(path)
    if is_error(content):
        print(f"\n[SiracLLM]: {content}")
        return
    if not content.strip():
        print("[SiracLLM] Okunabilir metin bulunamadı.")
        return
    print("\n[SiracLLM] Belge yüklendi.")
    question = input("Belge hakkında soru / Question: ").strip() or "Summarize this document."
    print(f"\nSiracLLM: {chat.ask_document(content, question)}")


def _handle_image(chat: SiracChat, arg: str) -> None:
    path = arg.strip().strip('"').strip("'")
    if not path:
        print("[SiracLLM] Kullanım: /image <görsel yolu>")
        return
    question = input("Görsel hakkında soru / Question: ").strip() or "Describe this image in detail."
    print(f"\nSiracLLM: {chat.ask_image(path, question)}")


def _handle_detect(chat: SiracChat, arg: str) -> None:
    path = arg.strip().strip('"').strip("'")
    if not path:
        print("[SiracLLM] Kullanım: /detect <görsel yolu>")
        return
    print(f"\n[YOLOv5n COCO]: {chat.detect_objects(path)}")


def run_cli(use_translator: bool = False) -> None:
    assistant = SiracChat(use_translator=use_translator, verbose=True)
    while True:
        try:
            user_text = input("\nUser> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n[SiracLLM] Oturum kapatıldı.")
            return
        if not user_text:
            continue
        low = user_text.lower()
        if low in {"exit", "quit", "çıkış"}:
            print("[SiracLLM] Oturum kapatıldı.")
            return
        if low == "/help":
            print(HELP_TEXT)
            continue
        if low == "/clear":
            assistant.clear_history()
            continue
        if low == "/history":
            for m in assistant.history:
                print(f"  {m['role'].capitalize()}: {str(m['content'])[:200]}")
            continue
        if low.startswith("/read "):
            _handle_read(assistant, user_text[6:])
            continue
        if low.startswith("/image "):
            _handle_image(assistant, user_text[7:])
            continue
        if low.startswith("/detect "):
            _handle_detect(assistant, user_text[8:])
            continue
        try:
            print(f"\nSiracLLM: {assistant.chat(user_text)}")
        except Exception as exc:
            logger.exception("chat failed")
            print(f"\n[SiracLLM] Hata: {exc}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(description="SiracLLM V2 Beta CLI")
    p.add_argument(
        "--use-translator",
        action="store_true",
        help="Enable optional MarianMT TR↔EN fallback translation pipeline",
    )
    args = p.parse_args()
    run_cli(use_translator=args.use_translator)
