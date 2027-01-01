"""
documents_reader.py — SiraçLLM v2
PDF, görsel ve metin dosyalarından içerik çıkarma.
OCR (Tesseract) + nesne tespiti (ObjectDetector'a devredilir).

Tüm public fonksiyonlar str döndürür. Hatalar ERROR_PREFIX ile başlar,
is_error() ile ayırt edilebilir. Hata mesajları tutarlılık için İngilizcedir.
"""

from __future__ import annotations

import functools
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import fitz  # PyMuPDF
import pytesseract
from PIL import Image, ImageOps

if TYPE_CHECKING:
    from .object_detector import ObjectDetector

logger = logging.getLogger(__name__)

try:
    import cv2
    import numpy as np
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


# --- Sabitler ---
OCR_LANG = "tur+eng"
OCR_CONFIG = "--oem 3 --psm 3"          # genel sayfa düzeni
OCR_CONFIG_SPARSE = "--oem 3 --psm 6"   # tek blok / seyrek metin
OCR_TIMEOUT = 60                        # saniye, takılan OCR'ı keser
DEFAULT_MAX_CHARS = 12000
MIN_TEXT_FOR_OCR = 20                   # sayfada bundan az karakter varsa OCR
PDF_RENDER_SCALE = 2.0
UPSCALE_BELOW = 1800                    # px, küçük görselleri büyüt

ERROR_PREFIX = "Document reading error: "
TRUNCATED_MARK = "\n...[truncated]"
TEXT_SUFFIXES = frozenset({".txt", ".md", ".json", ".jsonl", ".csv", ".log"})


class DocumentError(Exception):
    """Beklenen, kullanıcıya gösterilebilir okuma hatası (İngilizce mesaj)."""


def is_error(text: str) -> bool:
    """Bir okuma sonucunun hata mesajı olup olmadığını söyler."""
    return text.startswith(ERROR_PREFIX)


def _safe(func: Callable[..., str]) -> Callable[..., str]:
    """Public okuyucuları sarar: istisna fırlatmaz, ERROR_PREFIX'li str döner.
    DocumentError beklenen hatadır, loglanmaz; diğerleri loglanır."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs) -> str:
        try:
            return func(*args, **kwargs)
        except DocumentError as e:
            return f"{ERROR_PREFIX}{e}"
        except Exception as e:
            logger.exception("%s failed", func.__name__)
            return f"{ERROR_PREFIX}{e}"
    return wrapper


def _truncate(text: str, max_chars: int) -> str:
    if max_chars and len(text) > max_chars:
        return text[:max_chars] + TRUNCATED_MARK
    return text


class DocumentReader:
    """Stateless belge okuyucu. Nesne tespiti ObjectDetector'a devredilir."""

    SUPPORTED_IMAGES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})

    # ------------------------------------------------------------------
    # Yardımcılar
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve(file_path: str | Path) -> Path:
        path = Path(file_path)
        if not path.is_file():
            raise DocumentError("File not found.")
        return path

    @staticmethod
    def _preprocess(image: Image.Image, aggressive: bool = False) -> Image.Image:
        """
        Görseli OCR için hazırla.

        aggressive=False: gri tonlama + gerekirse büyütme (ekran görüntüsü,
                          temiz belge için güvenli varsayılan).
        aggressive=True:  ek olarak blur + adaptif eşikleme (gürültülü,
                          eşitsiz aydınlatılmış taramalar için).
        """
        image = ImageOps.exif_transpose(image).convert("RGB")
        if not HAS_CV2:
            return image

        gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
        if max(gray.shape) < UPSCALE_BELOW:
            gray = cv2.resize(
                gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC
            )
        if not aggressive:
            return Image.fromarray(gray)

        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        thresh = cv2.adaptiveThreshold(
            blurred, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=31, C=11,
        )
        return Image.fromarray(thresh)

    @staticmethod
    def _ocr(image: Image.Image, aggressive: bool, sparse: bool) -> str:
        """Ön işleme + Tesseract. Tüm OCR çağrıları buradan geçer."""
        processed = DocumentReader._preprocess(image, aggressive)
        config = OCR_CONFIG_SPARSE if sparse else OCR_CONFIG
        return pytesseract.image_to_string(
            processed, lang=OCR_LANG, config=config, timeout=OCR_TIMEOUT
        ).strip()

    @staticmethod
    def _ocr_pdf_page(
        page: "fitz.Page", aggressive: bool = False, sparse: bool = False
    ) -> str:
        pix = page.get_pixmap(
            matrix=fitz.Matrix(PDF_RENDER_SCALE, PDF_RENDER_SCALE),
            alpha=False,
        )
        image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        return DocumentReader._ocr(image, aggressive, sparse)

    @staticmethod
    def _detect(path: Path, detector: "ObjectDetector | None") -> str:
        """Nesne tespiti. Hatası OCR sonucunu asla etkilemez.
        ObjectDetector.detect() zaten str döndürür."""
        try:
            if detector is None:
                from .object_detector import get_default_detector
                detector = get_default_detector()
            return detector.detect(str(path))
        except Exception as e:
            logger.exception("detection failed: %s", path)
            return f"Detection error: {e}"

    # ------------------------------------------------------------------
    # Metin
    # ------------------------------------------------------------------
    @staticmethod
    @_safe
    def read_txt(
        file_path: str | Path, max_chars: int = DEFAULT_MAX_CHARS
    ) -> str:
        """
        UTF-8 metin dosyasını oku.

        - BOM atılır.
        - Geçersiz baytlar bilerek "�" olarak bırakılır (errors="replace"):
          dosya gerçekten bozuksa bu görünür olsun, sessizce silinmesin.
        - max_chars: karakter limiti, 0 = sınırsız. Dosyanın tamamı belleğe
          alınmaz, yalnızca limit kadarı okunur.
        """
        path = DocumentReader._resolve(file_path)
        with path.open("r", encoding="utf-8-sig", errors="replace") as f:
            text = f.read(max_chars + 1) if max_chars else f.read()
        return _truncate(text, max_chars)

    # ------------------------------------------------------------------
    # PDF
    # ------------------------------------------------------------------
    @staticmethod
    @_safe
    def read_pdf(
        file_path: str | Path,
        max_chars: int = DEFAULT_MAX_CHARS,
        max_pages: int | None = None,
        aggressive: bool = False,
        sparse: bool = False,
    ) -> str:
        """
        PDF'i oku. Sayfada metin azsa OCR'a düşer.

        max_chars:  sonucun karakter limiti (0 = sınırsız; "[truncated]"
                    işareti hariç). Limit dolunca sonraki sayfalara OCR
                    harcanmaz.
        max_pages:  en fazla bu kadar sayfa oku (None = hepsi).
        aggressive: OCR ön işlemesinde eşikleme uygula. Taranmış PDF'lerde
                    sonuç kötüyse True dene; temiz belgelerde bozabilir.
        sparse:     OCR'da seyrek metin / tek blok modu (psm 6).
        """
        path = DocumentReader._resolve(file_path)
        pages: list[str] = []
        total = 0  # birleştirilmiş sonucun şu anki gerçek uzunluğu

        with fitz.open(path) as pdf:
            if pdf.needs_pass:
                raise DocumentError("PDF is password protected.")

            for number, page in enumerate(pdf, 1):
                if max_pages and number > max_pages:
                    break
                if max_chars and total >= max_chars:
                    pages.append(TRUNCATED_MARK)
                    break

                text = page.get_text("text").strip()
                if len(text) < MIN_TEXT_FOR_OCR:
                    text = DocumentReader._ocr_pdf_page(
                        page, aggressive, sparse
                    )

                block = f"\n--- Page {number} ---\n{text}"
                sep = 1 if pages else 0  # "\n".join ayırıcısı

                if max_chars and total + sep + len(block) > max_chars:
                    remaining = max_chars - total - sep
                    if remaining > 0:
                        pages.append(block[:remaining] + TRUNCATED_MARK)
                    else:
                        pages.append(TRUNCATED_MARK)
                    break

                pages.append(block)
                total += sep + len(block)

        return "\n".join(pages)

    # ------------------------------------------------------------------
    # Görsel
    # ------------------------------------------------------------------
    @staticmethod
    @_safe
    def read_image(
        file_path: str | Path,
        aggressive: bool = False,
        sparse: bool = False,
        max_chars: int = DEFAULT_MAX_CHARS,
    ) -> str:
        """Görselden yalnızca OCR metni çıkar.
        sparse=True: seyrek metin / tek blok için (psm 6)."""
        path = DocumentReader._resolve(file_path)
        with Image.open(path) as image:
            text = DocumentReader._ocr(image, aggressive, sparse)
        return _truncate(text, max_chars)

    @staticmethod
    @_safe
    def read_image_with_detection(
        file_path: str | Path,
        detector: "ObjectDetector | None" = None,
        aggressive: bool = False,
        sparse: bool = False,
        max_chars: int = DEFAULT_MAX_CHARS,
    ) -> str:
        """
        Görselden nesne tespiti + OCR metni çıkar.

        detector: özel ObjectDetector (yoksa varsayılan singleton).
        Tespit başarısız olursa OCR metni yine döner; hata [OBJECTS]
        satırında görünür.
        """
        path = DocumentReader._resolve(file_path)
        with Image.open(path) as image:
            ocr_text = DocumentReader._ocr(image, aggressive, sparse)

        detection = DocumentReader._detect(path, detector)
        return f"[OBJECTS] {detection}\n\n[TEXT]\n{_truncate(ocr_text, max_chars)}"

    # ------------------------------------------------------------------
    # Otomatik yönlendirme
    # ------------------------------------------------------------------
    @staticmethod
    @_safe
    def read_document(
        file_path: str | Path, max_chars: int = DEFAULT_MAX_CHARS
    ) -> str:
        """Uzantıya göre uygun okuyucuyu seç (command_router için).
        max_chars seçilen okuyucuya iletilir (0 = sınırsız)."""
        path = DocumentReader._resolve(file_path)
        suffix = path.suffix.lower()

        if suffix == ".pdf":
            return DocumentReader.read_pdf(path, max_chars=max_chars)
        if suffix in DocumentReader.SUPPORTED_IMAGES:
            return DocumentReader.read_image(path, max_chars=max_chars)
        if suffix in TEXT_SUFFIXES:
            return DocumentReader.read_txt(path, max_chars=max_chars)
        raise DocumentError(f"Unsupported file type: {suffix or 'unknown'}.")


# ----------------------------------------------------------------------
# Geriye dönük uyumluluk
# ----------------------------------------------------------------------
read_txt = DocumentReader.read_txt
read_pdf = DocumentReader.read_pdf
read_image = DocumentReader.read_image
read_image_with_detection = DocumentReader.read_image_with_detection
read_document = DocumentReader.read_document

__all__ = [
    "DocumentReader", "DocumentError", "is_error", "ERROR_PREFIX",
    "read_txt", "read_pdf", "read_image",
    "read_image_with_detection", "read_document",
]