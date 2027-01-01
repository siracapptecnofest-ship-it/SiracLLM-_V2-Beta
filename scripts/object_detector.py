"""
object_detector.py — SiracLLM V2 Beta
Independent YOLOv5n object detection wrapper (pretrained 80-class COCO checkpoint).

NOTE: Custom YOLOv5n training was SKIPPED because no labeled custom dataset or
sirac_yolo.yaml was supplied. Weights remain independent from the GGUF language model.

Thread-safe, cached, batch-capable.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Iterable

logger = logging.getLogger(__name__)

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import numpy as np  # noqa: F401
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    import pandas as pd  # noqa: F401
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False


PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Fixed path: archive ships vision/yolov5n.pt (not yolov5n_base.pt)
DEFAULT_WEIGHTS = PROJECT_ROOT / "vision" / "yolov5n.pt"
DEFAULT_REPO = PROJECT_ROOT / "yolov5_repo"
DEFAULT_CONF = 0.35
DEFAULT_IOU = 0.45
DEFAULT_BATCH_SIZE = 16


class ObjectDetector:
    """
    Independent YOLOv5n detector (pretrained COCO 80 classes by default).

    Design:
      - Models are cached per (weights, repo, device).
      - `_model_lock` guards loading, `_infer_lock` guards inference + conf/iou.
      - `detect()` handles a single image, `detect_batch()` handles multiple images,
        `detect_structured()` returns JSON-friendly dicts with counts & max confidences.
    """

    _models: dict[tuple[str, str, str], object] = {}
    _model_lock = threading.Lock()
    _infer_lock = threading.Lock()

    def __init__(
        self,
        weights_path: str | Path | None = None,
        repo_path: str | Path | None = None,
        conf: float = DEFAULT_CONF,
        iou: float = DEFAULT_IOU,
        device: str | None = None,
    ) -> None:
        self.weights_path = Path(weights_path) if weights_path else DEFAULT_WEIGHTS
        self.repo_path = Path(repo_path) if repo_path else DEFAULT_REPO
        self.conf = conf
        self.iou = iou
        self.device = device

        self._model = None
        self._load_error: str | None = None

        for ok, name in (
            (HAS_TORCH, "Torch"),
            (HAS_NUMPY, "NumPy"),
            (HAS_PANDAS, "Pandas"),
        ):
            if not ok:
                self._load_error = f"{name} not available."
                logger.warning("[ObjectDetector] %s", self._load_error)
                return

        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        try:
            self._ensure_loaded()
        except Exception as exc:
            self._load_error = str(exc)
            logger.exception("[ObjectDetector] Model load failed")

    def _ensure_loaded(self) -> None:
        key = (
            str(self.weights_path.resolve()),
            str(self.repo_path.resolve()),
            str(self.device),
        )
        model = self._models.get(key)
        if model is None:
            with self._model_lock:
                model = self._models.get(key)
                if model is None:
                    if not self.weights_path.exists():
                        raise FileNotFoundError(
                            f"YOLO weights not found: {self.weights_path}"
                        )
                    if not self.repo_path.exists():
                        raise FileNotFoundError(
                            f"YOLOv5 repo not found: {self.repo_path}. "
                            "Clone https://github.com/ultralytics/yolov5 into yolov5_repo/."
                        )

                    logger.info(
                        "[ObjectDetector] Loading YOLOv5n from %s on %s",
                        self.weights_path,
                        self.device,
                    )
                    model = torch.hub.load(
                        str(self.repo_path),
                        "custom",
                        path=str(self.weights_path),
                        source="local",
                        verbose=False,
                    )
                    model.to(self.device)
                    model.eval()
                    self._models[key] = model

        self._model = model

    @property
    def is_ready(self) -> bool:
        return self._model is not None and self._load_error is None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def _unavailable(self) -> str:
        return f"Object detection unavailable: {self._load_error or 'model not loaded'}"

    def _run(self, sources: list[str]) -> list:
        with self._infer_lock:
            model = self._model
            model.conf = self.conf
            model.iou = self.iou
            return model(sources).pandas().xyxy

    @staticmethod
    def _summarize(df) -> str:
        if df.empty:
            return "No objects detected."
        counts = df["name"].value_counts()
        detections = ", ".join(f"{count}x {name}" for name, count in counts.items())
        return f"Detected: {detections}"

    def detect(self, image_path: str | Path) -> str:
        if not self.is_ready:
            return self._unavailable()
        path = Path(image_path)
        if not path.is_file():
            return f"Detection error: file not found: {path}"
        try:
            return self._summarize(self._run([str(path)])[0])
        except Exception as exc:
            logger.exception("[ObjectDetector] detect failed: %s", path)
            return f"Detection error: {exc}"

    def detect_batch(
        self,
        image_paths: Iterable[str | Path],
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> list[str]:
        paths = [Path(p) for p in image_paths]
        if not paths:
            return []
        if not self.is_ready:
            return [self._unavailable()] * len(paths)

        batch_size = max(1, int(batch_size))
        results_map: dict[Path, str] = {}
        existing = list(dict.fromkeys(p for p in paths if p.is_file()))
        for p in paths:
            if not p.is_file():
                results_map[p] = f"Detection error: file not found: {p}"

        for i in range(0, len(existing), batch_size):
            chunk = existing[i : i + batch_size]
            try:
                dfs = self._run([str(p) for p in chunk])
                for p, df in zip(chunk, dfs):
                    results_map[p] = self._summarize(df)
            except Exception as exc:
                logger.exception("[ObjectDetector] detect_batch failed")
                for p in chunk:
                    results_map[p] = f"Detection error: {exc}"

        return [results_map[p] for p in paths]

    def detect_structured(self, image_path: str | Path) -> dict:
        if not self.is_ready:
            return {"error": self._load_error or "model not loaded"}
        path = Path(image_path)
        if not path.is_file():
            return {"error": f"file not found: {path}"}
        try:
            df = self._run([str(path)])[0]
            if df.empty:
                return {"detections": []}
            grouped = (
                df.groupby("name")
                .agg(count=("name", "size"), max_conf=("confidence", "max"))
                .reset_index()
            )
            return {
                "detections": [
                    {
                        "name": row["name"],
                        "count": int(row["count"]),
                        "max_confidence": round(float(row["max_conf"]), 3),
                    }
                    for _, row in grouped.iterrows()
                ]
            }
        except Exception as exc:
            logger.exception("[ObjectDetector] detect_structured failed: %s", path)
            return {"error": str(exc)}


_default_detector: ObjectDetector | None = None
_default_lock = threading.Lock()


def get_default_detector() -> ObjectDetector:
    global _default_detector
    if _default_detector is None:
        with _default_lock:
            if _default_detector is None:
                _default_detector = ObjectDetector()
    return _default_detector


def detect(image_path: str | Path) -> str:
    return get_default_detector().detect(image_path)
