"""ONNX Runtime inference engine for TomatoLeaf AI (EfficientNetB0)."""

from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from disease_info import get_disease_info

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
PLOTS_DIR = MODEL_DIR / "plots"
SAMPLES_DIR = BASE_DIR / "samples"

DEFAULT_CLASSES = [
    "bacterial_spot",
    "early_blight",
    "healthy",
    "late_blight",
    "leaf_mold",
    "mosaic_virus",
    "septoria_spot",
    "spotted_spider_mites",
    "target_spot",
    "yellow_leaf_curl",
]


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = np.exp(x - np.max(x))
    return shifted / np.sum(shifted)


class TomatoLeafClassifier:
    """Lightweight CPU inference wrapper around the trained EfficientNetB0 ONNX graph."""

    def __init__(self, model_dir: Path = MODEL_DIR) -> None:
        self.model_dir = model_dir
        self.class_names: List[str] = self._load_class_names()
        self.metrics: Dict[str, Any] = self._load_metrics()
        self.input_size: Tuple[int, int] = self._resolve_input_size()
        self.model_path: Path = self._resolve_model_path()

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name: str = self.session.get_inputs()[0].name

    def _load_class_names(self) -> List[str]:
        path = self.model_dir / "class_names.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return list(DEFAULT_CLASSES)

    def _load_metrics(self) -> Dict[str, Any]:
        path = self.model_dir / "training_metrics.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return {}

    def _resolve_input_size(self) -> Tuple[int, int]:
        size = self.metrics.get("input_size")
        if isinstance(size, list) and len(size) >= 2:
            return int(size[0]), int(size[1])
        return (224, 224)

    def _resolve_model_path(self) -> Path:
        candidates = sorted(self.model_dir.glob("*.onnx"))
        if not candidates:
            raise FileNotFoundError(f"No ONNX model file found inside {self.model_dir}")
        return candidates[0]

    def preprocess(self, image: Image.Image) -> Tuple[np.ndarray, Dict[str, Any]]:
        orig_format = image.format or "IMAGE"
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        orig_w, orig_h = rgb.size
        resized = rgb.resize(self.input_size, Image.Resampling.BILINEAR)
        # EfficientNetB0 includes built-in rescaling expecting float32 RGB in [0, 255]
        arr = np.asarray(resized, dtype=np.float32)
        batch = np.expand_dims(arr, axis=0)
        return batch, {
            "width": orig_w,
            "height": orig_h,
            "format": orig_format,
            "model_input": f"{self.input_size[0]}x{self.input_size[1]} RGB",
        }

    def predict_pil(self, image: Image.Image) -> Dict[str, Any]:
        batch, img_meta = self.preprocess(image)
        t0 = time.perf_counter()
        raw_out = self.session.run(None, {self.input_name: batch})[0][0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        probs = np.asarray(raw_out, dtype=np.float64)
        if np.min(probs) < -1e-4 or abs(float(np.sum(probs)) - 1.0) > 1e-2:
            probs = _softmax(probs)
        else:
            probs = np.clip(probs, 0.0, 1.0)
            total = float(np.sum(probs))
            if total > 0:
                probs = probs / total

        ranked = np.argsort(probs)[::-1]
        top_idx = int(ranked[0])
        pred_class = self.class_names[top_idx]
        confidence = float(probs[top_idx]) * 100.0

        predictions = []
        for idx in ranked:
            cls = self.class_names[int(idx)]
            info = get_disease_info(cls)
            predictions.append(
                {
                    "class_id": cls,
                    "name_id": info["name_id"],
                    "name_en": info["name_en"],
                    "category": info["category"],
                    "probability": round(float(probs[int(idx)]) * 100.0, 2),
                }
            )

        return {
            "predicted_class": pred_class,
            "confidence": round(confidence, 2),
            "disease": get_disease_info(pred_class),
            "predictions": predictions,
            "inference_ms": round(elapsed_ms, 2),
            "image_info": img_meta,
            "architecture": self.metrics.get("model_architecture", "EfficientNetB0"),
            "engine": "ONNX Runtime (CPU)",
        }

    def predict_bytes(self, raw_bytes: bytes) -> Dict[str, Any]:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            return self.predict_pil(img)
