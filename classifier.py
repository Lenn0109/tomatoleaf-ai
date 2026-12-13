"""ONNX Runtime inference engine & two-tier OOD leaf validator for TomatoLeaf AI."""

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

# Calibrated on hold-out test set & non-tomato foliage OOD samples
MIN_CONFIDENCE_PCT = 52.0
UNCERTAIN_CONFIDENCE_PCT = 65.0
MAX_UNCERTAIN_ENTROPY = 0.54


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = np.exp(x - np.max(x))
    return shifted / np.sum(shifted)


def _rgb_to_hsv(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    mask = delta > 1e-6
    rm = mask & (cmax == r)
    gm = mask & (cmax == g)
    bm = mask & (cmax == b)
    h[rm] = 60.0 * (((g[rm] - b[rm]) / delta[rm]) % 6.0)
    h[gm] = 60.0 * (((b[gm] - r[gm]) / delta[gm]) + 2.0)
    h[bm] = 60.0 * (((r[bm] - g[bm]) / delta[bm]) + 4.0)
    s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    return h, s, cmax, r, g, b


def validate_leaf_image(image: Image.Image) -> Dict[str, Any]:
    """Tier-1 botanical & spatial check to reject non-leaf graphics, screenshots, and random objects."""
    rgb_224 = ImageOps.exif_transpose(image).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    arr224 = np.asarray(rgb_224, dtype=np.float32) / 255.0

    rgb_32 = rgb_224.resize((32, 32), Image.Resampling.BOX)
    arr32 = np.asarray(rgb_32, dtype=np.float32) / 255.0

    _, s224, v224, r224, g224, b224 = _rgb_to_hsv(arr224)
    h32, s32, v32, r32, g32, b32 = _rgb_to_hsv(arr32)

    green_32 = (h32 >= 36.0) & (h32 <= 165.0) & (s32 >= 0.13) & (v32 >= 0.10) & (v32 <= 0.95)
    broad_32 = (h32 >= 20.0) & (h32 <= 165.0) & (s32 >= 0.11) & (v32 >= 0.08) & (v32 <= 0.96)
    gdom_32 = (g32 > r32 * 0.90) & (g32 > b32 * 1.04) & (s32 >= 0.10) & (v32 >= 0.10)

    pure_bw = (v224 <= 0.03) | ((s224 <= 0.03) & (v224 >= 0.97))
    neon_224 = (s224 >= 0.90) & (v224 >= 0.72)

    gray = (0.299 * r224 + 0.587 * g224 + 0.114 * b224) * 255.0
    texture_std = float(np.std(gray))
    hf_energy = float(0.5 * (np.mean(np.abs(np.diff(gray, axis=1))) + np.mean(np.abs(np.diff(gray, axis=0)))))

    green_ratio = float(np.mean(green_32))
    broad_ratio = float(np.mean(broad_32))
    gdom_ratio = float(np.mean(gdom_32))
    bw_ratio = float(np.mean(pure_bw))
    neon_ratio = float(np.mean(neon_224))

    reasons: List[str] = []
    if texture_std < 9.0:
        reasons.append("Citra terlalu polos/monoton dan tidak menunjukkan tekstur permukaan daun alami.")
    if bw_ratio > 0.16:
        reasons.append("Citra didominasi warna hitam/putih pekat (ciri tangkapan layar, teks, atau grafis UI).")
    if neon_ratio > 0.045:
        reasons.append("Terdeteksi warna neon/grafis digital yang tidak alami untuk foto daun tomat.")
    if hf_energy > 30.0:
        reasons.append("Pola piksel terlalu acak/berisik (noise), bukan struktur jaringan daun.")
    if green_ratio < 0.075 or broad_ratio < 0.092 or gdom_ratio < 0.030:
        reasons.append(
            "Tidak terdeteksi area dedaunan yang cukup (proporsi warna hijau/klorosis alami terlalu rendah)."
        )

    return {
        "is_valid_leaf": len(reasons) == 0,
        "rejection_stage": "non_leaf_visual" if reasons else None,
        "reasons": reasons,
        "metrics": {
            "foliage_coverage_pct": round(green_ratio * 100.0, 1),
            "broad_leaf_pct": round(broad_ratio * 100.0, 1),
            "pure_bw_pct": round(bw_ratio * 100.0, 1),
            "neon_graphic_pct": round(neon_ratio * 100.0, 1),
            "texture_std": round(texture_std, 1),
        },
    }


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
        arr = np.asarray(resized, dtype=np.float32)
        batch = np.expand_dims(arr, axis=0)
        return batch, {
            "width": orig_w,
            "height": orig_h,
            "format": orig_format,
            "model_input": f"{self.input_size[0]}x{self.input_size[1]} RGB",
        }

    def predict_pil(self, image: Image.Image, enforce_leaf_gate: bool = True) -> Dict[str, Any]:
        batch, img_meta = self.preprocess(image)
        leaf_check = validate_leaf_image(image)

        # Tier-1 Gate: non-leaf graphics / screenshots / memes / noise
        if enforce_leaf_gate and not leaf_check["is_valid_leaf"]:
            return {
                "is_valid_leaf": False,
                "rejection_stage": "non_leaf_visual",
                "validation": leaf_check,
                "predicted_class": "non_tomato_leaf",
                "confidence": 0.0,
                "entropy": 1.0,
                "disease": None,
                "predictions": [],
                "inference_ms": 0.0,
                "image_info": img_meta,
                "architecture": self.metrics.get("model_architecture", "EfficientNetB0"),
                "engine": "Two-Tier Botanical Validator + ONNX Runtime",
            }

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
        probs_clip = np.clip(probs, 1e-12, 1.0)
        norm_entropy = float(-np.sum(probs_clip * np.log(probs_clip)) / np.log(len(probs)))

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

        # Tier-2 Gate: reject non-tomato plant species / ambiguous foliage with low confidence or high entropy
        is_ood_foliage = (confidence < MIN_CONFIDENCE_PCT) or (
            confidence < UNCERTAIN_CONFIDENCE_PCT and norm_entropy > MAX_UNCERTAIN_ENTROPY
        )
        if enforce_leaf_gate and is_ood_foliage:
            ood_reasons = [
                (
                    f"Keyakinan klasifikasi terlalu rendah ({confidence:.2f}%, entropi {norm_entropy:.2f}) — "
                    "pola morfologi daun tidak cocok dengan distribusi 10 kelas daun tomat."
                ),
                (
                    "Kemungkinan gambar menampilkan daun tanaman jenis lain (bukan tomat), banyak helai daun "
                    "sekaligus, atau pencahayaan/fokus kurang jelas."
                ),
            ]
            leaf_check["is_valid_leaf"] = False
            leaf_check["rejection_stage"] = "non_tomato_foliage"
            leaf_check["reasons"] = ood_reasons
            leaf_check["metrics"]["peak_confidence_pct"] = round(confidence, 2)
            leaf_check["metrics"]["entropy"] = round(norm_entropy, 3)

            return {
                "is_valid_leaf": False,
                "rejection_stage": "non_tomato_foliage",
                "validation": leaf_check,
                "predicted_class": "non_tomato_leaf",
                "confidence": round(confidence, 2),
                "entropy": round(norm_entropy, 3),
                "disease": None,
                "predictions": predictions[:3],
                "inference_ms": round(elapsed_ms, 2),
                "image_info": img_meta,
                "architecture": self.metrics.get("model_architecture", "EfficientNetB0"),
                "engine": "Two-Tier Botanical Validator + ONNX Runtime",
            }

        return {
            "is_valid_leaf": True,
            "rejection_stage": None,
            "validation": leaf_check,
            "low_confidence_warning": False,
            "predicted_class": pred_class,
            "confidence": round(confidence, 2),
            "entropy": round(norm_entropy, 3),
            "disease": get_disease_info(pred_class),
            "predictions": predictions,
            "inference_ms": round(elapsed_ms, 2),
            "image_info": img_meta,
            "architecture": self.metrics.get("model_architecture", "EfficientNetB0"),
            "engine": "ONNX Runtime (CPU)",
        }

    def predict_bytes(self, raw_bytes: bytes, enforce_leaf_gate: bool = True) -> Dict[str, Any]:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            return self.predict_pil(img, enforce_leaf_gate=enforce_leaf_gate)
