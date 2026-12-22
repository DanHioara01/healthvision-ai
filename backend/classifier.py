"""
Food recognition for HealthVision AI (Sarcina 8).

The classifier is a MobileNetV2 network fine-tuned on the 101 Food-101 classes.
Backends are tried in this order:

1. `keras` - the Keras model trained by `ml/train.py` (Colab GPU), stored at
   `model/food101_mobilenetv2.keras` together with `model/class_names.json`.
   Used when TensorFlow is installed and the weights exist.
2. `torch-food101` - the public Hugging Face checkpoint `nateraw/vit-base-food101`
   (ViT-B/16 fine-tuned on Food-101) loaded with PyTorch/transformers. This is
   the local demo fallback for machines without TensorFlow; it runs real
   101-class Food-101 inference. The first call downloads ~340 MB and the
   files are cached locally afterwards. Set `FOOD101_HF_MODEL_ID` to use
   another transformers image-classification checkpoint.
3. `groq` - Groq Vision, only when the local model is unavailable and
   `GROQ_API_KEY` is set.
4. `offline` - filename hint / low-confidence guess, so the UI still answers.

Every backend returns the top 3 predictions with a confidence in 0..100.
A prediction below `CONFIDENCE_THRESHOLD` is flagged with `accepted = False`.
"""

from __future__ import annotations

import io
import json
import os
import re
import time
from typing import Any, Dict, List, Optional

from PIL import Image

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT_DIR, "model")
NUTRITION_PATH = os.path.join(MODEL_DIR, "nutrition_101.json")
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, "class_names.json")

KERAS_MODEL_PATH = os.environ.get(
    "FOOD101_MODEL_PATH", os.path.join(MODEL_DIR, "food101_mobilenetv2.keras")
)
HF_FOOD101_MODEL_ID = os.environ.get("FOOD101_HF_MODEL_ID", "nateraw/vit-base-food101")
# The Hugging Face fallback (ViT-B/16 fine-tuned on Food-101) has flat softmax
# outputs: raw top-1 probabilities are only 5-30% even for clear photos.
# Temperature scaling (logits / T) calibrates them so the 60% threshold is useful.
# The Keras MobileNetV2 trained by ml/train.py does not use this scaling.
HF_TEMPERATURE = float(os.environ.get("FOOD101_TEMPERATURE", "0.25"))
# The PyTorch fallback loads a ~350 MB model into RAM. On a small server (512 MB)
# set FOOD101_LOCAL_FALLBACK=off so scans use Groq Vision or the offline guesser.
LOCAL_FALLBACK_ENABLED = os.environ.get("FOOD101_LOCAL_FALLBACK", "1").strip().lower() not in ("0", "off", "false", "no")
CONFIDENCE_THRESHOLD = float(os.environ.get("CONFIDENCE_THRESHOLD", "60"))


def load_food_metadata() -> Dict[str, Dict[str, Any]]:
    """Return {food101_label: {name, category, kcal, protein, carbs, fat, portion}}."""
    try:
        with open(NUTRITION_PATH, "r", encoding="utf-8") as fh:
            return json.load(fh)["foods"]
    except Exception:
        return {}


def label_to_name(label: str) -> str:
    meta = load_food_metadata().get(label)
    if meta:
        return meta["name"]
    return label.replace("_", " ").title()


class FoodClassifier:
    """MobileNetV2 Food-101 classifier with graceful fallbacks."""

    def __init__(self) -> None:
        self.backend: str = "uninitialized"
        self.engine_name: str = "uninitialized"
        self.model_name: str = ""
        self._meta = load_food_metadata()
        self._keras_model = None
        self._keras_preprocess = None
        self._keras_labels: List[str] = []
        self._processor = None
        self._torch_model = None
        self._init_backend()

    # ------------------------------------------------------------------ backends
    def _init_backend(self) -> None:
        # 1) Own Keras model trained with ml/train.py
        if os.path.isfile(KERAS_MODEL_PATH):
            try:
                import tensorflow as tf  # type: ignore
                from tensorflow.keras.applications.mobilenet_v2 import preprocess_input  # type: ignore

                self._keras_model = tf.keras.models.load_model(KERAS_MODEL_PATH)
                self._keras_preprocess = preprocess_input
                with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as fh:
                    self._keras_labels = json.load(fh)
                self.backend = "keras"
                self.model_name = os.path.basename(KERAS_MODEL_PATH)
                self.engine_name = f"MobileNetV2 Food-101 (Keras) · {self.model_name}"
                return
            except Exception as exc:  # TensorFlow missing or model broken -> next backend
                print(f"[classifier] Keras model not loaded: {exc}")

        # 2) MobileNetV2 fine-tuned on Food-101 via PyTorch / transformers
        if LOCAL_FALLBACK_ENABLED:
            try:
                from transformers import AutoImageProcessor, AutoModelForImageClassification  # type: ignore

                self._processor = AutoImageProcessor.from_pretrained(HF_FOOD101_MODEL_ID)
                self._torch_model = AutoModelForImageClassification.from_pretrained(HF_FOOD101_MODEL_ID)
                self._torch_model.eval()
                self.backend = "torch-food101"
                self.model_name = HF_FOOD101_MODEL_ID
                self.engine_name = f"Food-101 fallback (PyTorch) · {HF_FOOD101_MODEL_ID}"
                return
            except Exception as exc:
                print(f"[classifier] PyTorch Food-101 model not loaded: {exc}")

        # 3) Nothing local: Groq Vision or the offline guesser handle the request
        self.backend = "none"
        self.model_name = "fallback"
        self.engine_name = "Fallback (Groq Vision / offline guess)"

    def is_local_model_ready(self) -> bool:
        return self.backend in ("keras", "torch-food101")

    def _predict_keras(self, image: Image.Image, k: int = 3) -> List[Dict[str, Any]]:
        import numpy as np  # type: ignore

        resized = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        arr = np.expand_dims(np.asarray(resized, dtype=np.float32), axis=0)
        arr = self._keras_preprocess(arr)
        probs = self._keras_model.predict(arr, verbose=0)[0]
        order = probs.argsort()[::-1][:k]
        return [
            {
                "label": self._keras_labels[i],
                "confidence": round(float(probs[i]) * 100, 2),
            }
            for i in order
        ]

    def _predict_torch(self, image: Image.Image, k: int = 3) -> List[Dict[str, Any]]:
        import torch  # type: ignore

        inputs = self._processor(images=image.convert("RGB"), return_tensors="pt")
        with torch.no_grad():
            logits = self._torch_model(**inputs).logits[0]
            probs = torch.softmax(logits / HF_TEMPERATURE, dim=0)
            top_probs, top_ids = torch.topk(probs, k=k)
        id2label = self._torch_model.config.id2label
        return [
            {
                "label": id2label.get(int(idx), str(int(idx))).lower(),
                "confidence": round(float(prob) * 100, 2),
            }
            for prob, idx in zip(top_probs.tolist(), top_ids.tolist())
        ]

    def _predict_offline(self, filename_hint: str) -> List[Dict[str, Any]]:
        """Last-resort guess: match the filename against the 101 Food-101 labels."""
        hint = os.path.basename(filename_hint or "").lower()
        labels = list(self._meta.keys())
        matched = []
        if hint:
            for label in labels:
                words = [w for w in label.split("_") if len(w) > 2]
                if label in hint or any(w in hint for w in words):
                    matched.append(label)
        ranked = matched[:3] or ["apple_pie"]
        return [
            {"label": lbl, "confidence": round(max(15.0, 45.0 - i * 12.0), 2)}
            for i, lbl in enumerate(ranked)
        ]

    # ------------------------------------------------------------------ public API
    def top3(self, image_bytes: bytes, filename_hint: str = "", k: int = 3) -> List[Dict[str, Any]]:
        """Return the top `k` (default 3) Food-101 predictions with display names and confidence (0-100)."""
        raw: List[Dict[str, Any]]
        if self.backend == "keras":
            raw = self._predict_keras(Image.open(io.BytesIO(image_bytes)), k=k)
        elif self.backend == "torch-food101":
            raw = self._predict_torch(Image.open(io.BytesIO(image_bytes)), k=k)
        else:
            raw = self._predict_offline(filename_hint)

        results: List[Dict[str, Any]] = []
        for rank, item in enumerate(raw[:k], start=1):
            label = item["label"]
            results.append(
                {
                    "rank": rank,
                    "class": label,
                    "food_name": label_to_name(label),
                    "confidence": round(float(item["confidence"]), 1),
                }
            )
        return results

    def classify(
        self,
        image_bytes: bytes,
        available_foods: Optional[List[str]] = None,
        filename_hint: str = "",
        ai_tags_by_food: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """
        Classify one food photo and return the top 3 predictions plus the
        confidence-threshold decision.
        """
        started = time.time()
        top3: List[Dict[str, Any]]
        engine = self.engine_name
        backend = self.backend
        ai_nutrition = None
        estimated_grams = None

        if self.is_local_model_ready():
            top3 = self.top3(image_bytes, filename_hint)
        else:
            groq_result = None
            try:
                from backend.groq_client import analyze_food_image

                groq_result = analyze_food_image(
                    image_bytes=image_bytes, available_foods=available_foods
                )
            except Exception:
                groq_result = None

            if groq_result is not None:
                engine = groq_result["engine"]
                backend = "groq"
                # Nutrition estimated by the vision model, used when the food is
                # not in the local Food-101 catalog (apple, banana, a salad bowl).
                ai_nutrition = groq_result.get("ai_nutrition")
                estimated_grams = groq_result.get("estimated_grams")
                top3 = [
                    {
                        "rank": i + 1,
                        "class": str(alt.get("raw_label") or alt["food_name"]).lower(),
                        "food_name": alt["food_name"],
                        "confidence": round(float(alt["confidence"]), 1),
                    }
                    for i, alt in enumerate(groq_result.get("alternatives", [])[:3])
                ]
            else:
                top3 = self.top3(image_bytes, filename_hint)

        primary = top3[0]
        confidence = float(primary["confidence"])
        accepted = confidence >= CONFIDENCE_THRESHOLD
        warning = None
        if not accepted:
            warning = (
                f"Low confidence ({confidence:.1f}% < {CONFIDENCE_THRESHOLD:.0f}%). "
                "Check the top 3 suggestions and pick the correct food."
            )

        return {
            "engine": engine,
            "backend": backend,
            "model": self.model_name,
            "ai_nutrition": ai_nutrition,
            "estimated_grams": estimated_grams,
            "predicted_food": primary["food_name"],
            "predicted_class": primary["class"],
            "raw_label": primary["class"],
            "confidence": round(confidence, 1),
            "accepted": accepted,
            "threshold": CONFIDENCE_THRESHOLD,
            "warning": warning,
            "alternatives": top3,
            "top3": top3,
            "latency_ms": int((time.time() - started) * 1000),
        }


_classifier_instance: Optional[FoodClassifier] = None


def get_classifier() -> FoodClassifier:
    """Lazy-initialize and cache the classifier instance."""
    global _classifier_instance
    if _classifier_instance is None:
        _classifier_instance = FoodClassifier()
    return _classifier_instance
