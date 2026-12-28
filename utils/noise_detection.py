"""Model-backed speech quality grading and noise detection.

This module is the only place that touches trained models at runtime. It loads
the joblib bundle produced by ``train_model.py`` (which stores the quality
classifier, the noise classifier, and the exact feature column order) and
exposes one ``analyze`` entry point used by the Flask routes and the tests.

Two models are kept rather than one:
- ``quality_model``: 3-class classifier over Good / Moderate / Poor.
- ``noise_model``: binary classifier over noise-present / noise-absent.
Both are scikit-learn pipelines (StandardScaler + RandomForest) trained on
exactly the same NOIZEUS-derived feature matrix, with sentence-disjoint splits.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import joblib

#: Default bundle location produced by train_model.py.
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "trained_model.pkl"

#: Human-readable explanation of the grading rule, reused by templates.
QUALITY_CRITERIA = {
    "Good": "Clean recording or noise at least 15 dB below the speech level.",
    "Moderate": "Noise around 10 dB below speech; clearly audible but speech dominates.",
    "Poor": "Noise within 5 dB of speech level or louder; speech partly masked.",
}


class ModelNotTrainedError(RuntimeError):
    """Raised when inference is requested before train_model.py has run."""


class SpeechQualitySystem:
    """Wraps the trained quality and noise classifiers for inference."""

    def __init__(self, bundle: Mapping[str, Any]):
        self.quality_model = bundle["quality_model"]
        self.noise_model = bundle["noise_model"]
        self.feature_names: list[str] = list(bundle["feature_names"])
        self.quality_classes: list[str] = list(bundle["quality_classes"])
        self.metadata: Mapping[str, Any] = bundle.get("metadata", {})

    def analyze(self, features: Mapping[str, float]) -> dict:
        """Return quality grade, noise verdict, and calibrated class scores.

        ``features`` must be a mapping exactly as produced by
        ``utils.feature_extraction.extract_features``.
        """
        missing = [name for name in self.feature_names if name not in features]
        if missing:
            raise KeyError(
                f"Feature vector incomplete; first missing field: {missing[0]}"
            )
        vector = [[float(features[name]) for name in self.feature_names]]

        quality = str(self.quality_model.predict(vector)[0])
        quality_probabilities = self.quality_model.predict_proba(vector)[0]
        noise_label = self.noise_model.predict(vector)[0]
        noise_probabilities = self.noise_model.predict_proba(vector)[0]

        noise_index = list(self.noise_model.classes_).index(noise_label)
        return {
            "quality": quality,
            "quality_probabilities": {
                cls: float(prob)
                for cls, prob in zip(self.quality_classes, quality_probabilities)
            },
            "noise_present": bool(noise_label == 1),
            "noise_probability": float(noise_probabilities[noise_index]),
        }


@lru_cache(maxsize=1)
def load_system(model_path: str | Path | None = None) -> SpeechQualitySystem:
    """Load and cache the trained model bundle.

    Raises :class:`ModelNotTrainedError` with actionable guidance when the
    bundle is absent, instead of an opaque joblib FileNotFoundError.
    """
    path = Path(model_path) if model_path else MODEL_PATH
    if not path.is_file():
        raise ModelNotTrainedError(
            f"Trained model not found at {path}. Run: python3 train_model.py"
        )
    return SpeechQualitySystem(joblib.load(path))
