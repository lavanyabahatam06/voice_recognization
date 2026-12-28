"""Unit tests for feature extraction and noise reduction.

The tests synthesise signals with known spectral properties (pure tone =
speech stand-in, tone plus white noise = noisy speech stand-in) and assert
that every extractor returns finite values with plausible ranges and that the
noise-sensitive features move in the expected direction.
"""

from __future__ import annotations

import numpy as np
import pytest

from utils.feature_extraction import (
    extract_features,
    feature_vector,
    estimate_noise_floor_ratio,
)
from utils.noise_reduction import reduce_noise

SR = 8000


def speech_like(seconds: float = 2.0) -> np.ndarray:
    """Tone with an amplitude envelope, standing in for intelligible speech."""
    t = np.linspace(0, seconds, int(seconds * SR), endpoint=False)
    envelope = 0.5 * (1 + np.sin(2 * np.pi * 1.5 * t))
    return (0.6 * envelope * np.sin(2 * np.pi * 300 * t)).astype(np.float32)


def noisy(signal: np.ndarray, noise_gain: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, noise_gain, signal.shape)
    return (signal + noise).astype(np.float32)


class TestFeatureExtraction:
    def test_returns_expected_keys_and_finite_values(self):
        features = extract_features(speech_like(), SR)
        assert "mfcc1_mean" in features and "flatness_mean" in features
        assert len(features) == pytest.approx(74, abs=0)
        for value in features.values():
            assert np.isfinite(value)

    def test_bounded_features_stay_within_physical_ranges(self):
        features = extract_features(noisy(speech_like(), 0.05), SR)
        assert 0.0 <= features["zcr_mean"] <= 1.0
        assert 0.0 <= features["flatness_mean"] <= 1.0
        assert features["rms_mean"] >= 0.0
        assert 0.0 < features["centroid_mean"] < SR / 2

    def test_noise_raises_flatness_and_noise_floor_ratio(self):
        clean = extract_features(speech_like(), SR)
        corrupted = extract_features(noisy(speech_like(), 0.25), SR)
        assert corrupted["flatness_mean"] > clean["flatness_mean"]
        assert corrupted["zcr_mean"] > clean["zcr_mean"]
        assert (
            estimate_noise_floor_ratio(noisy(speech_like(), 0.25), SR)
            > estimate_noise_floor_ratio(speech_like(), SR)
        )

    def test_feature_vector_projects_onto_model_order(self):
        features = extract_features(speech_like(), SR)
        names = list(features)[5:15]
        vector = feature_vector(features, names)
        assert vector == pytest.approx([features[name] for name in names])

    def test_rejects_non_mono_input(self):
        with pytest.raises(ValueError):
            extract_features(np.zeros((2, SR), dtype=np.float32), SR)


class TestNoiseReduction:
    def test_reduces_noise_floor_ratio_and_preserves_length(self):
        speech = speech_like()
        corrupted = noisy(speech, 0.25)
        cleaned = reduce_noise(corrupted)
        assert cleaned.shape == corrupted.shape
        assert np.all(np.isfinite(cleaned))
        before = estimate_noise_floor_ratio(corrupted, SR)
        after = estimate_noise_floor_ratio(cleaned, SR)
        assert after < before

    def test_clean_signal_is_left_essentially_untouched(self):
        speech = speech_like()
        cleaned = reduce_noise(speech)
        residual = float(np.max(np.abs(cleaned - speech)))
        assert residual < 0.15
