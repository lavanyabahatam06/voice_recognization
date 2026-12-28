"""Feature extraction for speech quality and noise detection.

Converts a preprocessed mono waveform into a fixed-length numeric feature
vector that scikit-learn models can consume. Every feature is a per-clip
statistic (mean or standard deviation) of a frame-wise librosa measurement,
so clips of different lengths always yield vectors of identical length.

Features and why they help (Stage 2 explanation for the report):
- MFCC mean/std (20 coefficients): the short-term speech envelope. Additive
  noise shifts and blurs these coefficients, so noisy clips drift away from
  the clean-speech cluster.
- Delta-MFCC means: velocity of the envelope; babble noise, which resembles
  speech, disturbs the temporal dynamics measurably.
- Mel spectrogram mean/std: overall spectral energy distribution in Hz.
- Zero crossing rate: broadband noise raises the number of amplitude
  sign changes per frame, especially in "silent" intervals.
- RMS energy mean/std: loudness and dynamics. Noise fills the pauses, so the
  std (dynamic range) shrinks and the mean floor rises.
- Spectral centroid/bandwidth: brightness and spread of the spectrum; hiss
  pushes the centroid up, rumble pushes it down and widens bandwidth.
- Spectral flatness: how noise-like (flat) versus tonal (peaked) the spectrum
  is — the single most direct noise indicator here.
- Spectral rolloff: frequency below which 85% of energy lives; broadband
  noise drags the rolloff toward the Nyquist limit.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Mapping

import librosa
import numpy as np

#: Analysis frame parameters (64 ms window, 16 ms hop at 8 kHz).
N_FFT = 512
HOP_LENGTH = 128
#: Number of Mel cepstral coefficients extracted per frame.
N_MFCC = 20

#: Statistics collected for each frame-wise measurement.
_FRAME_FEATURES = (
    "zcr", "rms", "centroid", "bandwidth", "flatness", "rolloff",
)


def _safe_stat(values: np.ndarray) -> tuple[float, float]:
    """Return (nan-safe mean, nan-safe std) of a frame-wise measurement."""
    clean = np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0)
    return float(clean.mean()), float(clean.std())


def extract_features(samples: np.ndarray, sample_rate: int) -> "OrderedDict[str, float]":
    """Compute the full feature vector for one preprocessed mono clip.

    Returns an ordered mapping whose insertion order defines the vector layout
    used both by ``train_model.py`` and by inference, so training and serving
    can never disagree about column positions.
    """
    y = np.asarray(samples, dtype=np.float32)
    if y.ndim != 1:
        raise ValueError("extract_features expects a mono 1-D waveform")

    features: "OrderedDict[str, float]" = OrderedDict()

    # --- Cepstral domain: speech envelope and its dynamics -----------------
    mfcc = librosa.feature.mfcc(
        y=y, sr=sample_rate, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    mfcc_delta = librosa.feature.delta(mfcc)
    for index in range(N_MFCC):
        mean, std = _safe_stat(mfcc[index])
        features[f"mfcc{index + 1}_mean"] = mean
        features[f"mfcc{index + 1}_std"] = std
    for index in range(N_MFCC):
        mean, _ = _safe_stat(mfcc_delta[index])
        features[f"mfcc{index + 1}_delta_mean"] = mean

    # --- Mel spectrogram level ----------------------------------------------
    mel = librosa.feature.melspectrogram(
        y=y, sr=sample_rate, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    features["mel_mean"], features["mel_std"] = _safe_stat(mel_db)

    # --- Frame-wise time-domain and spectral measurements --------------------
    measurements = {
        "zcr": librosa.feature.zero_crossing_rate(
            y, frame_length=N_FFT, hop_length=HOP_LENGTH
        ),
        "rms": librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP_LENGTH),
        "centroid": librosa.feature.spectral_centroid(
            y=y, sr=sample_rate, n_fft=N_FFT, hop_length=HOP_LENGTH
        ),
        "bandwidth": librosa.feature.spectral_bandwidth(
            y=y, sr=sample_rate, n_fft=N_FFT, hop_length=HOP_LENGTH
        ),
        "flatness": librosa.feature.spectral_flatness(
            y=y, n_fft=N_FFT, hop_length=HOP_LENGTH
        ),
        "rolloff": librosa.feature.spectral_rolloff(
            y=y, sr=sample_rate, n_fft=N_FFT, hop_length=HOP_LENGTH, roll_percent=0.85
        ),
    }
    for name in _FRAME_FEATURES:
        mean, std = _safe_stat(measurements[name][0])
        features[f"{name}_mean"] = mean
        features[f"{name}_std"] = std

    return features


def feature_vector(
    features: Mapping[str, float], feature_names: list[str]
) -> list[float]:
    """Project a feature mapping onto the model's expected column order."""
    missing = [name for name in feature_names if name not in features]
    if missing:
        raise KeyError(f"Missing features for model input: {missing[:3]}")
    return [float(features[name]) for name in feature_names]


def estimate_noise_floor_ratio(samples: np.ndarray, sample_rate: int) -> float:
    """Estimate how much persistent low-level energy the clip contains.

    Compares the 10th-percentile frame RMS (noise-dominated frames, including
    speech pauses) against the 90th-percentile frame RMS (speech-dominated
    frames). Clean recordings have a quiet floor and a high ratio denominator,
    while noisy recordings keep energy in the pauses, so this scalar rises
    with noise. It is used for the noise heuristic and to quantify the
    before/after effect of noise reduction on the results page.
    """
    y = np.asarray(samples, dtype=np.float32)
    frame_rms = librosa.feature.rms(
        y=y, frame_length=N_FFT, hop_length=HOP_LENGTH
    )[0]
    if frame_rms.size == 0:
        return 0.0
    floor = float(np.percentile(frame_rms, 10))
    active = float(np.percentile(frame_rms, 90))
    return float(np.clip(floor / (active + 1e-10), 0.0, 1.0))
