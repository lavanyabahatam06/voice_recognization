"""Audio loading and preprocessing utilities.

Every recording that enters the system (uploaded file, microphone capture, or
NOIZEUS dataset clip) goes through this module BEFORE any feature extraction,
so that the machine-learning stage always sees audio with identical sample
rate, channel layout, and level scaling.

Pipeline performed by :func:`preprocess_audio`:
    1. validate duration bounds
    2. convert to mono
    3. resample to TARGET_SR (the native rate of the NOIZEUS corpus)
    4. trim leading/trailing silence
    5. peak-normalize to PEAK_TARGET

Why each step matters:
- Mono conversion: stereo channels average out and would double feature cost
  without adding information for quality grading.
- Resampling to 8 kHz: the model is trained on NOIZEUS clips, which are 8 kHz
  telephone-band speech; user uploads arrive at 44.1/48 kHz, so resampling
  makes training and inference see the same spectral content.
- Silence trimming: leading/trailing silence would dominate frame statistics
  such as zero crossing rate and RMS energy.
- Peak normalization: makes loudness differences between recordings
  comparable, while preserving the speech-to-noise relationship because both
  are scaled by the same factor.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

#: Sample rate every clip is brought to (native rate of the NOIZEUS corpus).
TARGET_SR = 8000
#: Peak amplitude applied during normalization (just below full scale).
PEAK_TARGET = 0.95
#: Clips shorter/longer than these bounds are rejected as unusable input.
MIN_DURATION_S = 0.2
MAX_DURATION_S = 60.0
#: Frames more than this many dB below the clip maximum count as silence.
TRIM_TOP_DB = 30.0


class AudioProcessingError(ValueError):
    """Raised when audio cannot be loaded or fails preprocessing validation."""


@dataclass
class PreprocessedAudio:
    """Result of the preprocessing pipeline for one recording."""

    samples: np.ndarray  # float32 mono waveform, range [-1, 1]
    sample_rate: int     # always TARGET_SR after preprocessing
    duration_s: float    # duration in seconds after trimming
    original_sample_rate: int  # rate of the source file, kept for reporting


def load_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """Read any supported audio file as float32 samples plus its sample rate.

    ``soundfile`` handles WAV/FLAC/OGG (and MP3 with libsndfile >= 1.1) natively
    and is fast; ``librosa.load`` is kept as a fallback because it can decode
    formats soundfile cannot (for example some browser MediaRecorder outputs).

    Returns
    -------
    (samples, sample_rate)
        ``samples`` is mono float32 when the file is mono; multi-channel files
        are averaged to mono here already so later stages never branch on shape.

    Raises
    ------
    AudioProcessingError
        If the file does not exist, cannot be decoded, or is empty.
    """
    path = Path(path)
    if not path.is_file():
        raise AudioProcessingError(f"Audio file not found: {path}")

    try:
        data, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    except Exception:  # noqa: BLE001 - fall back to librosa's decoders
        try:
            samples, sample_rate = librosa.load(
                path, sr=None, mono=True, dtype=np.float32
            )
            return samples.astype(np.float32, copy=False), int(sample_rate)
        except Exception as exc:  # noqa: BLE001
            raise AudioProcessingError(
                f"Unsupported or corrupted audio file: {path.name}"
            ) from exc

    samples = to_mono(data.T)  # soundfile returns (frames, channels)
    if samples.size == 0:
        raise AudioProcessingError(f"Audio file contains no samples: {path.name}")
    return samples.astype(np.float32, copy=False), int(sample_rate)


def to_mono(samples: np.ndarray) -> np.ndarray:
    """Collapse a waveform of shape (channels, frames) or (frames,) to mono.

    Multi-channel audio is averaged channel-wise, the standard lossless
    downmix for loudness analysis; a single-channel input is returned as is.
    """
    waveform = np.asarray(samples)
    if waveform.ndim == 1:
        return waveform.astype(np.float32, copy=False)
    if waveform.ndim != 2:
        raise AudioProcessingError(
            f"Expected 1-D or 2-D audio array, got shape {waveform.shape}"
        )
    return waveform.mean(axis=0).astype(np.float32, copy=False)


def resample_audio(
    samples: np.ndarray, original_sr: int, target_sr: int = TARGET_SR
) -> np.ndarray:
    """Resample a mono waveform to ``target_sr`` using high-quality soxr.

    Resampling is skipped when the rates already match, which keeps the
    NOIZEUS corpus (already 8 kHz) bit-identical during dataset preparation.
    """
    if original_sr == target_sr:
        return samples.astype(np.float32, copy=False)
    resampled = librosa.resample(
        samples, orig_sr=original_sr, target_sr=target_sr, res_type="soxr_hq"
    )
    return resampled.astype(np.float32, copy=False)


def normalize_audio(samples: np.ndarray, peak: float = PEAK_TARGET) -> np.ndarray:
    """Peak-normalize the waveform so its maximum absolute sample is ``peak``.

    Silent input is returned unchanged because scaling by a zero peak would
    produce NaNs.
    """
    max_amplitude = float(np.max(np.abs(samples))) if samples.size else 0.0
    if max_amplitude < 1e-8:
        return samples.astype(np.float32, copy=False)
    return (samples * (peak / max_amplitude)).astype(np.float32)


def trim_silence(
    samples: np.ndarray, sample_rate: int, top_db: float = TRIM_TOP_DB
) -> np.ndarray:
    """Remove leading and trailing silence below ``top_db`` relative to peak.

    ``librosa.effects.trim`` locates the first and last frame whose energy is
    within ``top_db`` of the clip maximum and keeps only that span, so quiet
    noise floors at very low SNR are still preserved inside the clip.
    """
    if samples.size == 0:
        return samples.astype(np.float32, copy=False)
    trimmed, _ = librosa.effects.trim(y=samples, top_db=top_db)
    return trimmed.astype(np.float32, copy=False)


def preprocess_audio(
    samples: np.ndarray,
    sample_rate: int,
    target_sr: int = TARGET_SR,
    max_duration_s: float = MAX_DURATION_S,
) -> PreprocessedAudio:
    """Run the full preprocessing pipeline on an in-memory mono/stereo waveform.

    Raises
    ------
    AudioProcessingError
        If the clip is silent, too short to analyse, or longer than the
        configured maximum duration.
    """
    samples = to_mono(np.asarray(samples))

    # A silent clip has no analysable content; reject it explicitly because
    # librosa's trimmer keeps all-zero signals intact instead of emptying them.
    if samples.size == 0 or float(np.max(np.abs(samples))) < 1e-8:
        raise AudioProcessingError("Audio is silent and cannot be analysed")

    duration_s = samples.size / float(sample_rate)
    if duration_s < MIN_DURATION_S:
        raise AudioProcessingError(
            f"Audio is too short to analyse: {duration_s:.2f}s "
            f"(minimum {MIN_DURATION_S}s)"
        )
    if duration_s > max_duration_s:
        raise AudioProcessingError(
            f"Audio is too long: {duration_s:.2f}s "
            f"(maximum {max_duration_s:.0f}s)"
        )

    resampled = resample_audio(samples, sample_rate, target_sr)
    trimmed = trim_silence(resampled, target_sr)

    # Trimming can shorten a borderline clip below the analysable minimum.
    if trimmed.size < int(MIN_DURATION_S * target_sr):
        raise AudioProcessingError(
            "Audio contains almost no energy above the silence threshold"
        )

    normalized = normalize_audio(trimmed)

    return PreprocessedAudio(
        samples=normalized,
        sample_rate=target_sr,
        duration_s=trimmed.size / float(target_sr),
        original_sample_rate=sample_rate,
    )


def preprocess_file(
    path: str | Path,
    target_sr: int = TARGET_SR,
    max_duration_s: float = MAX_DURATION_S,
) -> PreprocessedAudio:
    """Convenience wrapper: load ``path`` then run :func:`preprocess_audio`."""
    samples, sample_rate = load_audio(path)
    return preprocess_audio(
        samples, sample_rate, target_sr=target_sr, max_duration_s=max_duration_s
    )
