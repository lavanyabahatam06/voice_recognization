"""Noise reduction via STFT-domain spectral gating.

Algorithm (Stage 6 explanation for the report):

1. Compute the short-time Fourier transform of the clip with a 64 ms window
   and 75% overlap, giving magnitude and phase per time-frequency bin.
2. Rank frames by their total magnitude. The quietest 15% of frames are
   speech pauses, so their average magnitude is a per-frequency estimate of
   the background noise spectrum (the "noise profile").
3. Build a soft gain mask per bin:
       mask = max(|X| - alpha * noise_profile, 0) / |X|
   with over-subtraction factor alpha = 2.0 and a gain floor of 0.05, so
   noise-dominated bins are attenuated aggressively while speech peaks pass
   through almost untouched. The floor avoids the musical-noise artefacts of
   a hard zero mask.
4. Reconstruct time-domain audio with inverse STFT and overlap-add, keeping
   the original length, and rescale to the original peak amplitude so the
   user hears a denoised, not quieter, recording.
"""

from __future__ import annotations

import numpy as np
import librosa
import soundfile as sf

#: STFT geometry shared with feature extraction for consistent time resolution.
N_FFT = 512
HOP_LENGTH = 128
#: Fraction of the quietest frames averaged into the noise profile.
NOISE_FRAME_PERCENTILE = 15
#: Spectral over-subtraction factor; higher removes more noise, more artefacts.
OVER_SUBTRACTION = 2.0
#: Minimum per-bin gain, preventing hard gating artefacts.
GAIN_FLOOR = 0.05


def _noise_profile(magnitude: np.ndarray) -> np.ndarray:
    """Average magnitude spectrum over the quietest frames of the clip.

    Returns shape (frequency_bins, 1) so it broadcasts across all frames.
    Falls back to the single quietest frame when fewer than two frames exist.
    """
    frame_energy = magnitude.sum(axis=0)
    threshold = np.percentile(frame_energy, NOISE_FRAME_PERCENTILE)
    quiet_frames = np.flatnonzero(frame_energy <= threshold)
    if quiet_frames.size == 0:  # defensive: percentile may isolate nothing
        quiet_frames = np.array([int(np.argmin(frame_energy))])
    profile = magnitude[:, quiet_frames].mean(axis=1)
    return profile[:, np.newaxis]


def reduce_noise(samples: np.ndarray) -> np.ndarray:
    """Denoise a mono float waveform with spectral gating; returns same length."""
    y = np.asarray(samples, dtype=np.float32)
    if y.size == 0:
        return y

    spectrum = librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH)
    magnitude = np.abs(spectrum)
    phase = np.exp(1j * np.angle(spectrum))  # unit-magnitude phase factor

    profile = _noise_profile(magnitude)
    attenuated = magnitude - OVER_SUBTRACTION * profile
    gain = np.clip(attenuated / (magnitude + 1e-10), GAIN_FLOOR, 1.0)

    cleaned = librosa.istft(
        gain * magnitude * phase, hop_length=HOP_LENGTH, length=y.size
    ).astype(np.float32)

    # Match the input peak so denoising never changes playback loudness.
    input_peak = float(np.max(np.abs(y))) if y.size else 0.0
    output_peak = float(np.max(np.abs(cleaned))) if cleaned.size else 0.0
    if input_peak > 1e-8 and output_peak > 1e-8:
        cleaned *= input_peak / output_peak
    return cleaned


def write_wav(path, samples: np.ndarray, sample_rate: int) -> str:
    """Write a mono waveform as 16-bit PCM WAV and return the given path."""
    sf.write(path, np.asarray(samples, dtype=np.float32), sample_rate)
    return str(path)
