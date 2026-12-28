"""Unit tests for utils.audio_preprocessing.

Each test builds synthetic audio inside pytest's temporary directory, so the
suite has no dependency on the NOIZEUS corpus and runs in a few seconds.
Run from the project root:  python3 -m pytest tests -q
"""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from utils.audio_preprocessing import (
    AudioProcessingError,
    TARGET_SR,
    load_audio,
    normalize_audio,
    preprocess_audio,
    preprocess_file,
    resample_audio,
    to_mono,
    trim_silence,
)

SR_UPLOAD = 44100  # typical browser/microphone recording rate


def write_wav(tmp_path, samples, *, sample_rate=SR_UPLOAD, name="clip.wav", stereo=False):
    """Save samples to disk and return the file path, optionally as stereo."""
    path = tmp_path / name
    data = np.stack([samples, samples], axis=1) if stereo else samples
    sf.write(path, data, sample_rate)  # soundfile expects (frames, channels)
    return path


def tone(freq_hz, seconds, sample_rate, amplitude=0.2):
    """Deterministic sine tone used as stand-in speech content."""
    t = np.linspace(0, seconds, int(seconds * sample_rate), endpoint=False)
    return (amplitude * np.sin(2 * np.pi * freq_hz * t)).astype(np.float32)


class TestLoadAudio:
    def test_loads_mono_wav_with_original_rate(self, tmp_path):
        path = write_wav(tmp_path, tone(440, 1.0, SR_UPLOAD))
        samples, sample_rate = load_audio(path)
        assert sample_rate == SR_UPLOAD
        assert samples.ndim == 1
        assert samples.dtype == np.float32

    def test_stereo_file_is_downmixed_to_mono(self, tmp_path):
        path = write_wav(tmp_path, tone(440, 1.0, SR_UPLOAD), stereo=True)
        samples, _ = load_audio(path)
        assert samples.ndim == 1
        assert samples.size == int(1.0 * SR_UPLOAD)

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(AudioProcessingError):
            load_audio(tmp_path / "does_not_exist.wav")


class TestResampleAudio:
    def test_resamples_to_target_length(self):
        samples = tone(440, 2.0, SR_UPLOAD)
        resampled = resample_audio(samples, SR_UPLOAD, TARGET_SR)
        assert abs(resampled.size - int(2.0 * TARGET_SR)) <= 2

    def test_matching_rate_is_passthrough(self):
        samples = tone(440, 1.0, TARGET_SR)
        resampled = resample_audio(samples, TARGET_SR, TARGET_SR)
        np.testing.assert_array_equal(resampled, samples)


class TestNormalizeAudio:
    def test_peak_is_scaled_to_target(self):
        samples = tone(440, 1.0, TARGET_SR, amplitude=0.05)
        normalized = normalize_audio(samples)
        assert np.max(np.abs(normalized)) == pytest.approx(0.95, abs=1e-3)

    def test_silent_input_is_returned_unchanged(self):
        samples = np.zeros(int(0.5 * TARGET_SR), dtype=np.float32)
        np.testing.assert_array_equal(normalize_audio(samples), samples)


class TestTrimSilence:
    def test_removes_leading_and_trailing_silence(self):
        speech = tone(440, 1.0, TARGET_SR)
        padding = np.zeros(int(1.0 * TARGET_SR), dtype=np.float32)
        padded = np.concatenate([padding, speech, padding])
        trimmed = trim_silence(padded, TARGET_SR)
        assert trimmed.size < padded.size
        assert trimmed.size >= int(0.9 * TARGET_SR)


class TestPreprocessPipeline:
    def test_output_shape_and_metadata(self, tmp_path):
        path = write_wav(tmp_path, tone(440, 2.0, SR_UPLOAD))
        result = preprocess_file(path)
        assert result.sample_rate == TARGET_SR
        assert result.original_sample_rate == SR_UPLOAD
        assert result.samples.ndim == 1
        assert 0 < result.duration_s <= 2.0

    def test_in_memory_stereo_upload_is_handled(self):
        stereo = np.stack(
            [tone(440, 1.5, SR_UPLOAD), tone(440, 1.5, SR_UPLOAD)], axis=0
        )
        result = preprocess_audio(stereo, SR_UPLOAD)
        assert result.samples.ndim == 1
        assert result.sample_rate == TARGET_SR

    def test_too_short_clip_is_rejected(self):
        with pytest.raises(AudioProcessingError):
            preprocess_audio(tone(440, 0.05, SR_UPLOAD), SR_UPLOAD)

    def test_overlong_clip_is_rejected(self):
        with pytest.raises(AudioProcessingError):
            preprocess_audio(tone(440, 65.0, SR_UPLOAD), SR_UPLOAD)

    def test_pure_silence_is_rejected(self):
        with pytest.raises(AudioProcessingError):
            preprocess_audio(np.zeros(SR_UPLOAD, dtype=np.float32), SR_UPLOAD)
