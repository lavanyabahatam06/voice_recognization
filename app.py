"""Flask application for the AI-Based Speech Quality and Noise Detection System.

Routes
------
GET  /          landing page with microphone recording and file upload
GET  /dashboard model evaluation dashboard (reads models/model_metrics.json)
POST /analyze   receives one recording, runs the full analysis pipeline,
                renders the results page
GET  /health    JSON status endpoint used by smoke tests

The web layer stays thin on purpose: it validates input, saves files, and
delegates all audio/ML work to the ``utils`` package, which keeps routing
logic testable and reusable from scripts.
"""

from __future__ import annotations

import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from utils.audio_preprocessing import (
    AudioProcessingError,
    TARGET_SR,
    preprocess_audio,
    preprocess_file,
)
from utils.feature_extraction import (
    estimate_noise_floor_ratio,
    extract_features,
)
from utils.noise_detection import (
    ModelNotTrainedError,
    QUALITY_CRITERIA,
    load_system,
)
from utils.noise_reduction import reduce_noise, write_wav

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "static" / "uploads"
ENHANCED_DIR = BASE_DIR / "static" / "enhanced"
METRICS_PATH = BASE_DIR / "models" / "model_metrics.json"

#: Upload size cap (bytes) and accepted audio extensions.
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
ALLOWED_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".webm", ".opus"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

# Every request needs the model; loading once at import time also fails fast
# with a clear message when train_model.py has not been run yet.
try:
    SYSTEM = load_system()
except ModelNotTrainedError as exc:  # pragma: no cover - developer error path
    SYSTEM = None
    STARTUP_ERROR = str(exc)


def _require_system():
    if SYSTEM is None:
        raise ModelNotTrainedError(STARTUP_ERROR)
    return SYSTEM


def _save_upload(storage: Path, original_name: str, payload: bytes) -> Path:
    """Persist an upload under a collision-free UUID name with its extension."""
    storage.mkdir(parents=True, exist_ok=True)
    extension = Path(original_name).suffix.lower() or ".wav"
    if extension not in ALLOWED_EXTENSIONS:
        raise AudioProcessingError(
            f"Unsupported file type '{extension}'. Upload WAV, MP3, FLAC, OGG, "
            "M4A, WEBM or OPUS audio."
        )
    destination = storage / f"{uuid.uuid4().hex}{extension}"
    destination.write_bytes(payload)
    return destination


def _friendly_features(features: dict) -> list[dict]:
    """Human-readable names/descriptions for the features shown on results."""
    descriptions = {
        "mfcc": "Mel cepstral coefficient envelope (speech timbre)",
        "zcr": "Zero crossing rate (broadband noise raises it)",
        "rms": "Frame loudness and dynamic range",
        "centroid": "Spectral centroid (brightness in Hz)",
        "bandwidth": "Spectral bandwidth (spread in Hz)",
        "flatness": "Spectral flatness (tonal vs noise-like)",
        "rolloff": "85% spectral rolloff frequency (Hz)",
        "mel": "Mel spectrogram level (dB)",
    }
    rows = []
    for name, value in features.items():
        group = name.split("_")[0].rstrip("0123456789")
        rows.append({
            "name": name,
            "value": round(float(value), 4),
            "description": descriptions.get(group, ""),
        })
    return rows


@app.errorhandler(AudioProcessingError)
@app.errorhandler(ModelNotTrainedError)
def _handle_pipeline_errors(error):
    return render_template("results.html", error=str(error)), 422


@app.errorhandler(413)
def _handle_oversize(_error):
    return render_template(
        "results.html",
        error=f"Upload exceeds {MAX_CONTENT_LENGTH // (1024 * 1024)} MB.",
    ), 413


@app.route("/")
def index():
    return render_template("index.html", criteria=QUALITY_CRITERIA)


@app.route("/dashboard")
def dashboard():
    metrics = None
    if METRICS_PATH.is_file():
        import json

        metrics = json.loads(METRICS_PATH.read_text())
    return render_template(
        "dashboard.html",
        metrics=metrics,
        criteria=QUALITY_CRITERIA,
        startup_error=None if SYSTEM else STARTUP_ERROR,
    )


@app.route("/analyze", methods=["POST"])
def analyze():
    system = _require_system()

    upload = request.files.get("audio")
    if upload is None or upload.filename == "":
        raise AudioProcessingError("No audio was received. Record or select a file.")
    payload = upload.read()
    if not payload:
        raise AudioProcessingError("The submitted audio file is empty.")

    saved_path = _save_upload(UPLOAD_DIR, upload.filename, payload)

    try:
        audio = preprocess_file(saved_path, target_sr=TARGET_SR)
    except AudioProcessingError:
        # Bytes may arrive without a decodable container (rare browser cases);
        # fall back to decoding the raw payload through the same pipeline.
        audio = None
    if audio is None:
        import soundfile as sf
        import numpy as np

        try:
            samples, sample_rate = sf.read(
                saved_path, dtype="float32", always_2d=True
            )
        except Exception as exc:  # noqa: BLE001
            raise AudioProcessingError(
                "The uploaded file could not be decoded as audio."
            ) from exc
        mono = samples.mean(axis=1).astype(np.float32)
        audio = preprocess_audio(mono, sample_rate, target_sr=TARGET_SR)

    features = extract_features(audio.samples, audio.sample_rate)
    verdict = system.analyze(features)
    floor_ratio_before = estimate_noise_floor_ratio(audio.samples, audio.sample_rate)

    enhanced_rel_path = None
    enhanced_verdict = None
    floor_ratio_after = None
    improvement_percent = None
    if verdict["noise_present"] or verdict["quality"] != "Good":
        cleaned = reduce_noise(audio.samples)
        enhanced_name = f"{uuid.uuid4().hex}.wav"
        write_wav(ENHANCED_DIR / enhanced_name, cleaned, audio.sample_rate)
        enhanced_rel_path = f"enhanced/{enhanced_name}"
        enhanced_features = extract_features(cleaned, audio.sample_rate)
        enhanced_verdict = system.analyze(enhanced_features)
        floor_ratio_after = estimate_noise_floor_ratio(cleaned, audio.sample_rate)
        improvement_percent = round(
            max(0.0, (floor_ratio_before - floor_ratio_after))
            / max(floor_ratio_before, 1e-9) * 100.0,
            1,
        )

    return render_template(
        "results.html",
        error=None,
        filename=upload.filename,
        duration_s=round(audio.duration_s, 2),
        sample_rate=audio.original_sample_rate,
        analysis_sample_rate=audio.sample_rate,
        quality=verdict["quality"],
        quality_probabilities=verdict["quality_probabilities"],
        noise_present=verdict["noise_present"],
        noise_probability=verdict["noise_probability"],
        criteria=QUALITY_CRITERIA,
        feature_rows=_friendly_features(features),
        original_rel_path=f"uploads/{saved_path.name}",
        enhanced_rel_path=enhanced_rel_path,
        enhanced_quality=None if enhanced_verdict is None else enhanced_verdict["quality"],
        floor_ratio_before=round(floor_ratio_before, 4),
        floor_ratio_after=None if floor_ratio_after is None else round(floor_ratio_after, 4),
        improvement_percent=improvement_percent,
    )


@app.route("/health")
def health():
    return jsonify(
        status="ok",
        model_loaded=SYSTEM is not None,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
