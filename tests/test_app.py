"""Route-level tests for the Flask application.

Uses Flask's test client, so no server process or network is involved. The
analyzed clip is a real corpus file from the held-out NOIZEUS directories, so
these tests assert genuine end-to-end behaviour of preprocessing, feature
extraction, both trained models, and spectral-gating enhancement.

The tests skip with a clear reason when the model bundle is missing, which is
the state of a fresh clone before ``python3 train_model.py`` has run.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app import app

from utils.noise_detection import MODEL_PATH

BASE_DIR = Path(__file__).resolve().parent.parent
CORPUS_DIR = BASE_DIR / "dataset" / "noizeus" / "extracted"


def corpus_file(subdirectory: str, name: str) -> Path:
    path = CORPUS_DIR / subdirectory / name
    if not path.is_file():
        pytest.skip(f"corpus file missing: {path}")
    return path


@pytest.fixture()
def client():
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


@pytest.mark.skipif(not MODEL_PATH.is_file(), reason="model not trained yet")
class TestRoutes:
    def test_health_reports_loaded_model(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.get_json()["model_loaded"] is True

    def test_index_renders_recording_controls(self, client):
        html = client.get("/").get_data(as_text=True)
        assert "Record with microphone" in html
        assert "/static/js/script.js" in html

    def test_dashboard_shows_measured_metrics(self, client):
        html = client.get("/dashboard").get_data(as_text=True)
        assert "Quality model" in html
        assert "Confusion matrix" in html

    def test_missing_upload_is_rejected_with_friendly_page(self, client):
        response = client.post("/analyze", data={})
        assert response.status_code == 422
        assert "No audio was received" in response.get_data(as_text=True)

    def test_clean_corpus_clip_is_graded_good(self, client):
        path = corpus_file("clean", "sp21.wav")
        with open(path, "rb") as handle:
            response = client.post(
                "/analyze",
                data={"audio": (handle, "sp21.wav")},
                content_type="multipart/form-data",
            )
        assert response.status_code == 200
        html = response.get_data(as_text=True)
        assert "Good" in html
        assert "Not detected" in html  # clean clip: no noise verdict expected

    def test_poor_snr_clip_gets_enhanced_audio(self, client):
        path = corpus_file("0dB", "sp21_babble_sn0.wav")
        with open(path, "rb") as handle:
            response = client.post(
                "/analyze",
                data={"audio": (handle, "babble.wav")},
                content_type="multipart/form-data",
            )
        assert response.status_code == 200
        html = response.get_data(as_text=True)
        assert "Enhanced audio" in html
        assert "/static/enhanced/" in html
