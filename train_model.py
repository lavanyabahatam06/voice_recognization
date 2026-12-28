"""Dataset preparation, model training, and honest evaluation.

Run from the project root:
    python3 train_model.py            # build features.csv if absent, train, save
    python3 train_model.py --rebuild  # recompute features.csv from the corpus

Stages implemented here (Stage 3 and Stage 4 of the project plan):

1. Walk dataset/noizeus/extracted and emit one row per WAV file:
   - clean/<file>            -> quality "Good",   noise_present 0
   - 15dB/<file>             -> quality "Good",   noise_present 1
   - 10dB/<file>             -> quality "Moderate", noise_present 1
   - 0dB/ and 5dB/<file>     -> quality "Poor",    noise_present 1
   plus every extracted audio feature. Filename metadata (sentence id, noise
   type, SNR) is preserved as columns for auditing, never as model input.

2. Train two scikit-learn pipelines (StandardScaler + RandomForest):
   - quality_model over the 3-class grade label
   - noise_model over the binary noise-present label

3. Evaluate with sentence-disjoint splits only: the same IEEE sentence appears
   at every noise/SNR combination, so a random split would leak sentence
   identity between train and test and inflate scores. StratifiedGroupKFold
   keeps whole sentences on one side of every split. Reported metrics come
   from held-out sentences the models never saw during fitting.

4. Persist models/trained_model.pkl (bundle consumed by
   utils.noise_detection) and models/model_metrics.json (rendered on the
   dashboard template).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from utils.audio_preprocessing import TARGET_SR, preprocess_file
from utils.feature_extraction import extract_features

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset" / "noizeus" / "extracted"
FEATURES_CSV = BASE_DIR / "data" / "features.csv"
MODEL_PATH = BASE_DIR / "models" / "trained_model.pkl"
METRICS_PATH = BASE_DIR / "models" / "model_metrics.json"

#: Directory name -> (quality label, noise-present flag).
LABELS_BY_DIRECTORY = {
    "clean": ("Good", 0),
    "15dB": ("Good", 1),
    "10dB": ("Moderate", 1),
    "5dB": ("Poor", 1),
    "0dB": ("Poor", 1),
}

NOISY_FILENAME = re.compile(r"^sp(\d+)_(\w+)_sn(\d+)\.wav$")


def describe_row(path: Path) -> dict | None:
    """Derive label columns for one corpus file; None for unexpected files."""
    top = path.parent.name
    if top not in LABELS_BY_DIRECTORY:
        return None
    quality, noise_present = LABELS_BY_DIRECTORY[top]
    if top == "clean":
        sentence, noise_type, snr_db = path.stem.replace("sp", ""), "none", 99
    else:
        match = NOISY_FILENAME.match(path.name)
        if match is None:
            return None
        sentence, noise_type, snr_db = match.group(1), match.group(2), int(
            match.group(3)
        )
    return {
        "file": str(path.relative_to(BASE_DIR)),
        "sentence": f"sp{sentence}",
        "noise_type": noise_type,
        "snr_db": snr_db,
        "quality": quality,
        "noise_present": noise_present,
    }


def build_feature_frame(force: bool = False) -> pd.DataFrame:
    """Extract features for every corpus clip into data/features.csv."""
    FEATURES_CSV.parent.mkdir(parents=True, exist_ok=True)
    if FEATURES_CSV.is_file() and not force:
        frame = pd.read_csv(FEATURES_CSV)
        print(f"Loaded existing features: {FEATURES_CSV} ({len(frame)} rows)")
        return frame

    rows = []
    wav_paths = sorted(DATASET_DIR.glob("*/*.wav"))
    if not wav_paths:
        raise SystemExit(f"No corpus WAV files under {DATASET_DIR}. "
                         "Run the dataset download/extract step first.")

    started = time.time()
    for position, path in enumerate(wav_paths, start=1):
        metadata = describe_row(path)
        if metadata is None:
            print(f"Skipping unrecognised file: {path.name}")
            continue
        audio = preprocess_file(path, target_sr=TARGET_SR)
        features = extract_features(audio.samples, audio.sample_rate)
        rows.append({**metadata, **features})
        if position % 100 == 0:
            print(f"  processed {position}/{len(wav_paths)} files")

    frame = pd.DataFrame(rows)
    frame.to_csv(FEATURES_CSV, index=False)
    print(f"Wrote {len(frame)} rows to {FEATURES_CSV} "
          f"in {time.time() - started:.0f}s")
    return frame


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """All columns that are model inputs (everything except metadata)."""
    metadata = {"file", "sentence", "noise_type", "snr_db", "quality", "noise_present"}
    return [column for column in frame.columns if column not in metadata]


def make_pipeline() -> Pipeline:
    """Standardize features then grow a depth-limited random forest."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=None,
                    min_samples_leaf=1,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def grouped_cv_summary(model, x, y, groups) -> dict:
    """Cross-validated metrics over sentence-disjoint folds."""
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_validate(
        model, x, y, groups=groups, cv=splitter,
        scoring=["accuracy", "f1_macro", "precision_macro", "recall_macro"],
        n_jobs=-1,
    )
    return {
        "cv_accuracy_mean": float(scores["test_accuracy"].mean()),
        "cv_accuracy_std": float(scores["test_accuracy"].std()),
        "cv_f1_macro_mean": float(scores["test_f1_macro"].mean()),
        "cv_f1_macro_std": float(scores["test_f1_macro"].std()),
        "cv_precision_macro_mean": float(scores["test_precision_macro"].mean()),
        "cv_recall_macro_mean": float(scores["test_recall_macro"].mean()),
    }


def test_report(model, x_test, y_test, labels) -> dict:
    """Held-out metrics and confusion matrix for one trained model."""
    prediction = model.predict(x_test)
    return {
        "test_accuracy": float(accuracy_score(y_test, prediction)),
        "test_precision_macro": float(precision_score(y_test, prediction, average="macro", zero_division=0)),
        "test_recall_macro": float(recall_score(y_test, prediction, average="macro", zero_division=0)),
        "test_f1_macro": float(f1_score(y_test, prediction, average="macro", zero_division=0)),
        "confusion_matrix": {
            "labels": [str(label) for label in labels],
            "values": confusion_matrix(y_test, prediction, labels=labels).tolist(),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true",
                        help="recompute features.csv from the corpus")
    args = parser.parse_args()

    frame = build_feature_frame(force=args.rebuild)
    columns = feature_columns(frame)
    x = frame[columns].to_numpy(dtype=np.float64)

    quality_y = frame["quality"].to_numpy()
    noise_y = frame["noise_present"].to_numpy()
    groups = frame["sentence"].to_numpy()  # sentence-disjoint evaluation

    # Single stratified, group-aware split for the final held-out test set.
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=7)
    train_index, test_index = next(outer.split(x, quality_y, groups=groups))
    x_train, x_test = x[train_index], x[test_index]

    quality_train, quality_test = quality_y[train_index], quality_y[test_index]
    noise_train, noise_test = noise_y[train_index], noise_y[test_index]

    print(f"Training rows: {len(train_index)} | held-out rows: {len(test_index)}")
    print(f"Held-out sentences (never trained on): "
          f"{sorted(set(frame['sentence'].iloc[test_index]))}")

    quality_model = make_pipeline()
    noise_model = make_pipeline()

    print("Evaluating quality model with 5-fold grouped cross-validation...")
    quality_cv = grouped_cv_summary(quality_model, x, quality_y, groups)
    print("Evaluating noise model with 5-fold grouped cross-validation...")
    noise_cv = grouped_cv_summary(noise_model, x, noise_y, groups)

    quality_model.fit(x_train, quality_train)
    noise_model.fit(x_train, noise_train)

    quality_labels = ["Good", "Moderate", "Poor"]
    quality_report = test_report(quality_model, x_test, quality_test, quality_labels)
    noise_report = test_report(noise_model, x_test, noise_test, [0, 1])

    importances = quality_model.named_steps["classifier"].feature_importances_
    top_features = sorted(
        zip(columns, importances.tolist()), key=lambda item: -item[1]
    )[:12]

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "quality_model": quality_model,
            "noise_model": noise_model,
            "feature_names": columns,
            "quality_classes": quality_labels,
            "metadata": {
                "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "n_training_rows": int(len(train_index)),
                "n_test_rows": int(len(test_index)),
            },
        },
        MODEL_PATH,
    )

    metrics = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": {
            "total_clips": int(len(frame)),
            "clean_clips": int((frame["quality"].eq("Good") & (frame["snr_db"] == 99)).sum()),
            "class_counts": frame["quality"].value_counts().to_dict(),
            "noise_counts": frame["noise_present"].value_counts().astype(int).to_dict(),
            "snr_levels_db": sorted(int(v) for v in frame["snr_db"].unique()),
            "noise_types": sorted(frame["noise_type"].unique().tolist()),
            "sample_rate_hz": TARGET_SR,
        },
        "evaluation_protocol": (
            "StratifiedGroupKFold with the IEEE sentence id as group: train and "
            "test never share a sentence; CV metrics use 5 such splits."
        ),
        "quality_model": {**quality_cv, **quality_report},
        "noise_model": {**noise_cv, **noise_report},
        "top_features": [{"feature": name, "importance": round(value, 4)}
                         for name, value in top_features],
        "feature_count": len(columns),
        "classifier": "RandomForestClassifier(300 trees, class_weight=balanced)",
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    print(f"Quality test accuracy: {quality_report['test_accuracy']:.3f} | "
          f"macro F1: {quality_report['test_f1_macro']:.3f}")
    print(f"Noise   test accuracy: {noise_report['test_accuracy']:.3f} | "
          f"macro F1: {noise_report['test_f1_macro']:.3f}")
    print(f"Saved model bundle: {MODEL_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")


if __name__ == "__main__":
    main()
