# AI-Based Speech Quality and Noise Detection System

A Flask web application for a B.Tech CSE mini project. It accepts a speech
recording (microphone capture or file upload), extracts audio features with
librosa, grades speech quality as **Good / Moderate / Poor**, detects whether
background noise is present, and — when noise is detected — produces a
noise-reduced copy that can be played back next to the original.

The machine-learning results shown in the dashboard are real, measured
metrics from held-out corpus sentences the models never trained on.

## Features

- Microphone recording in the browser (MediaRecorder + client-side WAV
  encoding, so the server only ever receives plain PCM audio).
- File upload (WAV, MP3, FLAC, OGG, M4A, WEBM, OPUS; up to 25 MB).
- Preprocessing: mono downmix, resampling to 8 kHz, silence trimming,
  peak normalization, validation of duration/silence.
- 74 numeric audio features: 20 MFCC means and stds, 20 delta-MFCC means,
  Mel spectrogram level stats, zero-crossing rate, RMS energy, spectral
  centroid, bandwidth, flatness and rolloff (mean and std each).
- Two scikit-learn models (StandardScaler + RandomForest, 300 trees,
  balanced class weights): a 3-class quality grader and a binary
  noise detector.
- Evaluation: 5-fold StratifiedGroupKFold cross-validation plus a
  sentence-disjoint held-out test split; accuracy, macro precision, macro
  recall and macro F1 are stored in `models/model_metrics.json` and rendered
  on the dashboard.
- Noise reduction with STFT-domain spectral gating (noise profile estimated
  from the quietest frames, over-subtraction 2.0, gain floor 0.05), with a
  before/after comparison table and a re-classification of the enhanced clip.
- Results page with both audio players, the class probabilities, the noise
  verdict and every feature value.

## Project layout

```
voice_recognization/
├── app.py                 # Flask routes and analysis orchestration
├── train_model.py         # dataset labelling, feature build, training, evaluation
├── requirements.txt       # pinned dependency versions
├── conftest.py            # pytest bootstrap making the root importable
├── dataset/noizeus/       # archives/ (downloaded zips), extracted/ (WAV corpus)
├── data/features.csv      # feature matrix with labels (generated)
├── models/
│   ├── trained_model.pkl  # quality + noise pipelines, feature order (generated)
│   └── model_metrics.json # measured evaluation metrics (generated)
├── utils/
│   ├── audio_preprocessing.py
│   ├── feature_extraction.py
│   ├── noise_detection.py
│   └── noise_reduction.py
├── templates/             # base.html, index.html, dashboard.html, results.html
├── static/                # vendored Bootstrap 5 + icons, css/style.css, js/script.js,
│                          # uploads/ and enhanced/ hold user/generate audio
└── tests/                 # test_audio.py, test_features.py, test_app.py
```

## Dataset

NOIZEUS (Hu & Loizou, 2007, *Subjective evaluation and comparison of speech
enhancement algorithms*, Speech Communication 49:588-601): 30 phonetically
balanced IEEE sentences from six speakers, corrupted with eight real-world
noise types (airport, babble, car, exhibition, restaurant, street, station,
train) at SNRs of 0, 5, 10 and 15 dB. All files are 8 kHz mono 16-bit PCM.
It is distributed free of charge for research; cite the paper above when you
present this project.

Download (about 36 MB total) and extract:

```bash
mkdir -p dataset/noizeus/archives && cd dataset/noizeus/archives
for noise in babble car exhibition restaurant street airport station train; do
  for snr in 0dB 5dB 10dB 15dB; do
    curl -sSLo "${noise}_${snr}.zip" \
      "https://ecs.utdallas.edu/loizou/speech/noizeus/${noise}_${snr}.zip"
  done
done
curl -sSLo clean.zip "https://ecs.utdallas.edu/loizou/speech/noizeus/clean.zip"
mkdir -p ../extracted && cd ../extracted
for z in ../archives/*.zip; do unzip -nq "$z" -d .; done
```

### Labelling rule (quality criteria)

| Directory | Quality label | Noise present |
|---|---|---|
| `clean/`    | Good     | no  |
| `15dB/`     | Good     | yes |
| `10dB/`     | Moderate | yes |
| `5dB/`, `0dB/` | Poor  | yes |

Good means clean speech or noise at least 15 dB below speech level; Moderate
means noise around 10 dB below speech (clearly audible, speech dominates);
Poor means noise within 5 dB of the speech level, partly masking it.

## Installation

Python 3.12 is used here; 3.10+ works with the same pins. On Ubuntu images
that lack `python3-venv` and mark the environment as externally managed,
install at user level:

```bash
curl -sSLo /tmp/get-pip.py https://bootstrap.pypa.io/get-pip.py
python3 /tmp/get-pip.py --user --break-system-packages
python3 -m pip install --user --break-system-packages -r requirements.txt
```

Nothing writes outside `~/.local` and the project directory. If you prefer a
virtual environment and have `python3.12-venv` available:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
cd voice_recognization
python3 train_model.py          # builds data/features.csv (first run only), trains, evaluates
python3 app.py                   # serves http://127.0.0.1:5000
```

Open the printed URL, record or upload a clip, and read the results page.
`/dashboard` shows accuracy, precision, recall, F1, the confusion matrix and
feature importances from the latest training run. `--rebuild` recomputes the
feature matrix after dataset changes.

## Tests

```bash
python3 -m pytest tests -q
```

`test_audio.py` covers loading, mono downmix, resampling, normalization,
trimming and validation; `test_features.py` covers feature completeness,
physical ranges, direction of noise-sensitive features and spectral-gating
noise reduction; `test_app.py` exercises the Flask routes end to end with a
real corpus file (it skips automatically if the model has not been trained).

## Offline college-lab deployment

Bootstrap CSS/JS and the icon fonts are vendored under `static/`, so pages
render without internet access once dependencies are installed. To move the
project to a lab machine without network access for installs, either copy your
`~/.local/lib/python3.12/site-packages` directory to the same path on that
machine (same Python 3.12 minor version), or build a wheel bundle on a
connected machine and install from it there:

```bash
python3 -m pip download -r requirements.txt -d wheels/
# copy the project and wheels/ to the lab machine, then:
python3 -m pip install --user --break-system-packages --no-index --find-links wheels/ -r requirements.txt
```

## Troubleshooting

- `Trained model not found` — run `python3 train_model.py` before `app.py`.
- `Audio is silent and cannot be analysed` / `too short` — record at least a
  half-second of speech; the UI rejects silent or sub-0.2 s clips.
- Unsupported upload type — convert the clip to WAV and retry; the browser
  recording path always sends WAV.
- Port 5000 busy — change the port in the `app.run(...)` call at the bottom of
  `app.py`.
- Metrics page empty — training wrote `models/model_metrics.json`; rerun
  `train_model.py` if it was deleted.
