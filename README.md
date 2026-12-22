# DermaSync

Multimodal facial skin diagnostic and root-cause analysis system.
Computer vision (OpenCV + MediaPipe) extracts skin metrics from a photo; a
Random Forest combines them with lifestyle data to predict a condition and its cause.
CPU only, no GPU required.

## Setup (Windows, Python 3.11)

```powershell
py install 3.11                      # if Python 3.11 is not installed
py -V:3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe setup_check.py   # downloads model + sample image, tests face detection
.venv\Scripts\streamlit run app.py        # opens http://localhost:8501
```

## Put it online

See **[DEPLOY.md](DEPLOY.md)**: free hosting on Streamlit Community Cloud, in about 15 minutes.

## Project layout

| Path | Purpose | Stage |
|---|---|---|
| `setup_check.py` | Environment and face-detection smoke test | 0 |
| `create_data.py` | Generates the 10,500-row synthetic dataset (`skin_diagnostic_dataset.csv`) | 1 |
| `validate_data.py` | Checks ranges, balance, single-feature leakage and baseline RF accuracy | 1 |
| `data/` | Backup of the original 600-row dataset | |
| `train_model.py` | Trains the Random Forest, saves metrics and `models/skin_model.pkl` | 2 |
| `reports/` | Confusion matrix, feature importance, classification report, `metrics.json` | 2 |
| `vision_utils.py` | Lighting calibration, zone cropping, redness/roughness/darkness scores | 3 |
| `test_vision.py` | Builds synthetic test photos and checks lighting, redness, quality gates, speed | 3 |
| `test_images/synthetic/` | Warm/cool/dark/blurry/reddened/white-paper variants of the sample portrait | 3 |
| `app.py` | Web app: landing page + 3-step check (photo, questions, result) | 4, 6 |
| `diagnosis.py` | Feature fusion, model prediction, root-cause text, advice, steroid flag | 4 |
| `test_app.py` | Tests the diagnosis logic and runs the app headless (Streamlit AppTest) | 4 |
| `evaluate_photos.py` | Runs real photos (default `My Photos/`) with robustness checks | 5 |
| `extract_dermnet_features.py` | Runs the pipeline on the labelled DermNet photos in `data/` → `data/dermnet_features.csv` | 6 |
| `calibrate_scores.py` | Fits the raw → 0-100 score ranges on labelled photos → `models/calibration.json` | 6 |
| `train_visual_model.py` | Real-photo model (Acne / Eczema / Rosacea) → `models/visual_model.pkl` | 6 |
| `evaluate_dermnet.py` | Before/after evaluation on DermNet → `reports/dermnet_evaluation.md` | 6 |
| `.streamlit/config.toml` | White + blue theme | 6 |
| `reports/PROJECT_REPORT.md` | Results, limitations and defense demo script | 5 |
| `models/` | `face_landmarker.task` (MediaPipe) and the trained model | |
| `test_images/` | Sample face photos for testing | |
| `outputs/` | Plots, logs, annotated images | |

## Technical notes

- MediaPipe 1.x removed the legacy `mp.solutions.face_mesh` API. This project uses the
  **FaceLandmarker Tasks API** (478 landmarks, a superset of the 468-point Face Mesh).
- `opencv-contrib-python` is used because mediapipe depends on it. Do not also install
  `opencv-python`; the two packages conflict over `cv2`.
- White-paper lighting calibration is optional; Gray-World white balance is the fallback.
- Gray-World can under-read redness when the background is strongly coloured (e.g. red
  curtains). The white-paper reference does not have this problem.
- The raw-to-score ranges in `vision_utils.CALIBRATION` are provisional (anchored on one
  studio portrait and two selfies). See `reports/PROJECT_REPORT.md` for details.
- `My Photos/` is git-ignored so personal photos are never committed.
- `data/train` and `data/testing` contain DermNet images (© DermNet). They are used only for
  internal academic evaluation and calibration; do not publish or redistribute them.

## Full rebuild order (Stage 6)

```powershell
.venv\Scripts\python.exe extract_dermnet_features.py   # ~1 min
.venv\Scripts\python.exe calibrate_scores.py
.venv\Scripts\python.exe create_data.py
.venv\Scripts\python.exe validate_data.py
.venv\Scripts\python.exe train_model.py
.venv\Scripts\python.exe train_visual_model.py
.venv\Scripts\python.exe evaluate_dermnet.py
.venv\Scripts\python.exe test_vision.py
.venv\Scripts\python.exe test_app.py
```

> Educational decision-support tool. Not a medical diagnosis.
# dermasync
