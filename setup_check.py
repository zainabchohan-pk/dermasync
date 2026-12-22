"""Stage 0 environment check for DermaSync.

Run:  .venv\\Scripts\\python.exe setup_check.py

1. Verifies every library imports and prints versions.
2. Downloads the MediaPipe FaceLandmarker model into models/ (once).
3. Downloads a public sample portrait into test_images/ (once).
4. Runs face landmark detection on it and saves an annotated image to outputs/.
"""
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parent
MODELS = ROOT / "models"
TEST_IMAGES = ROOT / "test_images"
OUTPUTS = ROOT / "outputs"

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_PATH = MODELS / "face_landmarker.task"

SAMPLE_URL = "https://storage.googleapis.com/mediapipe-assets/portrait.jpg"
SAMPLE_PATH = TEST_IMAGES / "sample_portrait.jpg"


def download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [skip] {dest.name} already present")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {url}")
    urllib.request.urlretrieve(url, dest)
    print(f"  saved {dest} ({dest.stat().st_size // 1024} KB)")


def main() -> int:
    print(f"Python {sys.version.split()[0]}")
    if sys.version_info[:2] not in [(3, 10), (3, 11), (3, 12)]:
        print("  WARNING: use Python 3.10-3.12 for mediapipe")

    print("\n[1] Library imports")
    import cv2
    import joblib
    import matplotlib
    import mediapipe as mp
    import numpy as np
    import pandas as pd
    import sklearn
    import streamlit

    for name, mod in [("opencv", cv2), ("mediapipe", mp), ("streamlit", streamlit),
                      ("scikit-learn", sklearn), ("numpy", np), ("pandas", pd),
                      ("joblib", joblib), ("matplotlib", matplotlib)]:
        print(f"  {name:<13}{mod.__version__}")

    print("\n[2] Assets")
    download(MODEL_URL, MODEL_PATH)
    download(SAMPLE_URL, SAMPLE_PATH)

    print("\n[3] Face landmark detection (CPU)")
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        num_faces=1,
    )
    bgr = cv2.imread(str(SAMPLE_PATH))
    if bgr is None:
        print("  FAIL: could not read sample image")
        return 1
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    with FaceLandmarker.create_from_options(options) as landmarker:
        t0 = time.perf_counter()
        result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        ms = (time.perf_counter() - t0) * 1000

    if not result.face_landmarks:
        print("  FAIL: no face detected")
        return 1

    pts = result.face_landmarks[0]
    print(f"  faces: {len(result.face_landmarks)}, landmarks: {len(pts)}, time: {ms:.0f} ms")

    h, w = bgr.shape[:2]
    for p in pts:
        cv2.circle(bgr, (int(p.x * w), int(p.y * h)), 1, (0, 255, 0), -1)
    OUTPUTS.mkdir(exist_ok=True)
    out = OUTPUTS / "setup_check_landmarks.jpg"
    cv2.imwrite(str(out), bgr)
    print(f"  annotated image: {out}")

    print("\nStage 0 check PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
