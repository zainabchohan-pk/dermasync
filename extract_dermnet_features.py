"""Run the vision pipeline once on the labelled DermNet photos and save raw measurements.

Run:  .venv\\Scripts\\python.exe extract_dermnet_features.py

Input   data/train/<class>/*, data/testing/<class>/*     (DermNet images, © DermNet)
        test_images/sample_portrait.jpg, My Photos/*      (healthy reference faces)
Output  data/dermnet_features.csv  - one row per image:
        split, label, file, dhash, face, ok, partial_face, issue codes, colour correction,
        and the RAW (uncalibrated) value of each of the 6 photo measurements.

Raw values are stored (not 0-100 scores) so calibrate_scores.py can fit the score ranges,
and train_visual_model.py / evaluate_dermnet.py can turn them into scores afterwards.
The images themselves are used for internal academic evaluation only.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import vision_utils as vu

ROOT = Path(__file__).parent
OUT = ROOT / "data" / "dermnet_features.csv"
LABELS = {"Acne": "Acne", "Eczemaa": "Eczema", "Rosacea": "Rosacea",
          "Actinic Keratosis": "Actinic Keratosis", "Basal Cell Carcinoma": "Basal Cell Carcinoma"}
RAW_KEYS = ["forehead_redness", "cheek_redness", "jawline_redness",
            "undereye_darkness", "skin_roughness", "spot_score"]


def dhash(img: np.ndarray) -> str:
    """64-bit difference hash: near-identical images get (almost) the same hash."""
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return "".join("1" if b else "0" for b in bits)


def row_for(path: Path, split: str, label: str) -> dict:
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    row = {"split": split, "label": label, "file": str(path.relative_to(ROOT)),
           "dhash": dhash(img) if img is not None else ""}
    r = vu.analyze_image(img, calibration="white_paper")   # same default as the app
    codes = [i.get("code") for i in r.issues]
    row.update({"face": bool(r.features), "ok": r.ok, "partial_face": "partial_face" in codes,
                "codes": ";".join(c for c in codes if c), "colour": r.calibration})
    for k in RAW_KEYS:
        v = r.raw.get(k) if r.raw else None
        row[f"raw_{k}"] = float(v) if v is not None and np.isfinite(v) else np.nan
    # Diagnostic alternatives for redness (cheeks averaged), see vision_utils.measure_zones.
    for alt in ("redness_ratio", "redness_patchy"):
        vals = [r.zone_stats[z][alt] for z in ("right_cheek", "left_cheek")
                if r.zone_stats and z in r.zone_stats]
        row[f"diag_cheek_{alt}"] = float(np.mean(vals)) if vals else np.nan
    return row


def main() -> int:
    rows, t0 = [], time.perf_counter()
    for split in ("train", "testing"):
        for folder, label in LABELS.items():
            d = ROOT / "data" / split / folder
            for p in sorted(d.iterdir()) if d.exists() else []:
                if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    rows.append(row_for(p, split, label))
        print(f"{split}: {sum(r['split'] == split for r in rows)} images")
    healthy = [ROOT / "test_images" / "sample_portrait.jpg"]
    if (ROOT / "My Photos").exists():
        healthy += sorted(p for p in (ROOT / "My Photos").iterdir()
                          if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    for p in healthy:
        rows.append(row_for(p, "healthy_ref", "Healthy"))
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print(f"Saved {OUT} ({len(df)} rows) in {time.perf_counter() - t0:.0f}s")
    print(df.groupby(["split", "label"])[["face", "ok", "partial_face"]].sum().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
