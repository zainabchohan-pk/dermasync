"""Fit the raw -> 0-100 score ranges on labelled photos (replaces the hand-set ranges).

Run:  .venv\\Scripts\\python.exe calibrate_scores.py      (after extract_dermnet_features.py)

For each measurement, a healthy anchor and a condition anchor are taken:
    redness   healthy faces  vs  Rosacea (diffuse redness)      - cheek redness
    roughness healthy faces  vs  Eczema  (dry, rough skin)       - skin roughness
    spots     healthy faces  vs  Acne    (pimples / pustules)    - spot score
The linear map is chosen so the healthy median scores 27 and the condition median 75,
matching the "Healthy Skin" and condition averages of the training data.
Only the TRAIN split is used, so the TEST split stays untouched for evaluate_dermnet.py.
Under-eye darkness has no labelled condition here and keeps its default range.

Output: models/calibration.json (read automatically by vision_utils.py).
"""
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import vision_utils as vu

ROOT = Path(__file__).parent
FEATURES_CSV = ROOT / "data" / "dermnet_features.csv"
HEALTHY_SCORE, CONDITION_SCORE = 27.0, 75.0
ANCHORS = {
    "redness": ("cheek_redness", "Rosacea"),
    "roughness": ("skin_roughness", "Eczema"),
    "spots": ("spot_score", "Acne"),
}


def main() -> int:
    df = pd.read_csv(FEATURES_CSV)
    ok = df[df["ok"]]
    healthy = ok[ok["split"] == "healthy_ref"]
    train = ok[ok["split"] == "train"]
    print(f"Healthy reference faces: {len(healthy)}   usable train photos: "
          f"{train['label'].value_counts().to_dict()}\n")

    cols = [c for c in df.columns if c.startswith("raw_")]
    table = pd.concat([healthy, train]).groupby("label")[cols].median().round(2)
    table.columns = [c[4:] for c in table.columns]
    print("Median RAW values (healthy refs + train split):")
    print(table.to_string(), "\n")

    ranges, notes = {}, []
    for kind, (feat, cond) in ANCHORS.items():
        h = float(healthy[f"raw_{feat}"].median())
        cvals = train.loc[train["label"] == cond, f"raw_{feat}"].dropna()
        c = float(cvals.median()) if len(cvals) else float("nan")
        default = vu.CALIBRATION_DEFAULTS[kind]
        if not np.isfinite(c) or c <= h + 1e-3 or len(cvals) < 5:
            notes.append(f"{kind}: {cond} median ({c:.2f}) not above healthy ({h:.2f}) or too few "
                         f"photos ({len(cvals)}); kept default {default}")
            ranges[kind] = {"range": list(default), "fitted": False}
            continue
        slope = (CONDITION_SCORE - HEALTHY_SCORE) / (c - h)
        low = h - HEALTHY_SCORE / slope
        high = low + 100.0 / slope
        ranges[kind] = {"range": [round(low, 3), round(high, 3)], "fitted": True,
                        "healthy_median": round(h, 3), "condition": cond,
                        "condition_median": round(c, 3), "condition_photos": int(len(cvals)),
                        "default_range": list(default)}
        print(f"{kind:<10} healthy {h:6.2f} -> 27   {cond} {c:6.2f} -> 75   "
              f"range [{low:.2f}, {high:.2f}]   (was {default})")
    ranges["darkness"] = {"range": list(vu.CALIBRATION_DEFAULTS["darkness"]), "fitted": False}
    notes.append("darkness: no labelled under-eye condition in the data; kept default")
    for n in notes:
        print("NOTE:", n)

    out = {"fitted_on": str(date.today()), "healthy_reference_faces": int(len(healthy)),
           "source": "DermNet train split + healthy reference faces", "ranges": ranges}
    path = vu.CALIBRATION_FILE
    path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
