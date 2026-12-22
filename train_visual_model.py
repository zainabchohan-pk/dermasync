"""E - Real-photo model: what the skin LOOKS like, learned from labelled DermNet photos.

Run:  .venv\\Scripts\\python.exe train_visual_model.py     (after calibrate_scores.py)

The main model is trained on synthetic data and explains the ROOT CAUSE using photo
scores + lifestyle answers. This second, small model is trained on REAL labelled photos
and only answers "which skin pattern does this photo look like?" (Acne / Eczema / Rosacea).
The app shows it as a second opinion and uses it in the spot safety rule.

Inputs: the calibrated photo scores (redness x3, roughness, spots). Under-eye darkness is
left out on purpose: many DermNet photos have black bars over the eyes, so that score
would teach the model "black bar = rosacea" instead of anything about skin.
Duplicates (near-identical images, difference-hash distance <= 6) are removed so no test
photo also appears in training.

Outputs: models/visual_model.pkl, reports/visual_model_metrics.json,
         reports/visual_model_confusion.png
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import vision_utils as vu

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).parent
FEATURES_CSV = ROOT / "data" / "dermnet_features.csv"
MODEL_PATH = ROOT / "models" / "visual_model.pkl"
REPORTS = ROOT / "reports"
CLASSES = ["Acne", "Eczema", "Rosacea"]
FEATURES = ["forehead_redness", "cheek_redness", "jawline_redness", "skin_roughness", "spot_score"]
KINDS = {"forehead_redness": "redness", "cheek_redness": "redness", "jawline_redness": "redness",
         "skin_roughness": "roughness", "spot_score": "spots"}
DUP_DISTANCE = 6
SEED = 42


def hamming(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


def load() -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(FEATURES_CSV, dtype={"dhash": str})
    df = df[df["ok"] & df["label"].isin(CLASSES) & df["split"].isin(["train", "testing"])].copy()
    for f in FEATURES:
        df[f] = df[f"raw_{f}"].apply(lambda v: vu.to_score(v, KINDS[f]))
    # Remove near-duplicates: inside train, and test photos that also appear in train.
    kept, seen, dups = [], [], {"train_internal": 0, "test_in_train": 0, "test_internal": 0}
    for split in ("train", "testing"):
        for idx, row in df[df["split"] == split].iterrows():
            match = next((s for s in seen if hamming(row["dhash"], s[0]) <= DUP_DISTANCE), None)
            if match is None:
                kept.append(idx)
                seen.append((row["dhash"], split))
            elif split == "train":
                dups["train_internal"] += 1
            else:
                dups["test_in_train" if match[1] == "train" else "test_internal"] += 1
    return df.loc[kept], dups


def main() -> int:
    df, dups = load()
    train, test = df[df["split"] == "train"], df[df["split"] == "testing"]
    print(f"Usable photos after removing duplicates {dups}:")
    print(f"  train {train['label'].value_counts().to_dict()}")
    print(f"  test  {test['label'].value_counts().to_dict()}\n")
    Xtr, ytr, Xte, yte = train[FEATURES], train["label"], test[FEATURES], test["label"]

    models = {
        "Majority class (baseline)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": Pipeline([("scale", StandardScaler()),
                                         ("model", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                                class_weight="balanced", random_state=SEED),
    }
    results = {}
    for name, m in models.items():
        m.fit(Xtr, ytr)
        pred = m.predict(Xte)
        results[name] = {"test_accuracy": round(accuracy_score(yte, pred), 4),
                         "test_balanced_accuracy": round(balanced_accuracy_score(yte, pred), 4),
                         "test_macro_f1": round(f1_score(yte, pred, average="macro"), 4)}
        print(f"{name:<26} accuracy {results[name]['test_accuracy']:.3f}   "
              f"balanced {results[name]['test_balanced_accuracy']:.3f}   "
              f"macro F1 {results[name]['test_macro_f1']:.3f}")

    rf = models["Random Forest"]
    pred = rf.predict(Xte)
    report_txt = classification_report(yte, pred, labels=CLASSES, digits=3, zero_division=0)
    print("\nRandom Forest on the TEST split:\n" + report_txt)

    all_df = pd.concat([train, test])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_scores = cross_val_score(RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                                       class_weight="balanced", random_state=SEED),
                                all_df[FEATURES], all_df["label"], cv=cv, scoring="balanced_accuracy")
    print(f"5-fold CV on all {len(all_df)} usable photos: balanced accuracy "
          f"{cv_scores.mean():.3f} +/- {cv_scores.std():.3f}")
    importance = dict(zip(FEATURES, np.round(rf.feature_importances_, 3)))
    print("Feature importance:", importance)

    REPORTS.mkdir(exist_ok=True)
    cm = confusion_matrix(yte, pred, labels=CLASSES)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Real-photo model - DermNet test split")
    fig.tight_layout()
    fig.savefig(REPORTS / "visual_model_confusion.png", dpi=150)
    plt.close(fig)

    metrics = {
        "data": "DermNet photos with a detectable face, duplicates removed",
        "duplicates_removed": dups,
        "train_counts": train["label"].value_counts().to_dict(),
        "test_counts": test["label"].value_counts().to_dict(),
        "models": results,
        "random_forest_cv_balanced_accuracy": {"mean": round(float(cv_scores.mean()), 4),
                                               "std": round(float(cv_scores.std()), 4)},
        "per_class": classification_report(yte, pred, labels=CLASSES, output_dict=True, zero_division=0),
        "feature_importance": {k: float(v) for k, v in importance.items()},
        "confusion_matrix": {"labels": CLASSES, "matrix": cm.tolist()},
    }
    (REPORTS / "visual_model_metrics.json").write_text(json.dumps(metrics, indent=2))
    rf.fit(all_df[FEATURES], all_df["label"])   # final model uses every usable photo
    joblib.dump({"pipeline": rf, "features": FEATURES, "classes": list(rf.classes_),
                 "metrics": {"test": results["Random Forest"],
                             "cv_balanced_accuracy": metrics["random_forest_cv_balanced_accuracy"]}},
                MODEL_PATH, compress=3)
    print(f"\nSaved {MODEL_PATH} (refit on all {len(all_df)} photos) and reports/visual_model_*")
    return 0


if __name__ == "__main__":
    sys.exit(main())
