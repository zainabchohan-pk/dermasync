"""Stage 2 - Train and evaluate the DermaSync classifier.

Run:  .venv\\Scripts\\python.exe train_model.py

Steps
  1. Load skin_diagnostic_dataset.csv and make a stratified 80/20 train/test split.
  2. Compare two simple baselines with 5-fold cross-validation on the training set.
  3. Tune a Random Forest with a small grid search (5-fold CV).
  4. Compare visual-only vs lifestyle-only vs fused features (proves multimodal value).
  5. Evaluate the best model once on the untouched test set.
  6. Save the model bundle and report artifacts.

Outputs
  models/skin_model.pkl          pipeline + feature order + class list + metrics
  reports/metrics.json           all scores in machine-readable form
  reports/classification_report.txt
  reports/confusion_matrix.png
  reports/feature_importance.png
"""
import json
import time
from datetime import date
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

matplotlib.use("Agg")  # save figures without opening a window
import matplotlib.pyplot as plt  # noqa: E402

from create_data import (CLASSES, FEATURES, LIFESTYLE_FEATURES, OUTPUT_CSV,  # noqa: E402
                         TARGET, VISUAL_FEATURES)

SEED = 42
ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "skin_model.pkl"
REPORTS = ROOT / "reports"

SHORT_NAMES = {
    "Healthy Skin": "Healthy",
    "Hormonal / Stress Jawline Acne": "Hormonal Acne",
    "Hard-Water & Smog Barrier Damage": "Barrier Damage",
    "Steroid / Formula Cream Erythema": "Steroid Erythema",
    "Dehydration & Sleep-Deprived Pigmentation": "Sleep Pigment.",
    "Acne Breakouts (Clogged Pores)": "Acne Breakouts",
}


def make_rf() -> Pipeline:
    # The imputer is a safety net: if a value ever arrives empty, use the training median.
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        # n_jobs=1 here; parallelism is done by the CV / grid search instead (no nesting).
        ("model", RandomForestClassifier(random_state=SEED, n_jobs=1, class_weight="balanced")),
    ])


def baselines() -> dict:
    return {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000)),
        ]),
        "Decision Tree": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DecisionTreeClassifier(max_depth=8, random_state=SEED)),
        ]),
    }


def plot_confusion(y_true, y_pred, path: Path) -> None:
    labels = [SHORT_NAMES[c] for c in CLASSES]
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(
        ax=axes[0], cmap="Blues", colorbar=False, xticks_rotation=30)
    axes[0].set_title("Counts")
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    ConfusionMatrixDisplay(cm_norm, display_labels=labels).plot(
        ax=axes[1], cmap="Blues", colorbar=False, xticks_rotation=30, values_format=".2f")
    axes[1].set_title("Normalized by true class (recall)")
    fig.suptitle("DermaSync Random Forest - Test Set Confusion Matrix")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_importance(importances: pd.DataFrame, path: Path) -> None:
    imp = importances.sort_values("mean")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(imp.index, imp["mean"], xerr=imp["std"], color="#3b7dd8")
    ax.set_xlabel("Drop in test accuracy when the feature is shuffled")
    ax.set_title("Permutation Feature Importance (test set)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)

    df = pd.read_csv(ROOT / OUTPUT_CSV)
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"Train: {len(X_train)} rows, Test: {len(X_test)} rows")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    print("\n[1] Baselines (5-fold CV on training set)")
    baseline_scores = {}
    for name, pipe in baselines().items():
        s = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
        baseline_scores[name] = {"cv_accuracy_mean": round(s.mean(), 4),
                                 "cv_accuracy_std": round(s.std(), 4)}
        print(f"  {name:<20}{s.mean():.3f} +/- {s.std():.3f}")

    print("\n[2] Random Forest grid search (5-fold CV)")
    grid = {
        "model__n_estimators": [300],
        "model__max_depth": [None, 12, 20],
        "model__min_samples_leaf": [1, 3, 5],
    }
    search = GridSearchCV(make_rf(), grid, cv=cv, scoring="accuracy", n_jobs=-1)
    t0 = time.perf_counter()
    search.fit(X_train, y_train)
    print(f"  best params: {search.best_params_}")
    print(f"  best CV accuracy: {search.best_score_:.3f} "
          f"(+/- {search.cv_results_['std_test_score'][search.best_index_]:.3f})"
          f"  [{time.perf_counter() - t0:.0f}s]")
    best = search.best_estimator_  # n_jobs=1: fast single predictions in the app

    print("\n[3] Modality comparison (5-fold CV, best RF settings)")
    modality_sets = {
        f"Visual only ({len(VISUAL_FEATURES)} photo features)": VISUAL_FEATURES,
        f"Lifestyle only ({len(LIFESTYLE_FEATURES)} form features)": LIFESTYLE_FEATURES,
        f"Fused (all {len(FEATURES)} features)": FEATURES,
    }
    modality_scores = {}
    for name, cols in modality_sets.items():
        pipe = make_rf().set_params(**search.best_params_)
        s = cross_val_score(pipe, X_train[cols], y_train, cv=cv, scoring="accuracy", n_jobs=-1)
        modality_scores[name] = round(s.mean(), 4)
        print(f"  {name:<34}{s.mean():.3f} +/- {s.std():.3f}")

    print("\n[4] Test set evaluation")
    y_pred = best.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    report_txt = classification_report(y_test, y_pred, labels=CLASSES, digits=3)
    report_dict = classification_report(y_test, y_pred, labels=CLASSES, output_dict=True)
    print(f"  accuracy: {test_acc:.3f}   macro F1: {macro_f1:.3f}")
    print(report_txt)

    single = X_test.iloc[[0]]
    t0 = time.perf_counter()
    for _ in range(20):
        best.predict_proba(single)
    latency_ms = (time.perf_counter() - t0) / 20 * 1000
    print(f"  single-prediction latency: {latency_ms:.1f} ms")

    print("\n[5] Permutation importance (test set)")
    perm = permutation_importance(best, X_test, y_test, n_repeats=10,
                                  random_state=SEED, n_jobs=-1)
    importances = pd.DataFrame({"mean": perm.importances_mean, "std": perm.importances_std},
                               index=FEATURES)
    print(importances.sort_values("mean", ascending=False).round(4).to_string())

    plot_confusion(y_test, y_pred, REPORTS / "confusion_matrix.png")
    plot_importance(importances, REPORTS / "feature_importance.png")
    (REPORTS / "classification_report.txt").write_text(
        f"DermaSync Random Forest - test set ({len(X_test)} rows)\n"
        f"Best params: {search.best_params_}\n"
        f"Accuracy: {test_acc:.4f}   Macro F1: {macro_f1:.4f}\n\n{report_txt}")

    metrics = {
        "trained_on": str(date.today()),
        "dataset_rows": len(df),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "baselines": baseline_scores,
        "modality_cv_accuracy": modality_scores,
        "random_forest": {
            "best_params": search.best_params_,
            "cv_accuracy_mean": round(search.best_score_, 4),
            "cv_accuracy_std": round(float(search.cv_results_["std_test_score"][search.best_index_]), 4),
            "test_accuracy": round(test_acc, 4),
            "test_macro_f1": round(macro_f1, 4),
            "per_class": {c: {k: round(report_dict[c][k], 4)
                              for k in ("precision", "recall", "f1-score")} for c in CLASSES},
            "latency_ms": round(latency_ms, 2),
        },
        "permutation_importance": importances["mean"].round(4).to_dict(),
    }
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    bundle = {
        "pipeline": best,
        "features": FEATURES,
        "classes": list(best.classes_),
        "metrics": metrics["random_forest"],
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
    }
    joblib.dump(bundle, MODEL_PATH, compress=3)
    print(f"\nSaved model: {MODEL_PATH} ({MODEL_PATH.stat().st_size // 1024} KB)")
    print(f"Saved reports in: {REPORTS}")


if __name__ == "__main__":
    main()
