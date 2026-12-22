"""Stage 1 - Sanity checks for skin_diagnostic_dataset.csv.

Run:  .venv\\Scripts\\python.exe validate_data.py

Checks: shape, columns, value ranges, missing values, class balance,
how predictive each single feature is (should be well below 100%), and a
quick 5-fold Random Forest accuracy (target band: roughly 88-96%).
No model is saved here; training happens in Stage 2.
"""
import sys

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

from create_data import BINARY, CLASSES, FEATURES, OUTPUT_CSV, RANGES, TARGET

df = pd.read_csv(OUTPUT_CSV)
problems = []

print(f"Shape: {df.shape}")
if len(df) != 10_500:
    problems.append(f"expected 10,500 rows, got {len(df)}")
if list(df.columns) != FEATURES + [TARGET]:
    problems.append("column order differs from FEATURES + [diagnosis]")
if df.isna().any().any():
    problems.append("dataset contains missing values")
if set(df[TARGET]) != set(CLASSES):
    problems.append(f"unexpected labels: {set(df[TARGET]) ^ set(CLASSES)}")

for f in FEATURES:
    low, high = (0, 1) if f in BINARY else RANGES[f]
    if df[f].min() < low or df[f].max() > high:
        problems.append(f"{f} outside [{low}, {high}]")

print("\nClass balance (%):")
print((df[TARGET].value_counts(normalize=True) * 100).round(1).to_string())

X, y = df[FEATURES], df[TARGET]

print("\nSingle-feature accuracy (depth-3 tree, 5-fold CV):")
for f in FEATURES:
    acc = cross_val_score(DecisionTreeClassifier(max_depth=3, random_state=0),
                          X[[f]], y, cv=5).mean()
    print(f"  {f:<20}{acc:.3f}")
    if acc > 0.80:
        problems.append(f"{f} alone predicts the label too well ({acc:.2f})")

rf = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1)
scores = cross_val_score(rf, X, y, cv=5)
print(f"\nRandom Forest 5-fold accuracy: {scores.mean():.3f} (+/- {scores.std():.3f})")
if not 0.85 <= scores.mean() <= 0.97:
    problems.append(f"RF accuracy {scores.mean():.3f} outside 0.85-0.97")

print("\nRESULT:", "PASS" if not problems else "FAIL")
for p in problems:
    print("  -", p)
sys.exit(1 if problems else 0)
