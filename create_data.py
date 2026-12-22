"""Stage 1 - Generate the synthetic DermaSync training dataset.

Run:  .venv\\Scripts\\python.exe create_data.py

Writes skin_diagnostic_dataset.csv with 10,500 rows (1,750 per class, 6 classes),
12 input features and 1 target column ("diagnosis").

Version 2 adds the photo "spot_score" (red spots / pimples, 0-100) and the class
"Acne Breakouts" (spots across the forehead and cheeks, not tied to stress). Before this,
acne away from the jawline had no class of its own and was predicted as Healthy Skin.

How the data is made realistic enough to be a fair ML task:
  * Each class has its own mean/spread per feature, but the spreads overlap,
    so no single feature identifies a class on its own.
  * Binary risk factors (hard water, smog, formula cream) are probabilities,
    not rules. Example: 15% of barrier-damage cases use filtered water.
  * A per-person "skin baseline" offset shifts the five colour/texture scores together
    (skin tone / camera differences); the spot score is a count-like measure and is not shifted.
  * 3% of labels are flipped to a random other class (real-world label noise).
"""
import numpy as np
import pandas as pd

SEED = 42
ROWS_PER_CLASS = 1750          # 6 classes x 1750 = 10,500 rows
LABEL_NOISE = 0.03
OUTPUT_CSV = "skin_diagnostic_dataset.csv"

# Column order is fixed: the model and the app both rely on it.
VISUAL_FEATURES = ["forehead_redness", "cheek_redness", "jawline_redness",
                   "undereye_darkness", "skin_roughness", "spot_score"]
LIFESTYLE_FEATURES = ["sleep_hours", "water_glasses", "stress_level",
                      "water_source", "smog_exposure", "uses_formula_cream"]
FEATURES = VISUAL_FEATURES + LIFESTYLE_FEATURES
TARGET = "diagnosis"

HEALTHY = "Healthy Skin"
HORMONAL = "Hormonal / Stress Jawline Acne"
BARRIER = "Hard-Water & Smog Barrier Damage"
STEROID = "Steroid / Formula Cream Erythema"
SLEEP = "Dehydration & Sleep-Deprived Pigmentation"
ACNE = "Acne Breakouts (Clogged Pores)"
CLASSES = [HEALTHY, HORMONAL, BARRIER, STEROID, SLEEP, ACNE]

# Continuous features: (mean, standard deviation)
# Binary features: probability of value 1
PROFILES = {
    HEALTHY: {
        "forehead_redness": (26, 10), "cheek_redness": (27, 10), "jawline_redness": (26, 10),
        "undereye_darkness": (30, 11), "skin_roughness": (30, 11), "spot_score": (12, 9),
        "sleep_hours": (7.6, 1.0), "water_glasses": (8.0, 2.0), "stress_level": (3.5, 1.6),
        "water_source": 0.35, "smog_exposure": 0.40, "uses_formula_cream": 0.03,
    },
    HORMONAL: {
        "forehead_redness": (42, 13), "cheek_redness": (44, 13), "jawline_redness": (74, 12),
        "undereye_darkness": (46, 13), "skin_roughness": (60, 13), "spot_score": (62, 15),
        "sleep_hours": (6.0, 1.3), "water_glasses": (6.0, 2.2), "stress_level": (7.6, 1.6),
        "water_source": 0.45, "smog_exposure": 0.50, "uses_formula_cream": 0.08,
    },
    BARRIER: {
        "forehead_redness": (58, 13), "cheek_redness": (70, 12), "jawline_redness": (46, 13),
        "undereye_darkness": (42, 12), "skin_roughness": (72, 12), "spot_score": (24, 12),
        "sleep_hours": (6.8, 1.2), "water_glasses": (6.0, 2.2), "stress_level": (5.0, 1.9),
        "water_source": 0.85, "smog_exposure": 0.80, "uses_formula_cream": 0.07,
    },
    STEROID: {
        "forehead_redness": (70, 12), "cheek_redness": (79, 10), "jawline_redness": (62, 13),
        "undereye_darkness": (48, 13), "skin_roughness": (57, 13), "spot_score": (38, 15),
        "sleep_hours": (6.6, 1.3), "water_glasses": (6.5, 2.2), "stress_level": (5.5, 1.9),
        "water_source": 0.50, "smog_exposure": 0.50, "uses_formula_cream": 0.85,
    },
    SLEEP: {
        "forehead_redness": (33, 12), "cheek_redness": (33, 12), "jawline_redness": (34, 12),
        "undereye_darkness": (75, 11), "skin_roughness": (55, 13), "spot_score": (16, 10),
        "sleep_hours": (4.6, 1.0), "water_glasses": (3.8, 1.6), "stress_level": (6.8, 1.8),
        "water_source": 0.40, "smog_exposure": 0.45, "uses_formula_cream": 0.04,
    },
    # Spots spread over forehead and cheeks (not concentrated on the jaw), normal stress.
    ACNE: {
        "forehead_redness": (52, 13), "cheek_redness": (55, 13), "jawline_redness": (50, 13),
        "undereye_darkness": (35, 12), "skin_roughness": (62, 13), "spot_score": (74, 13),
        "sleep_hours": (6.7, 1.2), "water_glasses": (6.5, 2.1), "stress_level": (5.2, 1.9),
        "water_source": 0.45, "smog_exposure": 0.55, "uses_formula_cream": 0.08,
    },
}

RANGES = {f: (0, 100) for f in VISUAL_FEATURES}
RANGES.update({"sleep_hours": (3, 10), "water_glasses": (1, 12), "stress_level": (1, 10)})
BINARY = {"water_source", "smog_exposure", "uses_formula_cream"}


def make_class(label: str, n: int, rng: np.random.Generator) -> pd.DataFrame:
    profile = PROFILES[label]
    baseline = rng.normal(0, 5, n)  # shared per-person shift for visual scores
    data = {}
    for feature in FEATURES:
        if feature in BINARY:
            data[feature] = (rng.random(n) < profile[feature]).astype(int)
            continue
        mean, sd = profile[feature]
        values = rng.normal(mean, sd, n)
        if feature in VISUAL_FEATURES and feature != "spot_score":
            values = values + baseline
        low, high = RANGES[feature]
        data[feature] = np.clip(np.rint(values), low, high).astype(int)
    df = pd.DataFrame(data, columns=FEATURES)
    df[TARGET] = label
    return df


def add_label_noise(df: pd.DataFrame, rate: float, rng: np.random.Generator) -> pd.DataFrame:
    flip = rng.random(len(df)) < rate
    for i in np.flatnonzero(flip):
        others = [c for c in CLASSES if c != df.at[i, TARGET]]
        df.at[i, TARGET] = rng.choice(others)
    return df


def main() -> None:
    rng = np.random.default_rng(SEED)
    df = pd.concat([make_class(c, ROWS_PER_CLASS, rng) for c in CLASSES], ignore_index=True)
    df = add_label_noise(df, LABEL_NOISE, rng)
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    df.to_csv(OUTPUT_CSV, index=False)

    print(f"Saved {OUTPUT_CSV}: {len(df)} rows x {df.shape[1]} columns")
    print("\nClass counts:")
    print(df[TARGET].value_counts().to_string())
    print("\nPer-class means:")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(df.groupby(TARGET)[FEATURES].mean().round(1).T.to_string())


if __name__ == "__main__":
    main()
