"""Stage 4 - Model inference and root-cause explanation (no Streamlit code here).

Used by app.py. Kept separate so it can be tested on its own.

    bundle = load_model()
    x = build_features(visual_scores, form_answers, bundle)
    ranked = predict(bundle, x)                       # [(diagnosis, probability), ...]
    looks = visual_opinion(load_visual_model(), x.iloc[0].to_dict())   # real-photo model
    report = explain(ranked, x.iloc[0].to_dict(), looks)   # text, factors, advice, flags

Two models work together:
  * the main model (synthetic data, 12 features) explains the likely ROOT CAUSE;
  * the real-photo model (DermNet photos, photo scores only) says which skin PATTERN
    the photo looks like. It is a second opinion and feeds the spot safety rule.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "skin_model.pkl"
VISUAL_MODEL_PATH = ROOT / "models" / "visual_model.pkl"
DATA_PATH = ROOT / "skin_diagnostic_dataset.csv"

VISUAL_KEYS = ["forehead_redness", "cheek_redness", "jawline_redness",
               "undereye_darkness", "skin_roughness", "spot_score"]
FORM_KEYS = ["sleep_hours", "water_glasses", "stress_level",
             "water_source", "smog_exposure", "uses_formula_cream"]

HEALTHY = "Healthy Skin"
HORMONAL = "Hormonal / Stress Jawline Acne"
BARRIER = "Hard-Water & Smog Barrier Damage"
STEROID = "Steroid / Formula Cream Erythema"
SLEEP = "Dehydration & Sleep-Deprived Pigmentation"
ACNE = "Acne Breakouts (Clogged Pores)"

HIGH_CONFIDENCE, MODERATE_CONFIDENCE = 0.70, 0.45
# Spot safety rule: never call skin healthy when clear spots are measured.
SPOT_OVERRIDE = 60            # spot score at or above this -> not "Healthy Skin"
SPOT_SUPPORTED = 45           # lower spot score is enough if the real-photo model says Acne
VISUAL_ACNE_CONFIDENT = 0.60

FEATURE_LABELS = {
    "forehead_redness": "Forehead redness",
    "cheek_redness": "Cheek redness",
    "jawline_redness": "Jawline / chin redness",
    "undereye_darkness": "Under-eye darkness",
    "skin_roughness": "Skin roughness",
    "spot_score": "Red spots / pimples",
    "sleep_hours": "Sleep (hours/night)",
    "water_glasses": "Water (glasses/day)",
    "stress_level": "Stress (1-10)",
    "water_source": "Hard tap / borewell water",
    "smog_exposure": "High smog exposure",
    "uses_formula_cream": "Uses formula / whitening cream",
}

# Rules that describe *why* a diagnosis fits. Each: (feature, test, message template).
FACTORS = {
    HORMONAL: [
        ("jawline_redness", lambda v: v >= 60, "Jawline / chin redness is high ({v}/100). Breakouts in this zone follow a hormonal pattern."),
        ("stress_level", lambda v: v >= 7, "Stress level is high ({v}/10). Stress hormones (cortisol) increase oil production."),
        ("sleep_hours", lambda v: v <= 6, "Short sleep ({v} h) raises stress hormones."),
        ("spot_score", lambda v: v >= 55, "Many red spots were found ({v}/100)."),
    ],
    ACNE: [
        ("spot_score", lambda v: v >= 55, "Many red spots / pimples were found on your skin ({v}/100)."),
        ("forehead_redness", lambda v: v >= 45, "The forehead is affected too ({v}/100), so the spots are spread out, not only on the jaw."),
        ("skin_roughness", lambda v: v >= 55, "The skin surface is bumpy ({v}/100), typical of clogged pores."),
        ("stress_level", lambda v: v <= 6, "Your stress level is moderate ({v}/10), so this does not look stress-driven."),
    ],
    BARRIER: [
        ("cheek_redness", lambda v: v >= 60, "Cheek redness is high ({v}/100), a typical sign of an irritated skin barrier."),
        ("skin_roughness", lambda v: v >= 60, "Skin texture is rough ({v}/100), suggesting dryness or flaking."),
        ("water_source", lambda v: v == 1, "You wash with hard tap / borewell water. Its minerals strip the skin's natural oils."),
        ("smog_exposure", lambda v: v == 1, "High smog exposure. Air pollutants damage the outer skin layer."),
    ],
    STEROID: [
        ("uses_formula_cream", lambda v: v == 1, "You use a formula / whitening cream. Many unregulated creams contain hidden steroids."),
        ("cheek_redness", lambda v: v >= 65, "Cheek redness is very high ({v}/100)."),
        ("forehead_redness", lambda v: v >= 60, "Redness also covers the forehead ({v}/100): widespread redness rather than spots."),
    ],
    SLEEP: [
        ("undereye_darkness", lambda v: v >= 60, "Under-eye darkness is high ({v}/100)."),
        ("sleep_hours", lambda v: v <= 5, "Very short sleep ({v} h per night)."),
        ("water_glasses", lambda v: v <= 4, "Low water intake ({v} glasses per day)."),
    ],
    HEALTHY: [
        ("cheek_redness", lambda v: v < 45, "Cheek redness is low ({v}/100)."),
        ("jawline_redness", lambda v: v < 45, "Jawline redness is low ({v}/100)."),
        ("undereye_darkness", lambda v: v < 45, "Under-eye darkness is low ({v}/100)."),
        ("skin_roughness", lambda v: v < 45, "Skin texture is smooth ({v}/100)."),
        ("spot_score", lambda v: v < 45, "Few or no red spots were found ({v}/100)."),
    ],
}

ROOT_CAUSE = {
    HEALTHY: "No strong signs of a skin problem were found. The measured skin scores and your "
             "lifestyle answers both look like the healthy profile.",
    HORMONAL: "Redness concentrated on the jawline and chin, together with stress and short sleep, "
              "points to a hormonal / stress-related acne pattern rather than a hygiene problem.",
    BARRIER: "Cheek redness and rough texture, combined with hard water and smog, suggest that the "
             "skin's protective barrier is damaged. Minerals and pollutants strip its natural oils, "
             "leaving it red, dry and easily irritated.",
    STEROID: "Widespread redness in someone using a formula / whitening cream is a typical sign of "
             "topical-steroid damage (steroid-induced erythema). Unregulated creams often contain "
             "strong steroids that are not listed on the label.",
    SLEEP: "Dark under-eyes together with short sleep and low water intake point to pigmentation "
           "caused by sleep deprivation and dehydration.",
    ACNE: "Red spots spread over the face, with a bumpy skin surface, point to common acne: pores "
          "blocked by oil and dead skin become inflamed. It is not mainly linked to stress here, "
          "and oily skin, sweat, heavy products and pollution can all make it worse.",
}

ADVICE = {
    HEALTHY: ["Keep a simple routine: gentle cleanser, moisturiser and daily sunscreen.",
              "Keep up good sleep and water intake."],
    HORMONAL: ["Use a gentle, non-comedogenic cleanser twice a day and do not pick or squeeze spots.",
               "Work on stress and sleep (7-9 hours); both affect hormonal breakouts.",
               "If breakouts are painful or last for months, see a dermatologist."],
    BARRIER: ["Wash your face with lukewarm filtered or boiled-and-cooled water, or fit a shower filter.",
              "Use a fragrance-free moisturiser and avoid harsh scrubs until the redness settles.",
              "Cleanse after being outdoors on smoggy days and use sunscreen."],
    STEROID: ["See a dermatologist. Stopping a steroid cream suddenly can cause a flare, so stop it "
              "under medical guidance.",
              "Avoid creams without a full ingredient list or a registered manufacturer.",
              "Use only a plain, fragrance-free moisturiser and sunscreen meanwhile."],
    SLEEP: ["Aim for 7-9 hours of sleep and about 8 glasses of water a day.",
            "Use sunscreen around the eyes; sun exposure deepens pigmentation.",
            "If the darkness does not improve with rest, ask a dermatologist about other causes."],
    ACNE: ["Wash your face twice a day with a gentle cleanser; do not scrub, pick or squeeze spots.",
           "Choose oil-free, 'non-comedogenic' moisturiser, sunscreen and makeup.",
           "Wash pillowcases often and clean your phone screen; wash your face after sweating.",
           "If spots are painful, leave scars or last more than a few months, see a dermatologist."],
}


# Plain-language result card: (emoji, simple name, one-line meaning)
FRIENDLY = {
    HEALTHY: ("😊", "Healthy skin", "Your skin looks healthy. Keep doing what you are doing!"),
    HORMONAL: ("😣", "Stress breakouts on the jaw",
               "Spots and redness on the jaw and chin, often linked to stress and hormones."),
    BARRIER: ("🌫️", "Dry, irritated skin",
              "Your skin's protective layer looks weakened, often from hard water and smog."),
    STEROID: ("⚠️", "Possible reaction to a skin cream",
              "Strong redness that is often caused by whitening or formula creams with hidden steroids."),
    SLEEP: ("😴", "Tired-looking under-eyes",
            "Dark under-eyes, often from too little sleep and too little water."),
    ACNE: ("🔴", "Acne breakouts",
           "Red spots and pimples from blocked pores, spread across the face."),
}
VISUAL_FRIENDLY = {"Acne": "acne (spots and pimples)", "Eczema": "eczema (dry, irritated patches)",
                   "Rosacea": "rosacea (widespread redness)"}

# Photo problems that make the measurements clearly less reliable.
MAJOR_PHOTO_ISSUES = {"dark", "bright", "glare", "blur", "turned", "glasses", "small_face",
                      "covered_forehead", "covered_jawline", "paper_overexposed", "partial_face"}
CERTAINTY_LABELS = {"high": ("🟢", "Very sure"), "moderate": ("🟡", "Fairly sure"),
                    "low": ("🔴", "Not sure")}


def overall_certainty(probability: float, issue_codes: list[str]) -> dict:
    """Combine the model's confidence with photo quality into one simple rating.

    The model only knows the numbers it is given. If the photo had a problem that
    distorts those numbers (glasses, blur, dark light...), the rating is lowered one step.
    """
    level = confidence_level(probability)
    photo_problems = sorted(set(issue_codes) & MAJOR_PHOTO_ISSUES)
    if photo_problems:
        level = {"high": "moderate", "moderate": "low", "low": "low"}[level]
    icon, label = CERTAINTY_LABELS[level]
    return {"level": level, "icon": icon, "label": label, "photo_problems": photo_problems}


def load_model(path: Path = MODEL_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run train_model.py first")
    return joblib.load(path)


def load_reference(path: Path = DATA_PATH) -> pd.DataFrame | None:
    """Average feature values per diagnosis from the training data (for comparison tables)."""
    if not path.exists():
        return None
    df = pd.read_csv(path)
    return df.groupby("diagnosis")[VISUAL_KEYS + FORM_KEYS].mean().round(1)


def load_visual_model(path: Path = VISUAL_MODEL_PATH) -> dict | None:
    """The real-photo model (train_visual_model.py), or None if it has not been trained."""
    return joblib.load(path) if path.exists() else None


def visual_opinion(vmodel: dict | None, features: dict) -> list[tuple[str, float]] | None:
    """Which skin pattern the photo scores look like, according to the real-photo model."""
    if vmodel is None or any(features.get(f) is None for f in vmodel["features"]):
        return None
    x = pd.DataFrame([[features[f] for f in vmodel["features"]]], columns=vmodel["features"])
    proba = vmodel["pipeline"].predict_proba(x)[0]
    return sorted(zip(vmodel["classes"], proba.tolist()), key=lambda t: -t[1])


def build_features(visual: dict, form: dict, bundle: dict) -> pd.DataFrame:
    """Fuse the 6 photo scores and 6 form answers into one row, in the model's column order."""
    values = {**visual, **form}
    missing = [f for f in bundle["features"] if values.get(f) is None]
    if missing:
        raise ValueError(f"missing inputs: {missing}")
    return pd.DataFrame([[values[f] for f in bundle["features"]]], columns=bundle["features"])


def predict(bundle: dict, x: pd.DataFrame) -> list[tuple[str, float]]:
    proba = bundle["pipeline"].predict_proba(x)[0]
    return sorted(zip(bundle["classes"], proba.tolist()), key=lambda t: -t[1])


def confidence_level(p: float) -> str:
    if p >= HIGH_CONFIDENCE:
        return "high"
    return "moderate" if p >= MODERATE_CONFIDENCE else "low"


def spot_rule(ranked: list[tuple[str, float]], features: dict,
              looks: list[tuple[str, float]] | None = None) -> tuple[str, float] | None:
    """Safety rule B: if the model says Healthy but clear spots were measured, return the
    most likely spot condition (Acne Breakouts or Hormonal Acne) instead; else None.

    Clear spots = spot score >= SPOT_OVERRIDE, or >= SPOT_SUPPORTED when the real-photo
    model is at least VISUAL_ACNE_CONFIDENT that the photo looks like acne.
    """
    if ranked[0][0] != HEALTHY:
        return None
    spots = features.get("spot_score") or 0
    acne_look = dict(looks or []).get("Acne", 0.0)
    if spots >= SPOT_OVERRIDE or (spots >= SPOT_SUPPORTED and acne_look >= VISUAL_ACNE_CONFIDENT):
        options = [(c, p) for c, p in ranked if c in (ACNE, HORMONAL)]
        return max(options, key=lambda t: t[1]) if options else None
    return None


def explain(ranked: list[tuple[str, float]], features: dict,
            looks: list[tuple[str, float]] | None = None) -> dict:
    """Turn the model output into a root-cause explanation, contributing factors and advice.

    `looks` is the optional real-photo model opinion (visual_opinion).
    """
    flags = []
    override = spot_rule(ranked, features, looks)
    if override:
        top, p = override
        flags.append(f"Red spots were found on your skin (spot score {_fmt(features['spot_score'])}/100), "
                     "so we do not call this healthy skin, even though your answers look healthy.")
    else:
        top, p = ranked[0]
    factors = [msg.format(v=_fmt(features[f])) for f, test, msg in FACTORS[top] if test(features[f])]
    # Steroid conflict check: redness + formula cream, even if the model chose another class.
    if features["uses_formula_cream"] == 1 and max(features["cheek_redness"],
                                                   features["forehead_redness"]) >= 60:
        flags.append("Possible steroid-cream reaction: you use a formula / whitening cream and "
                     "your skin shows strong redness. Please show the cream to a dermatologist.")
    if top == STEROID and features["uses_formula_cream"] == 0:
        flags.append("This redness pattern usually comes with formula-cream use, which you did "
                     "not report. Strong redness can also come from warm or sunset light, "
                     "sunburn, heat or rosacea. Retake the photo holding a white sheet of paper "
                     "to rule out lighting, and see a dermatologist if the redness is real.")
    level = confidence_level(p)
    others = [r for r in ranked if r[0] != top]
    if level == "low" and not override:
        flags.append(f"Low confidence: the result is close between '{top}' and "
                     f"'{others[0][0]}'. Retake the photo in better light or check your answers.")
    return {
        "diagnosis": top,
        "probability": p,
        "confidence": level,
        "runner_up": others[0],
        "spot_rule_applied": bool(override),
        "looks_like": looks[0] if looks else None,
        "root_cause": ROOT_CAUSE[top],
        "factors": factors or ["No single strong factor: the model combined several moderate signals."],
        "advice": ADVICE[top],
        "flags": flags,
    }


def _fmt(v):
    return int(v) if float(v).is_integer() else round(float(v), 1)
