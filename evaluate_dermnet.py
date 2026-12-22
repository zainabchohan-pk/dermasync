"""H - Evaluate the full system on the labelled DermNet photos, before vs after Stage 6.

Run:  .venv\\Scripts\\python.exe evaluate_dermnet.py
      (after extract_dermnet_features.py, calibrate_scores.py, train_model.py,
       train_visual_model.py)

Question answered: "Does the app still call acne / rosacea / eczema photos Healthy Skin?"
Every usable photo goes through the full decision: calibrated photo scores + DEFAULT
questionnaire answers -> main model -> real-photo model -> spot safety rule.
Default answers are deliberately neutral (sleep 7, water 8, stress 4, filtered water,
clean air, no cream), so the photo has to do the work.

BEFORE numbers were measured on 2026-12-22 with the pre-Stage-6 pipeline
(outputs/data_probe_before.out: no spot detector, absolute-a* redness, no detection retry).

Outputs: reports/dermnet_evaluation.md, reports/dermnet_evaluation.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import diagnosis as dx
import vision_utils as vu

ROOT = Path(__file__).parent
FEATURES_CSV = ROOT / "data" / "dermnet_features.csv"
REPORTS = ROOT / "reports"
IN_SCOPE = ["Acne", "Eczema", "Rosacea"]
DEFAULT_FORM = {"sleep_hours": 7, "water_glasses": 8, "stress_level": 4,
                "water_source": 0, "smog_exposure": 0, "uses_formula_cream": 0}
KINDS = {"forehead_redness": "redness", "cheek_redness": "redness", "jawline_redness": "redness",
         "undereye_darkness": "darkness", "skin_roughness": "roughness", "spot_score": "spots"}
BEFORE = {  # usable photos and how many were called Healthy Skin (all splits, default answers)
    "Acne": {"images": 125, "usable": 12, "healthy": 11},
    "Eczema": {"images": 125, "usable": 30, "healthy": 21},
    "Rosacea": {"images": 125, "usable": 64, "healthy": 46},
}
ACNE_CLASSES = {dx.ACNE, dx.HORMONAL}


def decide(row, bundle, vmodel) -> dict:
    visual = {k: vu.to_score(row[f"raw_{k}"], KINDS[k]) for k in dx.VISUAL_KEYS}
    x = dx.build_features(visual, DEFAULT_FORM, bundle)
    feats = x.iloc[0].to_dict()
    ranked = dx.predict(bundle, x)
    looks = dx.visual_opinion(vmodel, feats)
    rep = dx.explain(ranked, feats, looks)
    return {**visual, "model_top": ranked[0][0], "final": rep["diagnosis"],
            "rule": rep["spot_rule_applied"], "looks": looks[0][0] if looks else None}


def main() -> int:
    df = pd.read_csv(FEATURES_CSV, dtype={"dhash": str})
    bundle, vmodel = dx.load_model(), dx.load_visual_model()
    usable = df[df["ok"]].copy()
    decisions = pd.DataFrame([decide(r, bundle, vmodel) for _, r in usable.iterrows()], index=usable.index)
    usable = usable.join(decisions)

    rows, out = [], {"before": BEFORE, "after": {}, "healthy_refs": [], "test_split": {}}
    for label in IN_SCOPE:
        allc = df[df["label"] == label]
        u = usable[usable["label"] == label]
        healthy = int((u["final"] == dx.HEALTHY).sum())
        acne_like = int(u["final"].isin(ACNE_CLASSES).sum())
        b = BEFORE[label]
        after = {"images": int(len(allc)), "usable": int(len(u)), "healthy": healthy,
                 "acne_like": acne_like, "rule_applied": int(u["rule"].sum()),
                 "median_spot_score": float(u["spot_score"].median()),
                 "median_cheek_redness": float(u["cheek_redness"].median()),
                 "final_counts": u["final"].value_counts().to_dict()}
        out["after"][label] = after
        t = u[u["split"] == "testing"]
        out["test_split"][label] = {"usable": int(len(t)),
                                    "healthy": int((t["final"] == dx.HEALTHY).sum()),
                                    "acne_like": int(t["final"].isin(ACNE_CLASSES).sum())}
        rows.append((label, b, after))

    refs = usable[usable["split"] == "healthy_ref"]
    for _, r in refs.iterrows():
        out["healthy_refs"].append({"file": Path(r["file"]).name, "final": r["final"],
                                    "spot_score": int(r["spot_score"]), "cheek_redness": int(r["cheek_redness"])})

    lines = ["# DermNet evaluation (Stage 6)", "",
             "All usable DermNet photos (a face was found), with neutral questionnaire answers, "
             "so only the photo drives the result. Source: DermNet (© DermNet), used for internal "
             "academic evaluation only.", "",
             "## Is a skin condition still called \"Healthy Skin\"?", "",
             "| Class | Usable photos before → after | Called Healthy before | Called Healthy after |",
             "|---|---|---|---|"]
    for label, b, a in rows:
        lines.append(f"| {label} | {b['usable']} → {a['usable']} (of {a['images']}) | "
                     f"{b['healthy']}/{b['usable']} ({b['healthy'] / b['usable']:.0%}) | "
                     f"{a['healthy']}/{a['usable']} ({a['healthy'] / max(a['usable'], 1):.0%}) |")
    a = out["after"]["Acne"]
    lines += ["", f"Acne photos now labelled as an acne condition (Acne Breakouts or Hormonal Acne): "
              f"**{a['acne_like']}/{a['usable']} ({a['acne_like'] / max(a['usable'], 1):.0%})**; "
              f"spot safety rule used on {a['rule_applied']} of them.", "",
              "## Test split only (photos never used for calibration or the real-photo model)", "",
              "| Class | Usable | Called Healthy | Acne-like result |", "|---|---|---|---|"]
    for label, t in out["test_split"].items():
        lines.append(f"| {label} | {t['usable']} | {t['healthy']} | {t['acne_like']} |")
    lines += ["", "## Healthy reference faces (should stay Healthy)", "",
              "| Photo | Result | Spot score | Cheek redness |", "|---|---|---|---|"]
    for h in out["healthy_refs"]:
        lines.append(f"| {h['file']} | {h['final']} | {h['spot_score']} | {h['cheek_redness']} |")

    vm = json.loads((REPORTS / "visual_model_metrics.json").read_text()) if (REPORTS / "visual_model_metrics.json").exists() else None
    if vm:
        rf = vm["models"]["Random Forest"]
        lines += ["", "## Real-photo model (Acne / Eczema / Rosacea from photo scores)", "",
                  f"- Test split: accuracy {rf['test_accuracy']:.1%}, balanced accuracy "
                  f"{rf['test_balanced_accuracy']:.1%}, macro F1 {rf['test_macro_f1']:.3f} "
                  f"(guessing: 33% balanced accuracy).",
                  f"- 5-fold CV on all usable photos: balanced accuracy "
                  f"{vm['random_forest_cv_balanced_accuracy']['mean']:.1%} ± "
                  f"{vm['random_forest_cv_balanced_accuracy']['std']:.1%}.",
                  f"- Near-duplicate images removed: {vm['duplicates_removed']}.",
                  "- Figure: `reports/visual_model_confusion.png`."]
    lines += ["", "## Calibration used", ""]
    cal = json.loads(vu.CALIBRATION_FILE.read_text()) if vu.CALIBRATION_FILE.exists() else {"ranges": {}}
    for kind, info in cal["ranges"].items():
        how = (f"fitted: healthy {info['healthy_median']} → 27, {info['condition']} "
               f"{info['condition_median']} → 75" if info.get("fitted") else "default (not fitted)")
        lines.append(f"- **{kind}**: range {info['range']} ({how})")

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "dermnet_evaluation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (REPORTS / "dermnet_evaluation.json").write_text(json.dumps(out, indent=2, default=str))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
