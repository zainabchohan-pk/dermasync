"""Stage 5 - Run the full pipeline on real photos and report what it measures.

Run:  .venv\\Scripts\\python.exe evaluate_photos.py ["My Photos"]

For every image in the folder (default "My Photos") and every lighting mode it prints
raw values, 0-100 scores, quality issues and the diagnosis (with neutral questionnaire
answers), and saves annotated images to outputs/my_photos/.
It also runs robustness checks on each photo:
  - mirrored photo (selfie cameras flip images) gives nearly the same scores
  - small head tilt (8 degrees) gives nearly the same scores
  - JPEG re-compression gives nearly the same scores
  - two faces side by side trigger the "more than one face" warning
"""
import sys
from pathlib import Path

import cv2
import numpy as np

import diagnosis as dx
import vision_utils as vu

ROOT = Path(__file__).parent
OUT = ROOT / "outputs" / "my_photos"
NEUTRAL_FORM = {"sleep_hours": 7, "water_glasses": 8, "stress_level": 4,
                "water_source": 0, "smog_exposure": 0, "uses_formula_cream": 0}
TOLERANCE = 8   # max mean score change (0-100) allowed for robustness variants


def load(path: Path):
    data = np.fromfile(str(path), np.uint8)          # works with spaces / non-ASCII paths
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return img


def rotate(img, deg):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REFLECT)


def jpeg(img, q=60):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def mean_change(a, b):
    return float(np.mean([abs(a.features[k] - b.features[k]) for k in dx.VISUAL_KEYS]))


def main() -> int:
    folder = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "My Photos")
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not paths:
        print(f"No photos found in {folder}")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    bundle = dx.load_model()
    checks = []

    for path in paths:
        img = load(path)
        print(f"\n=== {path.name}  ({img.shape[1]}x{img.shape[0]})")
        for mode in ("white_paper", "gray_world", "none"):
            r = vu.analyze_image(img, calibration=mode)
            line = f"  {mode:<12} used={r.calibration:<11} ok={r.ok!s:<5} {r.elapsed_ms:5.0f} ms"
            if r.features and None not in r.features.values():
                x = dx.build_features(r.features, NEUTRAL_FORM, bundle)
                top, p = dx.predict(bundle, x)[0]
                line += f"  scores={r.features}  -> {top} ({p:.0%})"
            print(line)
            if r.raw:
                print(f"  {'':<12} raw={ {k: round(v, 2) for k, v in r.raw.items()} } gains={r.gains}")
                print(f"  {'':<12} coverage={r.coverage} glasses_score={r.glasses_score}")
            for i in r.issues:
                print(f"  {'':<12} {i['level'].upper()}: {i['message']}")
            if r.annotated is not None:
                cv2.imwrite(str(OUT / f"{path.stem}_{mode}.jpg"), r.annotated)

        base = vu.analyze_image(img, calibration="gray_world")
        if not base.ok:
            print("  (robustness checks skipped: base analysis failed)")
            continue
        for desc, variant in (("mirrored", cv2.flip(img, 1)), ("tilted 8 deg", rotate(img, 8)),
                              ("JPEG q=60", jpeg(img))):
            r = vu.analyze_image(variant, calibration="gray_world")
            d = mean_change(base, r) if r.ok else float("inf")
            ok = d <= TOLERANCE
            checks.append(ok)
            print(f"  [{'PASS' if ok else 'FAIL'}] {desc}: mean score change {d:.1f} (limit {TOLERANCE})")

        h = img.shape[0]
        other = cv2.resize(img, (int(img.shape[1] * h / img.shape[0]), h))
        two = vu.analyze_image(np.hstack([img, cv2.flip(other, 1)]), calibration="gray_world")
        ok = any("More than one face" in w for w in two.warnings)
        checks.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] two faces in one photo -> warning")

    print(f"\nAnnotated images saved to {OUT}")
    print("RESULT:", "PASS" if all(checks) else f"FAIL ({checks.count(False)} failed)")
    return 0 if all(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
