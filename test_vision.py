"""Stage 3 - Verify the vision pipeline on synthetic variants of the sample portrait.

Run:  .venv\\Scripts\\python.exe test_vision.py

Creates test_images/synthetic/*.jpg (reusable in the app) and
outputs/vision/*_annotated.jpg, prints a score table, then checks that:
  1. the clean photo is analysed without errors and scores are in 0-100
  2. Gray-World removes most of a warm/cool lighting shift
  3. the white-paper reference removes a warm lighting shift
  4. artificially reddened skin raises the redness scores
  5. dark, blurry, small-face and no-face photos are flagged
  6. one analysis takes under 2 seconds on CPU
"""
import sys
from pathlib import Path

import cv2
import numpy as np

import vision_utils as vu

ROOT = Path(__file__).parent
SAMPLE = ROOT / "test_images" / "sample_portrait.jpg"
SYN_DIR = ROOT / "test_images" / "synthetic"
OUT_DIR = ROOT / "outputs" / "vision"
COLOR_FEATURES = ["forehead_redness", "cheek_redness", "jawline_redness"]


def cast(img, b, g, r):
    return vu.apply_gains(img, (b, g, r))


def add_paper(img):
    """Paste a white sheet onto the suit, as if the person holds it against the chest."""
    out = img.copy()
    h, w = out.shape[:2]
    x0, y0 = int(0.40 * w), int(0.80 * h)
    x1, y1 = x0 + int(0.20 * w), y0 + int(0.15 * h)
    out[y0:y1, x0:x1] = 215   # not clipped even under the warm cast (215 * 1.10 < 255)
    noise = np.random.default_rng(0).normal(0, 2, out[y0:y1, x0:x1].shape)
    out[y0:y1, x0:x1] = np.clip(out[y0:y1, x0:x1] + noise, 0, 255).astype(np.uint8)
    return out


def redden(img, amount=12):
    lm = vu.detect_faces(img)[0]
    face = vu._poly(img.shape, lm[vu.FACE_OVAL]) > 0
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.int16)
    lab[..., 1][face] += amount
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def make_variants(base):
    h, w = base.shape[:2]
    paper = add_paper(base)
    return {
        "original": base,
        "warm_light": cast(base, 0.70, 0.92, 1.10),
        "cool_light": cast(base, 1.15, 1.00, 0.82),
        "dark": cast(base, 0.30, 0.30, 0.30),
        "blurry": cv2.GaussianBlur(base, (0, 0), 4),
        "redder_skin": redden(base),
        "paper": paper,
        "paper_warm_light": cast(paper, 0.70, 0.92, 1.10),
        "small_face": cv2.resize(base, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA),
        "no_face": base[int(0.55 * h):, : int(0.25 * w)].copy(),
    }


def main() -> int:
    base = cv2.imread(str(SAMPLE))
    if base is None:
        print(f"Missing {SAMPLE} - run setup_check.py first")
        return 1
    SYN_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    vu.analyze_image(base)  # warm-up: loads the MediaPipe model
    variants = make_variants(base)
    runs = {}
    for name, img in variants.items():
        cv2.imwrite(str(SYN_DIR / f"{name}.jpg"), img)
        for mode in ("none", "gray_world", "white_paper"):
            r = vu.analyze_image(img, calibration=mode)
            runs[(name, mode)] = r
            if mode == "gray_world" or (mode == "white_paper" and name.startswith("paper")):
                if r.annotated is not None:
                    cv2.imwrite(str(OUT_DIR / f"{name}_{mode}_annotated.jpg"), r.annotated)

    feats = list(vu.analyze_image(base).features)
    header = f"{'variant':<17}{'calib':<12}{'used':<12}" + "".join(f"{f[:10]:>11}" for f in feats) + "   ms  issues"
    print(header)
    print("-" * len(header))
    for (name, mode), r in runs.items():
        vals = "".join(f"{str(r.features.get(f, '-')):>11}" for f in feats)
        tags = "; ".join(f"{i['level'][0].upper()}:{i['message'][:38]}" for i in r.issues)
        print(f"{name:<17}{mode:<12}{r.calibration:<12}{vals}{r.elapsed_ms:>6.0f}  {tags}")

    o = runs[("original", "gray_world")]
    for key in [("original", "none"), ("original", "gray_world"), ("warm_light", "gray_world"),
                ("paper", "white_paper"), ("paper_warm_light", "white_paper")]:
        r = runs[key]
        print(f"raw {key[0]}/{key[1]}: gains={r.gains} "
              + str({k: round(v, 2) for k, v in r.raw.items()}))

    low, high = vu.CALIBRATION["redness"]

    def color_diff(a, b):
        """Mean absolute redness difference in 0-100 SCORE POINTS, computed from the raw
        values (not the clipped scores, so clipping at 0 or 100 can't hide errors)."""
        return float(np.mean([abs(a.raw[f] - b.raw[f]) for f in COLOR_FEATURES])) * 100 / (high - low)

    def corrected_well(corrected, uncorrected):
        """The correction must remove at least half of the lighting shift, or leave less than
        5 score points. (Stage 6: the redness ratio is already nearly unaffected by warm light,
        so a fixed 'remove 70%' rule no longer makes sense when there is little to remove.)"""
        return corrected <= 5.0 or corrected <= 0.5 * uncorrected

    checks = []

    def check(desc, cond, detail=""):
        checks.append(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {desc} {detail}")

    print("\nChecks")
    check("clean photo analysed without errors", o.ok and not o.errors)
    check("all features within 0-100", all(0 <= v <= 100 for v in o.features.values()))
    for light in ("warm_light", "cool_light"):
        raw_d = color_diff(runs[(light, "none")], runs[("original", "none")])
        gw_d = color_diff(runs[(light, "gray_world")], runs[("original", "gray_world")])
        check(f"Gray-World keeps redness stable under {light}", corrected_well(gw_d, raw_d),
              f"(shift {raw_d:.1f} points uncorrected -> {gw_d:.1f} corrected)")
    pw, po = runs[("paper_warm_light", "white_paper")], runs[("paper", "white_paper")]
    check("white paper detected (clean and warm)",
          pw.calibration == "white_paper" and po.calibration == "white_paper")
    if pw.calibration != "white_paper" or po.calibration != "white_paper":
        for name in ("paper", "paper_warm_light"):
            img = variants[name]
            s = vu.CALIB_SIDE / max(img.shape[:2])
            small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            lm = vu.detect_faces(img)[0] * s
            dbg = []
            found = vu.find_white_paper(small, vu._poly(small.shape, lm[vu.FACE_OVAL]), dbg)
            print(f"      {name}: found={found is not None}; candidates: {dbg or 'none over 1% of image'}")
    raw_d = color_diff(runs[("paper_warm_light", "none")], runs[("paper", "none")])
    check("white paper keeps redness stable under warm light",
          corrected_well(color_diff(pw, po), raw_d),
          f"(shift {raw_d:.1f} points uncorrected -> {color_diff(pw, po):.1f} corrected)")
    nr = runs[("original", "white_paper")]
    check("no false paper detection on clean photo", nr.calibration == "gray_world")
    rd, og = runs[("redder_skin", "gray_world")], o
    check("reddened skin raises cheek redness by >= 10",
          rd.features["cheek_redness"] - og.features["cheek_redness"] >= 10,
          f"({og.features['cheek_redness']} -> {rd.features['cheek_redness']})")
    check("dark photo flagged", bool(runs[("dark", "gray_world")].issues))
    check("blurry photo flagged", any("blurry" in w for w in runs[("blurry", "gray_world")].warnings))
    check("small face flagged", any("small" in m["message"] for m in runs[("small_face", "gray_world")].issues))
    nf = runs[("no_face", "gray_world")]
    check("no-face photo rejected", not nf.ok and any("No face" in e for e in nf.errors))
    slowest = max(r.elapsed_ms for r in runs.values())
    check("every analysis under 2 s", slowest < 2000, f"(slowest {slowest:.0f} ms)")

    print(f"\nAnnotated images: {OUT_DIR}")
    print(f"Synthetic test photos: {SYN_DIR}")
    print("RESULT:", "PASS" if all(checks) else f"FAIL ({checks.count(False)} failed)")
    return 0 if all(checks) else 1


class _Tee:
    """Print to the console and to outputs/vision/report.txt at the same time."""

    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, "w", encoding="utf-8")
        self.console = sys.stdout

    def write(self, text):
        self.console.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.console.flush()
        self.file.flush()


if __name__ == "__main__":
    sys.stdout = _Tee(OUT_DIR / "report.txt")
    sys.exit(main())
