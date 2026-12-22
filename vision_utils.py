"""Stage 3 - DermaSync computer-vision pipeline (CPU only, no deep-learning classifier).

Main entry point:
    result = analyze_image(bgr_image, calibration="gray_world")

Pipeline
  1. Resize very large photos, detect the face with MediaPipe FaceLandmarker (478 points).
  2. Lighting calibration (estimated on a small copy of the whole photo):
       "white_paper" - find a white sheet in the frame and use it as the neutral reference
                       (falls back to Gray-World if no sheet is found)
       "gray_world"  - assume the background (not the face) averages to grey
       "none"        - no correction
  3. Crop around the face and rescale it so the face is FACE_WIDTH_PX wide
     (texture scores become comparable between photos of different sizes).
  4. Build 5 zone masks: forehead, right cheek, left cheek, jawline/chin, under-eyes.
     (left/right = the person's own left/right)
  5. Measure each zone in CIE Lab colour space:
       redness   = red share of the skin's warmth, a*/(|a*|+|b*|) (skin-tone robust)
       spots     = % of skin covered by small spots redder than the skin around them
       roughness = contrast of fine detail (image minus its blurred copy)
       darkness  = how much darker the under-eyes are than the cheeks (% of cheek brightness)
  6. Map raw values onto the 0-100 scale used by the training data (CALIBRATION table).

The result contains the 5 model features, per-zone details, quality warnings,
and an annotated image for the dashboard.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions

MODEL_PATH = Path(__file__).parent / "models" / "face_landmarker.task"
MAX_SIDE = 1280        # larger photos are shrunk first (speed)
CALIB_SIDE = 640       # lighting is estimated on a copy of this size (speed)
FACE_WIDTH_PX = 400    # the face crop is rescaled to this face width before measuring
CROP_MARGIN = 0.25     # extra space around the face in the crop (fraction of face size)

# ---------------------------------------------------------------------------
# MediaPipe landmark indices (same numbering as the 468-point Face Mesh)
# ---------------------------------------------------------------------------
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
             400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21,
             54, 103, 67, 109]
RIGHT_EYE = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
LEFT_EYE = [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249]
RIGHT_BROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
LEFT_BROW = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39,
        40, 185]
RIGHT_LOWER_LID = [33, 7, 163, 144, 145, 153, 154, 155, 133]
LEFT_LOWER_LID = [263, 249, 390, 373, 374, 380, 381, 382, 362]
FOREHEAD_TOP = [103, 67, 109, 10, 338, 297, 332]
FOREHEAD_BOTTOM = [334, 296, 336, 9, 107, 66, 105]
JAW_ARC = [172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397]
TOP, CHIN, NOSE_TIP, NOSE_BRIDGE = 10, 152, 1, 168
RIGHT_EDGE, LEFT_EDGE = 234, 454          # face sides at cheek level
RIGHT_EYE_OUT, RIGHT_EYE_IN = 33, 133
LEFT_EYE_OUT, LEFT_EYE_IN = 263, 362
RIGHT_MOUTH, LEFT_MOUTH = 61, 291

ZONES = ["forehead", "right_cheek", "left_cheek", "jawline", "under_eyes"]
ZONE_COLORS = {  # BGR
    "forehead": (255, 170, 0), "right_cheek": (0, 140, 255), "left_cheek": (0, 140, 255),
    "jawline": (200, 0, 200), "under_eyes": (0, 220, 0),
}

# ---------------------------------------------------------------------------
# Raw value -> 0-100 score. score = 100 * (raw - low) / (high - low), clipped.
# Anchored on a small number of photos (1 studio portrait in Stage 3, plus 2 real selfies
# in Stage 5) so that healthy faces land near the training data's "Healthy Skin" range.
# With labelled clinical photos these would be fitted properly; treat them as provisional.
# ---------------------------------------------------------------------------
CALIBRATION = {
    "redness": (38.0, 68.0),    # red share of skin warmth, a*/(|a*|+|b*|) in %
    # Band-pass texture spread, % of brightness. Stage 5: 3 real faces measured 1.26-1.88;
    # their middle (1.65) maps to ~31 (training "healthy" mean) and twice that to ~75.
    "roughness": (0.55, 4.1),
    "darkness": (18.0, 58.0),   # under-eye shortfall, % of cheek brightness
    "spots": (0.0, 4.0),        # % of skin covered by red spots
}
CALIBRATION_DEFAULTS = dict(CALIBRATION)
CALIBRATION_FILE = Path(__file__).parent / "models" / "calibration.json"


def load_calibration(path: Path = CALIBRATION_FILE) -> dict:
    """Use the ranges fitted on labelled photos (calibrate_scores.py) when available."""
    CALIBRATION.clear()
    CALIBRATION.update(CALIBRATION_DEFAULTS)
    if path.exists():
        import json
        for kind, info in json.loads(path.read_text()).get("ranges", {}).items():
            if kind in CALIBRATION:
                CALIBRATION[kind] = tuple(info["range"])
    return CALIBRATION


load_calibration()

# Quality thresholds
MIN_FACE_PX_ERROR, MIN_FACE_PX_WARN = 80, 150
DARK_ERROR, DARK_WARN, BRIGHT_WARN = 35, 70, 215   # mean face L (0-255)
BLUR_WARN = 25.0                                    # Laplacian variance at FACE_WIDTH_PX
YAW_WARN = 1.6                                      # nose-to-eye distance ratio

# Skin-pixel filter (relative to the cheek-skin median brightness)
SKIN_LOW, SKIN_HIGH = 0.65, 1.35
MIN_COVERAGE = 0.35       # below this share of usable skin a zone counts as covered
PARTIAL_COVERAGE = 0.75   # below this a "partly covered" warning is shown
GLASSES_DARK = 0.55       # nose-bridge pixel darker than this x skin = frame
GLASSES_WARN = 0.10       # share of dark bridge pixels that means "glasses"
MIN_BACKGROUND = 0.05     # Gray-World needs at least this share of the photo as usable background

# Spot (pimple / papule) detector, measured at FACE_WIDTH_PX
SPOT_CONTRAST = 5.0       # a* units redder than the surrounding skin
SPOT_MIN_PX = 6           # smaller blobs are camera noise
SPOT_MAX_PX = 500         # larger blobs are diffuse redness, not a spot
SPOT_ZONES = ("forehead", "right_cheek", "left_cheek", "jawline")


@dataclass
class AnalysisResult:
    ok: bool
    features: dict = field(default_factory=dict)      # the 5 model inputs (0-100)
    zone_stats: dict = field(default_factory=dict)    # per-zone measurements
    raw: dict = field(default_factory=dict)           # unscaled values
    issues: list = field(default_factory=list)        # [{"level", "code", "message"}]
    coverage: dict = field(default_factory=dict)      # share of usable skin per zone (0-1)
    glasses_score: float = 0.0                        # share of dark nose-bridge pixels
    calibration: str = "none"
    gains: tuple = (1.0, 1.0, 1.0)                    # B, G, R multipliers applied
    corrected: np.ndarray | None = None
    annotated: np.ndarray | None = None
    elapsed_ms: float = 0.0

    @property
    def errors(self):
        return [i["message"] for i in self.issues if i["level"] == "error"]

    @property
    def warnings(self):
        return [i["message"] for i in self.issues if i["level"] == "warning"]


# ---------------------------------------------------------------------------
# Face landmarks
# ---------------------------------------------------------------------------
_LANDMARKERS: dict = {}
_LOCK = threading.Lock()
RETRY_PAD = 0.30          # border added around the photo for the second detection attempt
RETRY_CONFIDENCE = 0.30   # lower detection threshold for the second attempt


MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")


def ensure_face_model() -> Path:
    """Download the MediaPipe face model on first use (e.g. on a fresh cloud server)."""
    if not MODEL_PATH.exists() or MODEL_PATH.stat().st_size == 0:
        import urllib.request
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = MODEL_PATH.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.replace(MODEL_PATH)
    return MODEL_PATH


def get_landmarker(confidence: float = 0.5) -> FaceLandmarker:
    """Load a MediaPipe face landmarker once per confidence level and reuse it."""
    if confidence not in _LANDMARKERS:
        ensure_face_model()
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_PATH)), num_faces=2,
            min_face_detection_confidence=confidence, min_face_presence_confidence=confidence)
        _LANDMARKERS[confidence] = FaceLandmarker.create_from_options(options)
    return _LANDMARKERS[confidence]


def _detect(bgr: np.ndarray, confidence: float) -> list[np.ndarray]:
    rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    with _LOCK:
        result = get_landmarker(confidence).detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    h, w = bgr.shape[:2]
    faces = [np.array([[p.x * w, p.y * h] for p in pts], dtype=np.float32)
             for pts in result.face_landmarks]
    faces.sort(key=lambda f: -float(np.ptp(f[:, 0]) * np.ptp(f[:, 1])))
    return faces


def detect_faces(bgr: np.ndarray, retry: bool = False) -> list[np.ndarray]:
    """Return one (478, 2) array of pixel coordinates per face, largest face first.

    With retry=True, a photo where no face is found is tried again with a border around
    it and a lower confidence threshold. This finds faces that are cut off at the photo
    edge or partly hidden (e.g. close-ups, eyes covered). Landmarks may then fall
    outside the original photo; callers treat those areas as not visible.
    """
    faces = _detect(bgr, 0.5)
    if faces or not retry:
        return faces
    h, w = bgr.shape[:2]
    py, px = int(RETRY_PAD * h), int(RETRY_PAD * w)
    padded = cv2.copyMakeBorder(bgr, py, py, px, px, cv2.BORDER_CONSTANT, value=(128, 128, 128))
    faces = _detect(padded, RETRY_CONFIDENCE)
    return [f - np.array([px, py], np.float32) for f in faces]


# ---------------------------------------------------------------------------
# Masks
# ---------------------------------------------------------------------------
def _poly(shape, pts) -> np.ndarray:
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 255)
    return mask


def _kernel(radius: float) -> np.ndarray:
    r = max(1, int(round(radius)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def face_width(lm: np.ndarray) -> float:
    return float(np.linalg.norm(lm[RIGHT_EDGE] - lm[LEFT_EDGE]))


def build_zone_masks(shape, lm: np.ndarray) -> dict[str, np.ndarray]:
    """Create the 5 diagnostic zone masks (uint8, 255 = inside) plus the full face mask."""
    fw = face_width(lm)
    down = lm[CHIN] - lm[TOP]
    down = down / (np.linalg.norm(down) + 1e-6)

    face = _poly(shape, lm[FACE_OVAL])
    face_inner = cv2.erode(face, _kernel(0.03 * fw))

    eyes = _poly(shape, lm[RIGHT_EYE]) | _poly(shape, lm[LEFT_EYE])
    brows = _poly(shape, lm[RIGHT_BROW]) | _poly(shape, lm[LEFT_BROW])
    lips = _poly(shape, lm[LIPS])
    exclude = cv2.dilate(eyes | brows, _kernel(0.03 * fw)) | cv2.dilate(lips, _kernel(0.05 * fw))

    # Forehead: from eyebrows up to 85% of the way to the top of the face (avoids hairline).
    anchor = lm[9]
    top = anchor + 0.85 * (lm[FOREHEAD_TOP] - anchor)
    forehead = _poly(shape, np.vstack([top, lm[FOREHEAD_BOTTOM]]))

    # Cheeks: ellipse centred between outer eye corner, mouth corner and face edge.
    def cheek(eye_out, mouth, edge):
        c = (lm[eye_out] + lm[mouth] + lm[edge]) / 3
        r = 0.11 * fw
        m = np.zeros(shape[:2], np.uint8)
        cv2.ellipse(m, (int(c[0]), int(c[1])), (int(r), int(r * 1.15)), 0, 0, 360, 255, -1)
        return m

    # Jawline / chin: lower face outline, closed across at jaw-angle level, lips removed.
    jaw = _poly(shape, lm[JAW_ARC])

    # Under-eyes: band starting just below the lower eyelid.
    def under_eye(lid, outer, inner):
        w = float(np.linalg.norm(lm[outer] - lm[inner]))
        pts = lm[lid]
        upper = pts + down * 0.08 * w
        lower = pts[::-1] + down * 0.40 * w
        return _poly(shape, np.vstack([upper, lower]))

    under = (under_eye(RIGHT_LOWER_LID, RIGHT_EYE_OUT, RIGHT_EYE_IN)
             | under_eye(LEFT_LOWER_LID, LEFT_EYE_OUT, LEFT_EYE_IN))
    under &= ~cv2.dilate(eyes, _kernel(0.01 * fw))

    zones = {
        "forehead": forehead & ~exclude,
        "right_cheek": cheek(RIGHT_EYE_OUT, RIGHT_MOUTH, RIGHT_EDGE) & ~exclude & ~jaw,
        "left_cheek": cheek(LEFT_EYE_OUT, LEFT_MOUTH, LEFT_EDGE) & ~exclude & ~jaw,
        "jawline": jaw & ~exclude,
        "under_eyes": under,
    }
    zones = {k: v & face_inner for k, v in zones.items()}
    zones["face"] = face
    return zones


# ---------------------------------------------------------------------------
# Lighting calibration
# ---------------------------------------------------------------------------
def apply_gains(bgr: np.ndarray, gains) -> np.ndarray:
    return np.clip(bgr.astype(np.float32) * np.asarray(gains, np.float32), 0, 255).astype(np.uint8)


def gray_world_gains(bgr: np.ndarray, face_mask: np.ndarray) -> np.ndarray:
    """Two-step Gray-World on the background (the face is excluded).

    Step 1 - classic Gray-World: scale B, G, R so the background averages to grey.
             This exactly cancels any uniform colour cast (yellow bulb, blue daylight),
             but a colourful background (e.g. red curtains) pushes it too far.
    Step 2 - refinement: in the step-1 image, take the brightest background pixels
             (top 20%) and, of those, the least saturated half (white walls, paper,
             light clothing, windows) and make *those* average to grey. Bright neutral
             surfaces are the most reliable sign of the light colour. Because step 1
             already removed the cast, this choice of pixels does not depend on the
             room lighting, so the result stays lighting-independent.
    """
    gains, _ = estimate_gray_world(bgr, face_mask)
    return gains


def estimate_gray_world(bgr: np.ndarray, face_mask: np.ndarray) -> tuple[np.ndarray, bool]:
    """Gray-World gains plus whether there was enough background to trust them.

    Without a usable background (close-ups, black clinical backdrops), averaging the
    whole image would mostly average the face and wash out real redness, so the
    colours are left unchanged instead (gains = 1, reliable = False).
    """
    fw = max(1.0, float(np.sqrt(face_mask.sum() / 255)))
    background = cv2.dilate(face_mask, _kernel(0.15 * fw)) == 0
    px = bgr[background].astype(np.float32)
    if len(px):
        px = px[(px.mean(axis=1) > 20) & (px.max(axis=1) < 250)]   # skip black and clipped pixels
    if len(px) < max(500, MIN_BACKGROUND * bgr.shape[0] * bgr.shape[1]):
        return np.ones(3, np.float32), False

    means = px.mean(axis=0)
    gains = means.mean() / np.maximum(means, 1.0)              # step 1

    balanced = px * gains
    bright = balanced[balanced.mean(axis=1) >= np.percentile(balanced.mean(axis=1), 80)]
    hi, lo = bright.max(axis=1), bright.min(axis=1)
    sat = (hi - lo) / np.maximum(hi, 1.0)
    neutral = bright[sat <= np.percentile(sat, 50)]
    n_means = neutral.mean(axis=0)
    gains = gains * (n_means.mean() / np.maximum(n_means, 1.0))  # step 2
    return np.clip(gains, 0.5, 2.0), True


def find_white_paper(bgr: np.ndarray, face_mask: np.ndarray,
                     debug: list | None = None) -> np.ndarray | None:
    """Find a bright, colourless, roughly rectangular, uniform patch away from the face.

    If a list is passed as `debug`, the reason each candidate was rejected is appended.
    """
    def reject(msg):
        if debug is not None:
            debug.append(msg)

    h, w = bgr.shape[:2]
    # Detect on a Gray-World-balanced copy so a tinted sheet still looks neutral.
    balanced = apply_gains(bgr, gray_world_gains(bgr, face_mask))
    hsv = cv2.cvtColor(balanced, cv2.COLOR_BGR2HSV)
    sat, val = hsv[..., 1], hsv[..., 2]
    cand = ((sat < 60) & (val >= 150)).astype(np.uint8) * 255
    cand[cv2.dilate(face_mask, _kernel(15)) > 0] = 0
    # A wide opening cuts thin links to nearby white objects (shirt cuffs, collars).
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, _kernel(max(3, 0.015 * max(h, w))))
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, _kernel(3))

    best, best_area = None, 0.0
    contours, _ = cv2.findContours(cand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        area = cv2.contourArea(c)
        if area < 0.01 * h * w:
            continue
        (cx, cy), (rw, rh), _ = cv2.minAreaRect(c)
        if min(rw, rh) < 1:
            continue
        fill, aspect = area / (rw * rh), max(rw, rh) / min(rw, rh)
        tag = f"blob at ({cx:.0f},{cy:.0f}) area={area / (h * w):.1%}"
        if fill < 0.80 or aspect > 3.0:
            reject(f"{tag}: not rectangular (fill={fill:.2f}, aspect={aspect:.1f})")
            continue
        m = np.zeros((h, w), np.uint8)
        cv2.drawContours(m, [c], -1, 255, -1)
        m = cv2.erode(m, _kernel(4))
        if m.sum() == 0 or val[m > 0].std() > 15:
            reject(f"{tag}: not uniform (std={val[m > 0].std() if m.sum() else 0:.1f})")
            continue
        if area > best_area:
            best, best_area = m, area
    return best


def white_paper_gains(bgr: np.ndarray, paper_mask: np.ndarray) -> np.ndarray:
    means = bgr[paper_mask > 0].astype(np.float32).mean(axis=0)
    return np.clip(235.0 / np.maximum(means, 1.0), 0.5, 2.5)


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------
def to_score(raw: float, kind: str) -> int:
    low, high = CALIBRATION[kind]
    return int(round(float(np.clip(100.0 * (raw - low) / (high - low), 0, 100))))


def skin_reference(L: np.ndarray, zones: dict) -> float:
    """Typical skin brightness: median of the cheeks (fallback: whole face)."""
    base = (L > 25) & (L < 245)
    cheeks = L[((zones["right_cheek"] | zones["left_cheek"]) > 0) & base]
    if cheeks.size < 50:
        cheeks = L[(zones["face"] > 0) & base]
    return float(np.median(cheeks)) if cheeks.size else 128.0


def measure_zones(bgr: np.ndarray, zones: dict) -> tuple[dict, dict]:
    """Measure each zone using skin pixels only.

    Pixels far darker or brighter than the person's cheek skin are ignored (glasses
    frames, beard and hair, shadows, glare), plus a 2-pixel border around them so their
    edges do not count as skin texture. Under-eyes are compared with their own median
    instead, because they are legitimately darker than the cheeks.

    Returns (stats, coverage, keeps): coverage is the share of each zone that is usable
    skin; keeps holds the usable-skin mask of each measured zone. Zones below
    MIN_COVERAGE are left out of stats (treated as covered).
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, b = lab[..., 0], lab[..., 1] - 128.0, lab[..., 2] - 128.0
    # Band-pass texture: ignores the finest pixel detail (camera sharpening, JPEG noise)
    # and slow shading, keeping pore / bump / flake scale texture.
    texture = cv2.GaussianBlur(L, (0, 0), 1.0) - cv2.GaussianBlur(L, (0, 0), 3.0)
    base = (L > 25) & (L < 245)
    ref = skin_reference(L, zones)

    stats, coverage, keeps = {}, {}, {}
    for name in ZONES:
        zone = (zones[name] > 0) & base
        total = int(zone.sum())
        if total < 50:
            coverage[name] = 0.0
            continue
        if name == "under_eyes":
            own = float(np.median(L[zone]))
            keep = zone & (L > 0.60 * own) & (L < 1.35 * own)
        else:
            keep = zone & (L > SKIN_LOW * ref) & (L < SKIN_HIGH * ref)
        coverage[name] = float(keep.sum()) / total
        if keep.sum() < 50 or coverage[name] < MIN_COVERAGE:
            continue
        rejected = (zone & ~keep).astype(np.uint8)
        tex = keep & ~(cv2.dilate(rejected, _kernel(2)) > 0)
        if tex.sum() < 50:
            tex = keep
        t = texture[tex]
        robust_sd = 1.4826 * float(np.median(np.abs(t - np.median(t))))
        a_vals, b_vals, l_mean = a[keep], b[keep], float(L[keep].mean())
        keeps[name] = keep
        a_mean, b_mean = float(a_vals.mean()), float(b_vals.mean())
        ratio = 100 * max(a_mean, 0.0) / max(abs(a_mean) + abs(b_mean), 1e-6)
        stats[name] = {
            "pixels": int(keep.sum()),
            "coverage": round(coverage[name], 3),
            # Redness = share of the skin's warmth that is red rather than yellow (Lab hue).
            # Stage 6 finding on DermNet: absolute a* mostly measures skin tone (pale
            # rosacea skin read LESS red than healthy darker skin); this ratio does not:
            # rosacea 62, eczema 55 vs healthy 48 (cheek medians).
            "redness_raw": ratio,
            "redness_ratio": ratio,
            "redness_abs": float(0.5 * a_vals.mean() + 0.5 * np.percentile(a_vals, 90)),
            "redness_patchy": float(np.percentile(a_vals, 90) - np.median(a_vals)),
            "brightness": l_mean,
            "roughness_raw": robust_sd / max(l_mean, 1.0) * 100,
        }
    return stats, coverage, keeps


def detect_spots(bgr: np.ndarray, keeps: dict) -> tuple[np.ndarray, dict, float]:
    """Find small red spots (pimples, papules, pustules) on the skin.

    A pixel belongs to a spot when its redness (Lab a*) is at least SPOT_CONTRAST above
    the median redness of the skin around it (a window ~8% of the face width). Non-skin
    pixels are filled with the typical skin redness first, so hair, beard, glasses and
    lips never create false spots at their edges. Blobs smaller than SPOT_MIN_PX are
    camera noise; blobs bigger than SPOT_MAX_PX are diffuse redness (already measured by
    the redness score), not spots.

    Returns (spot_mask, per_zone, raw) where raw = % of the measured skin covered by spots.
    """
    h, w = bgr.shape[:2]
    skin = np.zeros((h, w), bool)
    for z in SPOT_ZONES:
        if z in keeps:
            skin |= keeps[z]
    if skin.sum() < 200:
        return np.zeros((h, w), bool), {}, float("nan")

    a = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[..., 1].astype(np.float32) - 128.0
    filled = np.where(skin, a, float(np.median(a[skin])))
    window = int(0.08 * FACE_WIDTH_PX) | 1
    local = cv2.medianBlur(np.clip(filled + 128, 0, 255).astype(np.uint8), window).astype(np.float32) - 128
    cand = (((filled - local) > SPOT_CONTRAST) & skin).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, _kernel(1))

    n, labels, comp, centroids = cv2.connectedComponentsWithStats(cand, connectivity=8)
    areas = comp[1:, cv2.CC_STAT_AREA]
    good = np.flatnonzero((areas >= SPOT_MIN_PX) & (areas <= SPOT_MAX_PX)) + 1
    spot_mask = np.isin(labels, good)

    per_zone = {}
    for z in SPOT_ZONES:
        if z not in keeps:
            continue
        count = sum(1 for i in good
                    if keeps[z][min(h - 1, int(centroids[i][1])), min(w - 1, int(centroids[i][0]))])
        per_zone[z] = {"spots": count,
                       "spot_area": float((spot_mask & keeps[z]).sum()) / max(1, keeps[z].sum()) * 100}
    raw = float(spot_mask.sum()) / float(skin.sum()) * 100
    return spot_mask, per_zone, raw


def glasses_score(bgr: np.ndarray, lm: np.ndarray, zones: dict) -> float:
    """Share of dark pixels on the nose bridge between the eyes (where a frame bridge sits)."""
    L = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    ref = skin_reference(L, zones)
    r = max(3, int(0.05 * face_width(lm)))
    x, y = int(lm[NOSE_BRIDGE][0]), int(lm[NOSE_BRIDGE][1])
    patch = L[max(0, y - r): y + r, max(0, x - r): x + r]
    return float((patch < GLASSES_DARK * ref).mean()) if patch.size else 0.0


def _issue(level: str, code: str, message: str) -> dict:
    """One quality problem. `code` is stable (for the UI); `message` is for people."""
    return {"level": level, "code": code, "message": message}


def check_quality(bgr, lm, face_mask, n_faces, original_face_px) -> list[dict]:
    issues = []
    if n_faces > 1:
        issues.append(_issue("warning", "multi_face", "More than one face found; analysing the largest one."))
    if original_face_px < MIN_FACE_PX_ERROR:
        issues.append(_issue("error", "too_small", "The face is too small in the photo. Move closer to the camera."))
    elif original_face_px < MIN_FACE_PX_WARN:
        issues.append(_issue("warning", "small_face", "The face is small in the photo; results may be less accurate."))

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    face_px = gray[face_mask > 0]
    mean_l = float(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[..., 0][face_mask > 0].mean())
    if mean_l < DARK_ERROR:
        issues.append(_issue("error", "too_dark", "The photo is too dark to analyse. Use daylight or a bright room."))
    elif mean_l < DARK_WARN:
        issues.append(_issue("warning", "dark", "The photo is quite dark; scores may be unreliable."))
    elif mean_l > BRIGHT_WARN:
        issues.append(_issue("warning", "bright", "The photo is very bright or overexposed."))
    if (face_px >= 250).mean() > 0.08:
        issues.append(_issue("warning", "glare", "Strong glare on the face. Avoid direct flash or lamps."))

    x, y, w, h = cv2.boundingRect(face_mask)
    sharpness = float(cv2.Laplacian(gray[y:y + h, x:x + w], cv2.CV_64F).var())
    if sharpness < BLUR_WARN:
        issues.append(_issue("warning", "blur", "The photo looks blurry. Hold the camera still and refocus."))

    d_right = np.linalg.norm(lm[NOSE_TIP] - lm[RIGHT_EYE_OUT])
    d_left = np.linalg.norm(lm[NOSE_TIP] - lm[LEFT_EYE_OUT])
    if max(d_right, d_left) / max(min(d_right, d_left), 1e-6) > YAW_WARN:
        issues.append(_issue("warning", "turned", "The head is turned. Face the camera directly."))
    return issues


def annotate(bgr: np.ndarray, zones: dict, labels: dict,
             spot_mask: np.ndarray | None = None) -> np.ndarray:
    out = bgr.copy()
    overlay = bgr.copy()
    for name in ZONES:
        overlay[zones[name] > 0] = ZONE_COLORS[name]
    out = cv2.addWeighted(overlay, 0.30, out, 0.70, 0)
    for name in ZONES:
        contours, _ = cv2.findContours(zones[name], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, ZONE_COLORS[name], 1, cv2.LINE_AA)
        if name in labels and contours:
            x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
            org = (x, max(12, y - 4))
            cv2.putText(out, labels[name], org, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, labels[name], org, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    if spot_mask is not None and spot_mask.any():
        contours, _ = cv2.findContours(spot_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            (cx, cy), r = cv2.minEnclosingCircle(c)
            cv2.circle(out, (int(cx), int(cy)), int(r) + 3, (40, 40, 255), 1, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def analyze_image(bgr: np.ndarray, calibration: str = "gray_world") -> AnalysisResult:
    """Run the full vision pipeline on a BGR image (as returned by cv2.imread)."""
    t0 = time.perf_counter()
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        return AnalysisResult(False, issues=[_issue("error", "invalid", "Not a valid colour image.")])
    if calibration not in ("white_paper", "gray_world", "none"):
        raise ValueError("calibration must be 'white_paper', 'gray_world' or 'none'")

    img = bgr
    s = MAX_SIDE / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)

    faces = detect_faces(img)
    partial_face = False
    if not faces:
        faces = detect_faces(img, retry=True)
        partial_face = bool(faces)
    if not faces:
        return AnalysisResult(False, issues=[_issue("error", "no_face",
            "No face detected. Use a clear, front-facing photo with the whole face visible.")],
            elapsed_ms=(time.perf_counter() - t0) * 1000)

    lm_full = faces[0]
    original_face_px = face_width(lm_full)

    # --- Lighting: estimated on a small copy of the whole photo (needs the background).
    cs = min(1.0, CALIB_SIDE / max(img.shape[:2]))
    small = cv2.resize(img, None, fx=cs, fy=cs, interpolation=cv2.INTER_AREA) if cs < 1 else img
    small_face = _poly(small.shape, lm_full[FACE_OVAL] * cs)
    issues = []
    method = calibration
    if calibration == "white_paper":
        paper = find_white_paper(small, small_face)
        if paper is not None:
            gains = white_paper_gains(small, paper)
            if small[paper > 0].mean(axis=0).max() >= 248:
                issues.append(_issue("warning", "paper_overexposed",
                              "The white paper is overexposed; colour correction may be inaccurate."))
        else:
            gains, reliable = estimate_gray_world(small, small_face)
            method = "gray_world" if reliable else "none"
            issues.append(_issue("warning", "no_paper",
                          "White paper not found in the photo; used Gray-World correction instead."))
    elif calibration == "gray_world":
        gains, reliable = estimate_gray_world(small, small_face)
        method = "gray_world" if reliable else "none"
    else:
        gains = np.ones(3, np.float32)
    if calibration != "none" and method == "none":
        issues.append(_issue("warning", "no_background",
                      "Not enough background to estimate the light colour; colours used as taken."))
    if partial_face:
        issues.append(_issue("warning", "partial_face",
                      "Only part of the face is visible (or it is partly covered); "
                      "some areas may be measured less accurately."))

    # --- Measurements: on a crop around the face, rescaled to a fixed face width.
    x0, y0 = lm_full.min(axis=0)
    x1, y1 = lm_full.max(axis=0)
    mx, my = CROP_MARGIN * (x1 - x0), CROP_MARGIN * (y1 - y0)
    h, w = img.shape[:2]
    cx0, cy0 = int(max(0, x0 - mx)), int(max(0, y0 - my))
    cx1, cy1 = int(min(w, x1 + mx)), int(min(h, y1 + my))
    crop = img[cy0:cy1, cx0:cx1]
    scale = FACE_WIDTH_PX / max(original_face_px, 1.0)
    crop = cv2.resize(crop, None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    lm = (lm_full - np.array([cx0, cy0], np.float32)) * scale
    face_mask = _poly(crop.shape, lm[FACE_OVAL])
    corrected = apply_gains(crop, gains)

    issues += check_quality(corrected, lm, face_mask, len(faces), original_face_px)
    zones = build_zone_masks(corrected.shape, lm)
    stats, coverage, keeps = measure_zones(corrected, zones)
    spot_mask, spot_zones, spot_raw = detect_spots(corrected, keeps)
    for z, info in spot_zones.items():
        stats[z].update(info)
    glasses = glasses_score(corrected, lm, zones)
    if glasses >= GLASSES_WARN:
        issues.append(_issue("warning", "glasses",
                      "Glasses detected. Frames and lenses can change the under-eye and cheek "
                      "readings; remove them for the most accurate result."))

    if "right_cheek" not in stats and "left_cheek" not in stats:
        issues.append(_issue("error", "no_cheeks", "Cheeks are not visible; cannot analyse."))
    if "under_eyes" not in stats:
        issues.append(_issue("error", "no_undereye",
                      "The under-eye area could not be measured (glare on glasses or deep "
                      "shadow). Remove glasses or retake the photo in even light."))
    for z in ("forehead", "jawline"):
        if z not in stats:
            issues.append(_issue("warning", f"covered_{z}",
                          f"The {z} is mostly covered (hair, beard or shadow; only "
                          f"{coverage.get(z, 0):.0%} visible skin). Its redness score uses the "
                          f"cheek value instead."))
        elif coverage.get(z, 1.0) < PARTIAL_COVERAGE:
            issues.append(_issue("warning", f"partial_{z}",
                          f"The {z} is partly covered by beard or hair ({coverage[z]:.0%} visible "
                          f"skin); its score is less reliable."))

    def avg(names, key):
        vals = [stats[n][key] for n in names if n in stats]
        return float(np.mean(vals)) if vals else float("nan")

    cheeks = ["right_cheek", "left_cheek"]
    raw = {
        "forehead_redness": stats.get("forehead", {}).get("redness_raw", avg(cheeks, "redness_raw")),
        "cheek_redness": avg(cheeks, "redness_raw"),
        "jawline_redness": stats.get("jawline", {}).get("redness_raw", avg(cheeks, "redness_raw")),
        # Relative shortfall (%) so the score depends less on overall skin tone.
        "undereye_darkness": (100 * (1 - stats["under_eyes"]["brightness"]
                                     / max(avg(cheeks, "brightness"), 1.0)))
                             if "under_eyes" in stats else float("nan"),
        "skin_roughness": avg(["forehead"] + cheeks, "roughness_raw"),
        "spot_score": spot_raw,
    }
    kinds = {"forehead_redness": "redness", "cheek_redness": "redness",
             "jawline_redness": "redness", "undereye_darkness": "darkness",
             "skin_roughness": "roughness", "spot_score": "spots"}
    features = {k: (to_score(v, kinds[k]) if np.isfinite(v) else None) for k, v in raw.items()}

    for name, st in stats.items():
        st["redness_score"] = to_score(st["redness_raw"], "redness")
        st["roughness_score"] = to_score(st["roughness_raw"], "roughness")

    labels = {n: f"R{stats[n]['redness_score']}" for n in ZONES if n in stats and n != "under_eyes"}
    if features["undereye_darkness"] is not None:
        labels["under_eyes"] = f"D{features['undereye_darkness']}"

    ok = not any(i["level"] == "error" for i in issues) and None not in features.values()
    return AnalysisResult(
        ok=ok, features=features, zone_stats=stats, raw=raw, issues=issues,
        coverage={k: round(v, 2) for k, v in coverage.items()}, glasses_score=round(glasses, 3),
        calibration=method, gains=tuple(round(float(g), 3) for g in gains),
        corrected=corrected, annotated=annotate(corrected, zones, labels, spot_mask),
        elapsed_ms=(time.perf_counter() - t0) * 1000,
    )
