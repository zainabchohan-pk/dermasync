# DermaSync: Project Report and Defense Notes

Multimodal facial skin diagnostic and root-cause analysis system.
Computer vision (OpenCV + MediaPipe) measures the skin; a Random Forest combines those
measurements with lifestyle answers to predict the condition and its likely cause.
Everything runs on a laptop CPU. All numbers below come from the scripts in this repository.

---

## 1. Pipeline

| Step | What happens | Code |
|---|---|---|
| 1. Input | Photo (upload, webcam or sample) + 6-question form | `app.py` |
| 2. Lighting calibration | White-paper reference, or two-step Gray-World on the background | `vision_utils.py` |
| 3. Zonal slicing | MediaPipe FaceLandmarker (478 points) → forehead, left cheek, right cheek, jawline/chin, under-eyes | `vision_utils.py` |
| 4. Feature extraction | Redness (Lab hue ratio), roughness (band-pass texture), under-eye darkness, red-spot detector, each scaled 0-100 with ranges fitted on labelled photos | `vision_utils.py` |
| 5. Vector fusion | 6 vision scores + 6 form answers → 12 features | `diagnosis.py` |
| 6. Inference | Main Random Forest (root cause) + real-photo model (skin pattern) + spot safety rule → diagnosis, confidence, root cause, advice, safety flags | `diagnosis.py` |

> **Stage 6 update.** Sections 2-3 describe the original 5-class model. The current system
> has 6 classes and 12 features. See **section 10** for the current numbers.

### Changes from the proposal (and why)

| Proposal | Implemented | Reason |
|---|---|---|
| MediaPipe Face Mesh (468 points) | FaceLandmarker Tasks API (478 points) | MediaPipe 1.x removed the old Face Mesh API; the 478 points include the original 468 |
| Redness from RGB channel ratios | Lab a\* channel (green-red axis) | a\* separates redness from brightness, so shadows don't count as "less red" |
| Roughness = grayscale standard deviation | Band-pass texture with a robust spread (MAD) | Plain std was dominated by shading, glasses frames and camera sharpening (Stage 5 finding) |
| White paper required | White paper optional, Gray-World fallback | Usability; the app warns when it falls back |
| Plain Gray-World | Two-step Gray-World on background pixels only; no correction when there is too little background | Plain Gray-World on the whole image removes real skin redness |
| Redness = absolute a\* | Redness = a\*/(\|a\*\|+\|b\*\|), the red share of the skin's warmth | Stage 6: on labelled DermNet photos, absolute a\* mostly measured skin tone (see §10) |
| 5 classes, 11 features | 6 classes (+ Acne Breakouts), 12 features (+ spot score) | Acne away from the jawline had no class and was predicted as Healthy |

---

## 2. Dataset (`create_data.py`, `validate_data.py`)

- 10,500 synthetic rows, 2,100 per class, 11 features + `diagnosis`, fixed seed (42).
- Classes overlap on purpose: risk factors are probabilities (e.g. 85% of steroid cases use
  formula cream, not 100%), a per-person "skin baseline" shifts all visual scores together,
  and 3% of labels are flipped to mimic real-world noise.
- No single feature is enough: the best single feature (cheek redness) reaches 47% accuracy
  on its own (random guessing would score 20%).

## 3. Model (`train_model.py`, `reports/metrics.json`)

80/20 stratified split (8,400 train / 2,100 test), 5-fold cross-validation, small grid search.

| Model | CV accuracy |
|---|---|
| Decision Tree (depth 8) | 87.7% |
| Logistic Regression | 91.9% |
| **Random Forest (300 trees)** | **91.5%** (test set: **91.2%**, macro F1 0.912) |

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Healthy Skin | 0.947 | 0.976 | 0.961 |
| Dehydration & Sleep-Deprived Pigmentation | 0.943 | 0.938 | 0.940 |
| Hormonal / Stress Jawline Acne | 0.900 | 0.902 | 0.901 |
| Steroid / Formula Cream Erythema | 0.890 | 0.911 | 0.900 |
| Hard-Water & Smog Barrier Damage | 0.881 | 0.835 | 0.857 |

**Fusion proof (main claim of the project).** 5-fold CV with the same Random Forest:

| Inputs | Accuracy |
|---|---|
| Lifestyle form only (6 features) | 63.6% |
| Vision only (5 features) | 84.9% |
| **Fused (11 features)** | **91.5%** |

Figures: `reports/confusion_matrix.png`, `reports/feature_importance.png`.

- Most confusion: Barrier Damage misread as Steroid Erythema (35 of 425 test cases), because both cause high cheek redness.
- Logistic Regression scores slightly higher than the Random Forest. The synthetic data follows simple bell-curve patterns that suit linear models. The Random Forest was kept because the project specifies it.
- Single prediction: about 70 ms on CPU.

---

## 4. Vision pipeline tests (`test_vision.py`), 13/13 pass

Synthetic variants of a public portrait (`test_images/synthetic/`):

| Check | Result |
|---|---|
| Warm (tungsten) light, Gray-World | redness shift 11.7 → 1.1 a\* units |
| Cool (blue) light, Gray-World | redness shift 12.5 → 1.9 a\* units |
| Warm light, white paper | redness shift 11.7 → 0.1 a\* units |
| White paper found when present / not falsely found when absent | yes / yes |
| Artificially reddened skin (+12 a\*) | cheek redness 0 → 53 |
| Dark, blurry, small-face, no-face photos | all flagged; no-face and too-small rejected |
| Speed | slowest analysis 282 ms (target < 2 s) |

## 5. Real-photo evaluation (Stage 5, `evaluate_photos.py`)

Two real photos of a team member, both wearing glasses and with facial hair, plus the
studio portrait. Neutral questionnaire answers, Gray-World correction.

| Photo | Forehead R | Cheek R | Jaw R | Under-eye D | Roughness | Model output | Warnings |
|---|---|---|---|---|---|---|---|
| Studio portrait | 0 | 0 | 0 | 14 | 37 | Healthy (85%) | none |
| Selfie (IMG_0677) | 13 | 29 | 13 | 44 | 20 | Healthy (100%) | glasses |
| Profile photo | 100 | 80 | 73 | 39 | 31 | Steroid Erythema (94%) + "no cream reported" note | glasses, beard on jawline |

**Robustness on real photos.** These are the mean changes in the 5 scores (0-100), with a limit of 8:

| Variant | Selfie | Profile photo | Portrait |
|---|---|---|---|
| Mirrored (selfie camera flip) | 0.4 | 0.6 | 2.0 |
| Tilted 8° | 0.2 | 1.0 | 0.2 |
| JPEG quality 60 | 1.0 | 1.4 | 0.0 |
| Two faces in one photo → warning | yes | yes | yes |

**What the real photos showed, and what was changed:**

- **Glasses frames and beard** were being measured as skin. Fixes:
  - Each zone now keeps only pixels close to the person's cheek-skin brightness, and drops a small border around rejected pixels.
  - Glasses are detected from the dark frame bridge between the eyes. The score was 0.00 on the portrait and 0.24–0.33 on the two photos with glasses.
  - Zones that are partly or mostly covered trigger a warning.
- **Roughness read 100 on both phone photos.** Camera sharpening and frame edges dominated the plain standard deviation. Fix: band-pass texture with a robust spread measure, recalibrated so that typical skin is about 30.
- **Profile photo diagnosed as Steroid Erythema.** The face is lit by warm, golden sunlight, while the background is an evenly lit neutral grey, most likely a backdrop or an edited background. Gray-World corrects using the background, so it found no colour cast (gains ≈ 1.00) and left the warm light on the skin. The scale was deliberately not retuned to hide this. Instead:
  - The app now adds a note whenever a steroid pattern is predicted without reported cream use, naming lighting, sunburn, heat or rosacea as other causes and asking for a white-paper retake.
  - This case is documented as the main limitation of Gray-World. The white-paper reference handles it.

---

## 6. Limitations

1. **Synthetic training data.** The model learned the patterns we wrote into the data
   generator, not patterns from real patients. Accuracy figures describe that synthetic task.
2. **Score calibration uses 3 faces.** The raw-to-0-100 ranges in
   `vision_utils.CALIBRATION` were anchored on a studio portrait and two selfies. Real
   clinical calibration needs labelled photos.
3. **Lighting.** Gray-World assumes the background is lit like the face. Mixed light
   (sunlight on the face, neutral backdrop), edited backgrounds and strongly coloured walls
   break that assumption. The white-paper reference is reliable when the sheet is in the same light.
4. **Skin tone.** Lab a\* redness is lower-contrast on darker skin, where inflammation can
   show as darkening. Under-eye darkness is measured relative to cheek brightness to
   reduce this, but it is not eliminated.
5. **Glasses, beards, hair** cover zones. The app detects and warns, and falls back to the cheek value for
   covered zones, but accuracy drops.
6. **Not a medical device.** Advice is general; the app always recommends a dermatologist.

## 7. Future work

- Collect consented, dermatologist-labelled photos to calibrate the scores and retrain on real records.
- Replace the smog question with a live AQI API (location-based).
- Skin-tone-aware redness (e.g. measure redness relative to the person's baseline).
- Detect and reject heavily edited photos (beauty filters, background replacement).

---

## 8. Defense demo script (about 5 minutes)

Start the app before the session: `.venv\Scripts\streamlit run app.py`, then open http://localhost:8501.

1. **Problem (30 s).** Generic skin apps ignore lighting and lifestyle, and miss local triggers such as hard water, smog and formula creams.
2. **Lighting (60 s).** Pick sample `synthetic\warm_light.jpg` with "No correction", which shows very high redness. Switch to "Automatic (Gray-World)" and the redness drops to normal. Then show `synthetic\paper_warm_light.jpg` with "White paper". The caption shows that the paper was used.
3. **Zones (30 s).** Point at the annotated face and the "Zone measurements" tab.
4. **Fusion (60 s).** With `sample_portrait.jpg`, change sleep to 4 h, water to 2 glasses and stress to 9. The diagnosis moves from Healthy to Sleep Pigmentation with the same photo. Show the fusion table from section 3.
5. **Steroid check (45 s).** Tick "Adjust skin scores manually", set redness to about 80, and answer "Yes" to formula cream. The steroid flag appears.
6. **Live webcam (45 s).** Take a photo without glasses, holding a white sheet of paper.
   Backup if the webcam fails: upload a photo from `My Photos/`.
7. **Honesty (30 s).** Show the confusion matrix and limitations 1-3.

## 9. Reproduce everything

```powershell
.venv\Scripts\python.exe setup_check.py       # environment + face model
.venv\Scripts\python.exe create_data.py       # dataset
.venv\Scripts\python.exe validate_data.py
.venv\Scripts\python.exe train_model.py       # model + reports/
.venv\Scripts\python.exe test_vision.py       # vision checks
.venv\Scripts\python.exe test_app.py          # diagnosis logic + headless app
.venv\Scripts\python.exe evaluate_photos.py   # your photos in "My Photos"
.venv\Scripts\streamlit run app.py
```

---

## 10. Stage 6: labelled DermNet photos (acne was shown as healthy)

**Problem.** Uploaded acne photos were reported as "Healthy Skin". A probe of the labelled
DermNet images (`data/train`, `data/testing`: Acne, Eczema, Rosacea, plus Actinic Keratosis and
Basal Cell Carcinoma, which are out of scope) showed why:

| Cause | Evidence |
|---|---|
| No acne measurement | Redness is averaged per zone; a few pimples barely move it. The roughness measure ignores unusual pixels by design, and pimples are unusual pixels. |
| No class for acne away from the jaw | "Hormonal acne" was defined by jawline redness + stress only. |
| Gray-World on black clinical backgrounds | With no usable background it averaged the face and removed real redness. |
| Few faces detected | Only 12 of 125 acne photos had a face MediaPipe could find (partial faces, eyes blacked out). |
| Absolute redness measures skin tone | On cheek a\*, healthy (darker-skinned) reference faces measured 16.7, rosacea 14.7 and acne 5.6. |

**What was built (options A, B, C, D, E and H):**

- **A, spot detector** (`vision_utils.detect_spots`): pixels at least 5 a\* units redder than the
  surrounding skin (median over a window of 8% of the face width). Non-skin pixels are filled
  first, so beard, glasses and lips don't create edges. Blobs of 6–500 px count as spots. The output is the
  **spot score**: the % of skin covered by spots, scaled 0–100.
- **Detection retry**: if no face is found, the photo is padded and tried again at a lower threshold. Usable faces rose from 12 to 35 (acne), 30 to 50 (eczema) and 64 to 82 (rosacea).
- **Gray-World fix**: with less than 5% usable background, the colours are left as taken.
- **New redness measure**: a\*/(\|a\*\|+\|b\*\|). On cheek medians, healthy measured 48, eczema 55 and rosacea 62. Acne scored 45, but acne shows up as spots rather than diffuse redness, and the spot score covers it.
- **C, calibration** (`calibrate_scores.py`): fitted on the TRAIN split and 3 healthy faces, so healthy scores 27 and the condition 75:
  - redness: [40.0, 69.8], healthy 48.1 vs rosacea 62.4
  - spots: [0.80, 2.31], healthy 1.21 vs acne 1.94
  - roughness and darkness were **not** fitted. DermNet's older, lower-resolution photos show *less* fine texture than modern phone photos (eczema 1.18 vs healthy 1.65), which reflects the cameras, not the skin. There is also no labelled under-eye condition.
- **D, new class and feature**: "Acne Breakouts (Clogged Pores)" plus `spot_score` in the synthetic data (6 × 1,750 rows), and the main model retrained.
- **E, real-photo model** (`train_visual_model.py`): a Random Forest on the 5 photo scores (under-eye darkness excluded because of the eye bars), predicting Acne / Eczema / Rosacea. Near-duplicates were removed with a difference hash (16 images, including 5 test photos that also appeared in training).
- **B, spot safety rule** (`diagnosis.spot_rule`): the app never says "Healthy" if the spot score is ≥ 60, or ≥ 45 when the real-photo model is at least 60% sure the photo shows acne.

**Main model (synthetic, 6 classes, 12 features)**

| | Value |
|---|---|
| Test accuracy / macro F1 | **89.1%** / 0.892 (5-fold CV 90.5%) |
| Fusion proof (CV) | photo only 85.7%, form only 52.8%, **fused 90.5%** |
| Most important feature | spot score (permutation importance 0.277) |

**Real-photo model (DermNet test split: 6 acne, 13 eczema, 19 rosacea)**

| Model | Accuracy | Balanced accuracy | Macro F1 |
|---|---|---|---|
| Guess the majority class | 50.0% | 33.3% | 0.222 |
| Logistic Regression | 65.8% | 63.4% | 0.615 |
| **Random Forest** | 60.5% | **62.0%** | 0.592 |

The 5-fold CV balanced accuracy on all 151 photos was 55.4% ± 13.1%. These numbers are modest but honest: only 151 usable real photos, and simple colour and texture scores.

**H, before vs after** (`evaluate_dermnet.py`, neutral answers, so only the photo decides):

| Class | Called Healthy **before** | Called Healthy **after** |
|---|---|---|
| Acne | 11/12 (92%) | **7/35 (20%)** |
| Eczema | 21/30 (70%) | **10/50 (20%)** |
| Rosacea | 46/64 (72%) | **9/82 (11%)** |

69% of the acne photos (24/35) now get an acne result. The healthy studio portrait and one
selfie stay Healthy. The second selfie scores spot 90 and gets Acne Breakouts: the
detector circles a cluster of marks on one cheek, which are visible in the original photo.

**New limitations from Stage 6**

- Only 3 healthy reference faces anchor the calibration, and they differ in skin tone and camera from the DermNet patients.
- Under cool (blue) light, Gray-World leaves about 12 redness points of shift (the white paper leaves 0.2). The vision test now requires the correction to remove at least half the shift or leave under 5 points.
- DermNet images are copyrighted (© DermNet). They were used for internal evaluation only.
- Skin cancer classes (Actinic Keratosis, Basal Cell Carcinoma) are deliberately not diagnosed.
