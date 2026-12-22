# DermNet evaluation (Stage 6)

All usable DermNet photos (a face was found), with neutral questionnaire answers, so only the photo drives the result. Source: DermNet (© DermNet), used for internal academic evaluation only.

## Is a skin condition still called "Healthy Skin"?

| Class | Usable photos before → after | Called Healthy before | Called Healthy after |
|---|---|---|---|
| Acne | 12 → 35 (of 125) | 11/12 (92%) | 7/35 (20%) |
| Eczema | 30 → 50 (of 125) | 21/30 (70%) | 10/50 (20%) |
| Rosacea | 64 → 82 (of 125) | 46/64 (72%) | 9/82 (11%) |

Acne photos now labelled as an acne condition (Acne Breakouts or Hormonal Acne): **24/35 (69%)**; spot safety rule used on 0 of them.

## Test split only (photos never used for calibration or the real-photo model)

| Class | Usable | Called Healthy | Acne-like result |
|---|---|---|---|
| Acne | 10 | 2 | 6 |
| Eczema | 14 | 4 | 9 |
| Rosacea | 21 | 3 | 16 |

## Healthy reference faces (should stay Healthy)

| Photo | Result | Spot score | Cheek redness |
|---|---|---|---|
| sample_portrait.jpg | Healthy Skin | 0 | 0 |
| IMG_0677.png | Healthy Skin | 27 | 34 |
| Profile pic.png | Acne Breakouts (Clogged Pores) | 90 | 27 |

## Real-photo model (Acne / Eczema / Rosacea from photo scores)

- Test split: accuracy 60.5%, balanced accuracy 62.0%, macro F1 0.592 (guessing: 33% balanced accuracy).
- 5-fold CV on all usable photos: balanced accuracy 55.4% ± 13.1%.
- Near-duplicate images removed: {'train_internal': 9, 'test_in_train': 5, 'test_internal': 2}.
- Figure: `reports/visual_model_confusion.png`.

## Calibration used

- **redness**: range [40.023, 69.799] (fitted: healthy 48.062 → 27, Rosacea 62.355 → 75)
- **roughness**: range [0.55, 4.1] (default (not fitted))
- **spots**: range [0.801, 2.314] (fitted: healthy 1.209 → 27, Acne 1.936 → 75)
- **darkness**: range [18.0, 58.0] (default (not fitted))
