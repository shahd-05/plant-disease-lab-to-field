# Results (W10): final model and baselines

Validation only: **field_score** = 486 PlantDoc photos never used for any choice (AdaBN statistics from field_stop, no labels). The test results are in the section "Test results (W11)" below.

| Run | Seeds | macro-F1 per seed | macro-F1 mean ± sd | Accuracy | Diseased recall | Lab-val macro-F1 |
|---|---|---|---|---|---|---|
| C1 · strongest baseline (frozen ResNet18 + Logistic Regression) | 1 | 0.210 | 0.210 ± 0 (deterministic, 1 run) | 0.239 | 0.846 | 0.956 |
| R04 · MobileNetV2 trained on PlantVillage only (+ AdaBN) | 3 | 0.258 / 0.247 / 0.247 | 0.250 ± 0.006 | 0.278 | 0.854 | 0.987 |
| R05b · Method 1: fine-tuning on 270 field photos | 3 | 0.408 / 0.428 / 0.420 | 0.419 ± 0.010 | 0.443 | 0.903 | 0.892 |
| **R06 · Method 2 (final): joint training, λ = 3** | 3 | 0.418 / 0.448 / 0.426 | 0.431 ± 0.015 | 0.454 | 0.916 | 0.948 |

* R06 vs R04: **+18.0 points** macro-F1 (larger than the seed spread and the 95% margin); R06 vs C1: **+22.1 points** (larger than them). Seed spread 1.5 points, 95% margin ±4.4 points on 486 photos.
* R06 vs R05b: +1.2 points on the field (NOT larger than the margin); lab-val F1 +5.6 points (less forgetting). R06 was chosen on field_stop and the lab score, before W11.
* Seeds 42, 43, 44 (the same list for every run). The models were trained before `torch.backends.cudnn.deterministic = True` was added, so a re-run can differ in the last decimals.
* Every number here is recomputed from `results/predictions/` by section 5 of `reproduce.ipynb`.


# Test results (W11)
Opened once on 2027-01-01 13:55, after R06 (λ = 3) was fixed (`results/test/test_opened.txt`). Field-test: 1,242 PlantDoc photos; lab test: 5,527 PlantVillage photos. Nothing was retrained or re-chosen after opening.

| Run | Field-test macro-F1 | 95% CI | Accuracy | Diseased recall | Lab-test macro-F1 | Drop (points) | Validation macro-F1 |
|---|---|---|---|---|---|---|---|
| C0 majority class | 0.002 | — | 0.029 | 1.000* | 0.009 | 0.7 | — |
| C1 ResNet18 + LogReg | 0.176 | [0.155, 0.194] | 0.186 | 0.837 | 0.954 | 77.9 | 0.210 |
| R04 lab only (+AdaBN) | 0.245 ± 0.016 | [0.225, 0.265] | 0.265 | 0.874 | 0.987 | 74.2 | 0.250 |
| R05b Method 1 | 0.400 ± 0.012 | [0.375, 0.419] | 0.417 | 0.897 | 0.899 | 49.9 | 0.419 |
| **R06 Method 2 (final)** | **0.411 ± 0.006** | [0.385, 0.429] | **0.427** | **0.900** | 0.955 | 54.5 | 0.431 |

*C0 predicts one disease for every photo, so every diseased photo counts as found.

* W07 objective (C1 field-validation 0.205 + 5 points = 0.255): met, 0.411.
* Paired bootstrap, R06 minus: R04 +16.5 points [14.4, 18.4], C1 +23.5 [20.6, 25.9], R05b +1.0 [0.1, 1.9] (p = 0.028; resamples photos, not seeds; smaller than R05b's seed sd 1.2 → same level in the field; R06 keeps 5.6 more lab points).
* Every model lost 0.5–3.4 points from validation to test; the ranking did not change.

**Ablations (test, no retraining):** R04 without AdaBN 0.207 → + AdaBN 0.245 → + 270 field photos (R05b) 0.400 → + lab photos in every step (R06) 0.411. λ = 0.3 / 1 / 3 (seed 42): field 0.376 / 0.401 / 0.417, lab 0.982 / 0.968 / 0.945.

**Errors of R06** (712 of 1,242 photos wrong per seed): wrong crop, diseased 27.6% · right crop, wrong disease 26.3% · wrong crop, healthy 23.3% · missed disease 11.6% · false alarm 11.3%. Largest confusion: Corn Northern Leaf Blight → Gray leaf spot (62, 3 seeds together).

**Efficiency:** 2.26 M parameters, 9.3 MB, 23.4 ms / photo on CPU, 5.3 ms on a T4.

Files in `results/test/`: main_results, bootstrap_paired, ablations, error_categories, per_class_R06, per_crop_R06, efficiency (CSV), confusion_matrix_R06.png, gradcam_R06.png.
