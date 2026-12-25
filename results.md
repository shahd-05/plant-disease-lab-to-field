# Results (W10): final model and baselines

Validation only: **field_score** = 486 PlantDoc photos never used for any choice (AdaBN statistics from field_stop, no labels). The PlantDoc field-test and the PlantVillage test stay locked until W11; this file is updated with the test results then.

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
