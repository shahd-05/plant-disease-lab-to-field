# Plant disease detection in field conditions — Reproducibility Pack (W10, test results W11)
Shahd, Julanar, Ahmed · AI Applications (CIFC.7.01) · Syrian Private University

Train on **PlantVillage** (lab photos), recognise the same 27 diseases on **PlantDoc** (field photos).
Final model **R06**: MobileNetV2 trained on PlantVillage (R04), then trained on PlantVillage + 270 labelled PlantDoc photos with L = L_source + 3 · L_target.
Strongest baseline **C1**: frozen ResNet18 features + Logistic Regression.

## Reproduce the main result (Colab, T4 GPU)
1. Open `reproduce.ipynb` in Colab and choose **Runtime → Change runtime type → T4 GPU**.
2. In the Files panel (`/content`), upload the pack ZIP **as it is** (`W10_…ReproPack.zip`, do not unzip it): the notebook's cell 0 unzips it.
   Already unzipped files, or a clone of this repository (`git clone https://github.com/shahd-05/plant-disease-lab-to-field`, tag `v1.1-W11`), work too.
   No Google Drive is needed; every path is relative.
3. Pick the length in `config.yaml` (run cell 0 once so the file appears, open it from the Files panel, edit, save):
   * `one_seed_run: true` — **the swap-test run, about 1 h**: seed 42 only, full epochs (R04 ≈ 30 min, R06 ≈ 12 min, C1 ≈ 10 min, data download ≈ 10 min). Your numbers are compared with the reported seed-42 numbers.
   * `quick_run: true` — pipeline check, **about 20 min**: seed 42, 1 epoch per stage, C1 on 80 photos per class. Its numbers are **not** expected to match; it shows that every step runs.
   * both `false` (as shipped) — full reproduction, **about 2.5–3 h**: 3 seeds (R04 ≈ 1.6 h, R06 ≈ 35 min, C1 ≈ 10 min, data ≈ 10 min).
4. **Runtime → Run all.** The notebook installs `requirements.txt`, downloads both datasets at the commits in `config.yaml`, reads the frozen splits, trains, scores and compares your numbers with the reported ones (last cell: YES / NO).

**Faster check (seconds, no training):** Section 5 of the notebook recomputes every reported number from the predictions in `results/predictions/`.

## Test results (W11, opened once on 2027-01-01)
The test sets were opened once, after R06 was fixed as the final model (`results/test/test_opened.txt`). PlantDoc field-test 1,242 photos; PlantVillage test 5,527 photos; mean ± sd over seeds 42, 43, 44.

| Run | Field-test macro-F1 | Accuracy | Diseased recall | Lab-test macro-F1 | Lab → field drop (points) |
|---|---|---|---|---|---|
| C0 majority class | 0.002 | 0.029 | 1.000 | 0.009 | 0.7 |
| C1 ResNet18 + LogReg | 0.176 | 0.186 | 0.837 | 0.954 | 77.9 |
| R04 lab only (+AdaBN) | 0.245 ± 0.016 | 0.265 | 0.874 | 0.987 | 74.2 |
| R05b Method 1 | 0.400 ± 0.012 | 0.417 | 0.897 | 0.899 | 49.9 |
| **R06 Method 2 (final)** | **0.411 ± 0.006** | **0.427** | **0.900** | 0.955 | 54.5 |

Paired bootstrap (1,000 resamples): R06 − R04 +16.5 points [14.4, 18.4]; R06 − C1 +23.5 [20.6, 25.9]; R06 − R05b +1.0 [0.1, 1.9], smaller than R05b's seed sd, so the two methods are read as equal in the field. Details, ablations, error categories, per-class and per-crop results: `results.md` and `results/test/`.

## Expected numbers (validation: field_score, 486 PlantDoc photos)
| Run | macro-F1, seeds 42 / 43 / 44 | mean ± sd | accuracy |
|---|---|---|---|
| **R06 (final)** | 0.418 / 0.448 / 0.426 | **0.431 ± 0.015** | 0.454 |
| R05b (Method 1, fine-tuning) | 0.408 / 0.428 / 0.420 | 0.419 ± 0.010 | 0.443 |
| R04 (before adaptation) | 0.258 / 0.247 / 0.247 | 0.250 ± 0.006 | 0.278 |
| C1 (baseline, deterministic: 1 run) | 0.210 | 0.210 ± 0 | 0.239 |

All rows: AdaBN statistics from field_stop (no labels), scored on the same 486 photos. R06 vs R04: +18.0 points; R06 vs C1: +22.1 points; R06 vs R05b: +1.2 points (inside the ±4.4-point margin, same level; R06 forgets the lab less: lab-val 0.948 vs 0.892).

**Pass:** your number lands within the reported ± sd (seed spread; at least ±0.01). The last cell of the notebook prints YES / NO.
Seeded runs on a T4 usually match to about three decimals; another GPU type should still land within ± sd.
The numbers above were trained before `torch.backends.cudnn.deterministic = True` was added to the seed cell, so a re-run can differ in the last decimals.

The swap test compares validation numbers only; the test results above come from the single W11 evaluation and are not re-run.

## Data
| | PlantVillage | PlantDoc |
|---|---|---|
| Source | github.com/spMohanty/PlantVillage-Dataset (folder `raw/color`) | github.com/pratikkayal/PlantDoc-Dataset (full images, not the cropped set) |
| Version | commit `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a` (5 Feb 2026) | commit `5467f6012d78d1c446145d5f582da6096f852ae8` (2 May 2021) |
| Downloaded | November 2026 (git clone in Colab) | November 2026 (git clone in Colab) |
| Licence | no licence file in the repository; cite Hughes & Salathé (2015), arXiv:1511.08060 | CC BY 4.0; cite Singh et al. (2020), CoDS-COMAD |
| Used | the 27 classes shared with PlantDoc | the 27 shared classes: field-validation 1,241 photos + field-test 1,242 photos (opened once in W11) |

`environment.json` records the commits that were actually cloned, the Python version, the GPU and the library versions.

## Splits (`splits/`, made once, never re-drawn)
* `pv_split.csv` — PlantVillage 70 / 15 / 15 train / val / test, stratified by class, seed 42 (W05).
* `plantdoc_split.csv` — PlantDoc 50 / 50 field-validation / field-test, stratified, seed 42 (W05).
* `field_adapt_split.csv` — field-validation (1,241) = **field_train** 270 (10 per class, used for training) + **field_stop** 485 (early stopping, every choice) + **field_score** 486 (reported scores only); fingerprint `9a86a202`.

## Files
| File | What it is |
|---|---|
| `reproduce.ipynb` | the code: data, seed, training of R04, R06 and C1, scores |
| `config.yaml` | every setting that changes a result (the notebook reads it) |
| `requirements.txt` | pinned library versions (`requirements_full_colab.txt`: the whole Colab environment) |
| `runs.csv` | every training run (run × seed), failures included |
| `results.md` | model and baseline, mean ± sd over 3 seeds |
| `results/` | `expected_results.csv` and the predictions of every run and seed |
| `setup.pdf` | experimental setup (report §3.4), hyperparameter table, swap-test result |
| `project_notebook/` | the full project notebook (W04–W11, including the test evaluation), for reference; not needed to reproduce |

No model weights are included: `reproduce.ipynb` trains them again.
