# Clinical data and image degradation in diabetic retinopathy detection (BRSET)

CS 534 group project. We detect diabetic retinopathy (DR) from BRSET fundus photos and ask how much five
clinical features (age, sex, diabetes duration, insulin use, hypertension record) help when the photo is
degraded by Gaussian blur, downsampling, or both, and whether robust training changes that.

## Experiments

All experiments use the same patient-level split, five ImageNet backbones (ConvNeXt V2-Nano, DenseNet-169,
EfficientNet-B3, MobileNetV3-Large, PVT v2-B1; last block fine-tuned) and 4-fold cross-fitting. Test photos are
scored under 13 conditions: clean, blur σ 1/2/3/5, downsampling ×2/3/4/6, and the combined pairs
σ1+×2, σ2+×3, σ3+×4, σ5+×6. The metric is test-set average precision (AP) with 95% confidence intervals from a
patient-level bootstrap (5000 resamples shared by all models); sensitivity and false-positive rate are also reported
at a fixed threshold chosen on the clean validation photos.
A supplementary test set of 109 BRSET photos rated inadequate (68 diabetic patients, none in training or
validation) is scored once, without synthetic degradation, by the B, C1 and C2 image-only and fusion models.

Two fusion pipelines:
* **two-stage**: an image-only network gives a cross-fitted logit; a logistic regression combines it with the
  encoded clinical features (`src/extract_features.py`, `src/fit_fusion.py`);
* **end-to-end**: the image embedding and a small clinical encoder are trained jointly with an MLP head,
  adapted from Rispoli et al. (`src/end_to_end.py`, `RispoliNet` in `src/nets.py`).

| | Experiment | Two-stage setting | End-to-end model set |
|---|---|---|---|
| A1 | clinical only (LR, RF, XGBoost) | `predictions/clinical_only/A.csv.gz` | |
| A2 | image only, standard training | B `image` | `B_image` |
| B1 | image + clinical | B `image+all` | `B_clin` |
| B2 | two-stage vs end-to-end | B `image+all` | `B_clin` |
| B3 | clinical records shuffled between patients (10 repeats) | B `image+shuffled`, `image+shuffled_r1..9` | `B_shuf`, `B_shuf_r1..9` |
| B4 | missing indicators only | B `image+missing` | `B_missing_only` |
| B5 / B6 | add one feature / drop one feature | B `image+<f>` / `image+all-<f>` | `B_add_<f>` / `B_drop_<f>` |
| B7 | two-stage score decomposition | B `image`, `image+all` | |
| C1 | basic augmentation (flip, rotation, colour jitter) | C1 `image`, `image+all` | `C1_image`, `C1_clin` |
| C2 | basic + degradation augmentation | C2 `image`, `image+all` | `C2_image`, `C2_clin` |
| C3 | 2 × 2: standard / degradation-augmented × image / + clinical | B and C2 | B and C2 |
| C4 | add one / drop one feature under C1 and C2 | C1, C2 `image+<f>` / `image+all-<f>` | `C1_add_<f>`, `C2_drop_<f>`, ... |
| Supplement | photos rated inadequate: image only, image + clinical, two-stage vs end-to-end | B, C1, C2 `image`, `image+all` | `B/C1/C2_image`, `B/C1/C2_clin` |

## Repository layout

    run_all.py              runs every stage below
    src/
      common.py             settings, experiment definitions, clinical preprocessing
      dr_paths.py           folder locations
      check_data.py         stage check
      degrade.py            blur / downsampling (also combined)
      build_cache.py        stage cache: resized photos and pre-degraded test photos
      nets.py               datasets, DRNet (image-only network), RispoliNet (end-to-end network)
      train.py              training protocol shared by every network
      extract_features.py   cross-fitted image logits for the two-stage fusion
      fit_fusion.py         clinical-only models and two-stage LR fusion
      end_to_end.py         end-to-end training and scoring
      evaluate.py           AP of every model and the report tables
    data/README.md          how to obtain the data
    results/                results of the reported runs

## Setup

    pip install -r requirements.txt

Python 3.11+ and a CUDA GPU are recommended. The ImageNet weights are downloaded by `timm` on first use.
See `data/README.md` for the dataset (BRSET is credentialed-access data and is not included).

## Running

    python run_all.py                                    # everything
    python run_all.py --stages check cache clinical      # one or more stages
    python run_all.py --stages two_stage --backbones convnextv2_nano
    python run_all.py --smoke --no-pretrained --device cpu   # quick test on a few photos

Stages: `check`, `cache`, `clinical`, `two_stage`, `end_to_end`, `evaluate`. Finished networks, features and
predictions are skipped, so an interrupted run resumes with the same command.

Outputs:

    weights/trained/two_stage/<model_set>/<backbone>/fold<k>/best.pt
    weights/trained/end_to_end/<model_set>/<backbone>/fold<k>/best.pt
    results/features/<experiment>/<backbone>.npz
    results/predictions/{clinical_only,two_stage,end_to_end}/...
    results/summary/*.csv           tables named after the experiments (A1, A2_B1_C1_C2, B2, ..., C3)

The results of the reported runs are included in `results/` (see `results/README.md`).
