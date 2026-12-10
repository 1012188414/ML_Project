# Results

Results of the runs reported in the paper, in the layout written by `run_all.py`.

    summary/        AP tables of the test set and the supplementary set rated inadequate (aggregate numbers only)
    predictions/    per-photo probabilities of every model
                      clinical_only/A.csv.gz
                      two_stage/<B|C1|C2>/<backbone>.csv.gz  (+ <backbone>_models.json: fusion LR coefficients)
                      end_to_end/<model_set>/<backbone>.csv.gz
    features/       cross-fitted image logits used by the two-stage fusion

`python src/evaluate.py` rebuilds `summary/` from `predictions/`.

| file | experiments |
|---|---|
| summary/ap_all.csv | AP and ROC-AUC of every model, backbone and test condition |
| summary/A1_clinical_only.csv | A1 |
| summary/A2_B1_C1_C2_clinical_gain.csv | A2, B1, C1, C2 |
| summary/B2_two_stage_vs_end_to_end.csv | B2 |
| summary/B3_B4_controls.csv | B3, B4 |
| summary/B5_B6_C4_feature_ablations.csv | B5, B6, C4 |
| summary/B7_mechanism.csv, summary/B7_loss_vs_gain.csv | B7 |
| summary/C3_two_by_two.csv | C3 |
| summary/sensitivity_fpr.csv | sensitivity and false-positive rate at a fixed threshold (Youden index on clean validation photos) |
| summary/inadequate_dataset.csv | supplementary set rated inadequate: photos, patients, DR-positive |
| summary/inadequate_clinical_gain.csv | supplementary set: image-only AP, fusion AP and clinical gain (B, C1, C2) |
| summary/inadequate_two_stage_vs_end_to_end.csv | supplementary set: two-stage minus end-to-end fusion AP |

Rows with `backbone = mean` average the five backbones. Every estimate `x` comes with a 95% confidence interval
(`x_ci_lo`, `x_ci_hi`) from a patient-level bootstrap with 5000 resamples shared by all models, so differences between
models are paired; the supplementary set has its own bootstrap over its patients. Condition `mean_single` / `mean_combined` averages the 8 single / 4 combined degradations.

Notes
* The B shuffle, missing-only and feature-ablation end-to-end models (B3–B6) were scored on the clean and the
  8 single-degradation test conditions only; every other model covers all 13 conditions.
* The end-to-end predictions under the 4 combined degradations were scored with the image-only and image + clinical
  networks of a second training run; their thresholds in `sensitivity_fpr.csv` come from the main run's validation
  photos, so the end-to-end sensitivity / false-positive rates under combined degradations are approximate.
* `predictions/` and `features/` contain BRSET image ids and labels and are excluded from the public repository
  (see `data/README.md`); `summary/` holds aggregate numbers only.
