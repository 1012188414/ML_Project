# Data

The photos and clinical records come from BRSET (Brazilian Multilabel Ophthalmological Dataset), distributed by
PhysioNet under a credentialed-access data use agreement. They are not included in this repository; request access
at https://physionet.org/content/brazilian-ophthalmological/ and download the dataset yourself.

Expected layout:

    data/
      brset_diabetic.csv
      brset_diabetic_inadequate.csv
      images/<image_id>.jpg

`brset_diabetic.csv` holds one row per photo of the diabetic patients with adequate image quality:

| column | meaning |
|---|---|
| image_id | BRSET image id (file name without `.jpg`) |
| patient_id | BRSET patient id |
| split | `train`, `val` or `test` (patient-level, no patient in two splits) |
| diabetic_retinopathy | label, 1 = DR (ICDR grade 1–4), 0 = no DR |
| age, sex, diabetes_duration_y, insulin, hypertension_record | clinical features (empty = missing) |
| fold | cross-fitting fold 0–3 for training photos, -1 otherwise |

`brset_diabetic_inadequate.csv` has the same columns for the supplementary test set: photos of diabetic patients
rated inadequate in BRSET, from patients outside train / val (split `inadequate`, fold -1). These photos are scored
on the clean photo only. The file is optional; without it the supplementary tables are skipped.

Run `python run_all.py --stages check` to verify the files, splits and folds.
