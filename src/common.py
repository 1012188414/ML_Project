"""Shared settings and helpers.

Every script imports its controls from this one file (folds, training protocol, degradations, experiment
definitions), so the experiments cannot drift apart. Change a setting here and it changes everywhere.
"""
import hashlib

import numpy as np
import pandas as pd

from dr_paths import (ROOT, DATA, IMAGES, DIABETIC_CSV, INADEQUATE_CSV, WEIGHTS, HF_CACHE, SMOKE, NO_PRETRAINED,  # noqa: F401
                      RESULTS, CACHE, MODELS_DIR, FEATURES_DIR, PREDICTIONS_DIR, SUMMARY_DIR, LOG_DIR)

# ---------------------------------------------------------------- data
SEED = 42
FOLDS = 4                                   # cross-fitting folds (column `fold` of brset_diabetic.csv)
TARGET = 'diabetic_retinopathy'
CLINICAL_CONTINUOUS = ['age', 'diabetes_duration_y']
CLINICAL_BINARY = ['sex', 'insulin', 'hypertension_record']
CLINICAL = ['age', 'sex', 'diabetes_duration_y', 'insulin', 'hypertension_record']

# ---------------------------------------------------------------- backbones (fine-tune the last block only)
BACKBONES = {
    'convnextv2_nano': 'convnextv2_nano.fcmae_ft_in1k',
    'densenet169': 'densenet169.tv_in1k',
    'efficientnet_b3': 'efficientnet_b3.ra2_in1k',
    'mobilenetv3_large_150d': 'mobilenetv3_large_150d.ra4_e3600_r256_in1k',
    'pvt_v2_b1': 'pvt_v2_b1.in1k',
}
UNFREEZE = {   # last repeated block of each network + the final normalisation layer
    'convnextv2_nano': ['stages.3.blocks.1', 'head.norm'],
    'densenet169': ['features.denseblock4.denselayer32', 'features.norm5'],
    'efficientnet_b3': ['blocks.6.1', 'bn2'],
    'mobilenetv3_large_150d': ['blocks.5.3'],
    'pvt_v2_b1': ['stages.3.blocks.1', 'stages.3.norm'],
}

# ---------------------------------------------------------------- training protocol (identical for every network)
IMAGE_SIZE = 64 if SMOKE else 384
EMBEDDING_SIZE = 256
BATCH_SIZE = 8 if SMOKE else 32
EPOCHS = 2 if SMOKE else 30            # upper limit; early stopping normally ends training sooner
WARMUP_EPOCHS = 1 if SMOKE else 2      # head-only epochs before the last block is unfrozen
PATIENCE = 1 if SMOKE else 6
MIN_AP_GAIN = 0.005                    # a validation-AP gain smaller than this does not reset patience
ENCODER_LR = 1e-4
HEAD_LR = 1e-3
WEIGHT_DECAY = 1e-4

# ---------------------------------------------------------------- degradations
AUG_PROB = 0.5                         # robust training: probability that a training photo is degraded
BLUR_SIGMA = (0.5, 5.0)                # Gaussian blur sigma (px at 384 px), sampled uniformly
DOWN_FACTOR = (1.5, 6.0)               # down- then up-sampling factor, sampled uniformly
TRAIN_COPIES = 2                       # two-stage fusion with robust models: degraded copies per training photo
CLEAN_WEIGHT = 0.5                     # weights per training photo: clean 0.5 + 2 copies x 0.25 = 1, so every photo
COPY_WEIGHT = 0.25                     # counts once (same LR regularisation as B / C1) and clean : degraded = 1 : 1

SINGLE_CONDITIONS = ['blur_s1', 'blur_s2', 'blur_s3', 'blur_s5', 'down_x2', 'down_x3', 'down_x4', 'down_x6']
COMBINED_CONDITIONS = ['blur_s1+down_x2', 'blur_s2+down_x3', 'blur_s3+down_x4', 'blur_s5+down_x6']
TEST_CONDITIONS = ['clean'] + SINGLE_CONDITIONS + COMBINED_CONDITIONS

# ---------------------------------------------------------------- fusion
LR_C = 1.0                             # fusion LR: L2, C = 1, balanced class weights, no tuning
SHUFFLE_REPEATS = 10                   # negative control: number of clinical permutations
BOOTSTRAP = 200 if SMOKE else 5000     # patient-level bootstrap resamples (same draws for every model)
CI_LEVEL = 95

# ---------------------------------------------------------------- experiments
# Each model set = one kind of network, trained for every backbone x fold.
#   clinical: none | real | shuffled (negative control: clinical vectors exchanged between patients)
#   aug:      none | basic (flip, rotation, colour jitter) | both (basic + random blur / downsampling)
EXPERIMENTS = {'B': 'none', 'C1': 'basic', 'C2': 'both'}
END_TO_END_ARCHITECTURE = 'rispoli_mlp'

TWO_STAGE_SETS = {f'{e}_image': dict(experiment=e, setting='image', clinical='none', aug=a)
                  for e, a in EXPERIMENTS.items()}


def _end_to_end_sets():
    sets = {}
    for e, a in EXPERIMENTS.items():
        base = dict(experiment=e, clinical='real', aug=a, architecture=END_TO_END_ARCHITECTURE)
        sets[f'{e}_image'] = {**base, 'setting': 'image', 'clinical': 'none'}
        sets[f'{e}_clin'] = {**base, 'setting': 'image+all'}
    base = sets['B_clin']
    for r in range(SHUFFLE_REPEATS):
        name = 'B_shuf' if r == 0 else f'B_shuf_r{r}'
        sets[name] = {**base, 'setting': 'image+shuffled' if r == 0 else f'image+shuffled_r{r}',
                      'clinical': 'shuffled', 'shuffle_repeat': r}
    sets['B_missing_only'] = {**base, 'setting': 'image+missing', 'ablation': 'missing-only', 'feature': None}
    for e in EXPERIMENTS:
        for f in CLINICAL:
            sets[f'{e}_add_{f}'] = {**sets[f'{e}_clin'], 'setting': f'image+{f}', 'ablation': 'add-one', 'feature': f}
            sets[f'{e}_drop_{f}'] = {**sets[f'{e}_clin'], 'setting': f'image+all-{f}', 'ablation': 'drop-one',
                                     'feature': f}
    return sets


END_TO_END_SETS = _end_to_end_sets()
MODEL_SETS = {'two_stage': TWO_STAGE_SETS, 'end_to_end': END_TO_END_SETS}


def eval_conditions(split):
    """Conditions under which the photos of a split are scored."""
    return TEST_CONDITIONS if split == 'test' else ['clean']


def degradation_family(aug):
    return 'both' if aug == 'both' else None


def uses_basic_aug(aug):
    return aug != 'none'


def model_dir(pipeline, model_set, backbone, fold):
    return MODELS_DIR / pipeline / model_set / backbone / f'fold{fold}'


def stable_seed(*parts):
    return int(hashlib.md5('|'.join(map(str, parts)).encode()).hexdigest()[:8], 16)


# ---------------------------------------------------------------- data loading
def load_table():
    """All photos with split, fold, label and clinical features (one row per photo, sorted by image_id); the photos
    rated inadequate, if present, form the split `inadequate` and are scored on the clean photo only."""
    dtype = {'image_id': str, 'patient_id': str, 'split': str}
    frame = pd.read_csv(DIABETIC_CSV, dtype=dtype)
    if INADEQUATE_CSV.is_file():
        frame = pd.concat([frame, pd.read_csv(INADEQUATE_CSV, dtype=dtype)], ignore_index=True)
    frame['fold'] = frame['fold'].astype(int)
    frame[TARGET] = frame[TARGET].astype(int)
    for c in CLINICAL:
        frame[c] = pd.to_numeric(frame[c], errors='raise').astype(float)
    if frame.image_id.duplicated().any():
        raise ValueError('Repeated image_id in the dataset CSV.')
    frame = resolve_conflicts(frame)
    if SMOKE:  # three photos per split x fold x class
        frame = pd.concat([g.sample(min(len(g), 3), random_state=SEED)
                           for _, g in frame.groupby(['split', 'fold', TARGET])])
    return frame.sort_values('image_id').reset_index(drop=True)


AGE_TOLERANCE = 3   # years; photos of one patient whose ages differ by more cannot all be right


def clinical_conflicts(frame):
    """Patients whose records contradict each other in BRSET itself: sex that differs between photos, or ages
    more than AGE_TOLERANCE years apart. Returns {field: [patient_id, ...]}."""
    grouped = frame.groupby('patient_id')
    sex = grouped.sex.nunique()
    age = grouped.age.agg(lambda a: a.max() - a.min())
    return {'sex': sorted(sex[sex > 1].index), 'age': sorted(age[age > AGE_TOLERANCE].index)}


def resolve_conflicts(frame):
    """Pre-specified rule: a field that contradicts itself within a patient is set to missing for all of that
    patient's photos (it is then imputed and flagged by the missing indicator, like any other missing value)."""
    frame = frame.copy()
    for field, patients in clinical_conflicts(frame).items():
        frame.loc[frame.patient_id.isin(patients), field] = np.nan
    return frame


def shuffled_clinical(frame, seed=SEED, repeat=0):
    """Negative control: every patient receives another patient's whole clinical vector (permutation number `repeat` of
    patients within each split), so the features keep their distribution but carry no information about
    this patient."""
    out = frame.copy()
    for split, part in frame.groupby('split'):
        rng = np.random.default_rng(stable_seed('shuffle', seed, split, repeat))   # one fixed permutation per split
        first = part.drop_duplicates('patient_id').set_index('patient_id')[CLINICAL].sort_index()
        patients = first.index.to_numpy()
        donor = dict(zip(patients, rng.permutation(patients)))
        out.loc[part.index, CLINICAL] = first.loc[part.patient_id.map(donor).to_numpy()].to_numpy()
    return out


class ClinicalEncoder:
    """Clinical preprocessing shared by both fusion pipelines, fitted on training photos only: median /
    most-frequent imputation, standardisation of continuous features, and a missing-value indicator for every
    feature with missing values in the training data. The fitted state is saved with each model."""

    def __init__(self, state=None):
        self.state = state

    def fit(self, frame):
        cols = {c: frame[c].to_numpy(dtype=float) for c in CLINICAL}
        median = {c: float(np.nanmedian(cols[c])) if np.isfinite(cols[c]).any() else 0.0 for c in CLINICAL_CONTINUOUS}
        filled = {c: np.where(np.isnan(cols[c]), median[c], cols[c]) for c in CLINICAL_CONTINUOUS}
        mode = {}
        for c in CLINICAL_BINARY:
            values = cols[c][~np.isnan(cols[c])].astype(int)
            mode[c] = float(np.bincount(values).argmax()) if len(values) else 0.0
        self.state = {
            'median': median, 'mode': mode,
            'mean': {c: float(filled[c].mean()) for c in CLINICAL_CONTINUOUS},
            'std': {c: float(filled[c].std() or 1.0) for c in CLINICAL_CONTINUOUS},
            'indicators': [c for c in CLINICAL if np.isnan(cols[c]).any()],
        }
        return self

    @property
    def names(self):
        return CLINICAL_CONTINUOUS + CLINICAL_BINARY + [f'{c}_missing' for c in self.state['indicators']]

    def transform(self, frame, columns=None):
        st, parts = self.state, []
        for c in CLINICAL_CONTINUOUS:
            v = frame[c].to_numpy(dtype=float)
            parts.append((np.where(np.isnan(v), st['median'][c], v) - st['mean'][c]) / st['std'][c])
        for c in CLINICAL_BINARY:
            v = frame[c].to_numpy(dtype=float)
            parts.append(np.where(np.isnan(v), st['mode'][c], v))
        for c in st['indicators']:
            parts.append(np.isnan(frame[c].to_numpy(dtype=float)).astype(float))
        out = np.stack(parts, axis=1).astype(np.float32)
        if columns is not None:
            out = out[:, [self.names.index(n) for n in columns]]
        return out

    def columns_for(self, features):
        """Positions of the encoded columns that belong to the given raw clinical features."""
        return [i for i, n in enumerate(self.names) if n in features or n.replace('_missing', '') in features]


def selected_columns(names, spec):
    family, feature = spec.get('ablation'), spec.get('feature')
    if family is None:
        selected = list(names)
    elif family == 'missing-only':
        selected = [n for n in names if n.endswith('_missing')]
    else:
        selected = [n for n in names if (n.removesuffix('_missing') == feature) == (family == 'add-one')]
    if not selected:
        raise ValueError(f'No eligible clinical columns for {spec}.')
    return selected


# ---------------------------------------------------------------- metrics
def average_precision(y, s):
    """Step-wise AP with ties grouped (same definition as sklearn.metrics.average_precision_score)."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    if y.min() == y.max():
        return float('nan')
    order = np.argsort(-s, kind='mergesort')
    y, s = y[order], s[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(y)[last]
    precision = tp / (last + 1)
    recall = tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def youden_threshold(y, p):
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    j[~np.isfinite(thr)] = -np.inf
    return float(thr[np.argmax(j)])


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))
