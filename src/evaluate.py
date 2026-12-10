"""Test-set AP (and ROC-AUC) of every saved prediction file, and the tables of the report, with 95% confidence
intervals from one shared patient-level bootstrap (a resampled patient brings all of his or her photos; every model
and condition uses the same draws, so differences between models are paired).

Output in results/summary/ (backbone = mean: average over the backbones; every estimate x has columns x_ci_lo, x_ci_hi;
condition mean_single / mean_combined: average over the 8 single / 4 combined degradations):
  ap_all.csv                       AP and ROC-AUC per pipeline, experiment, backbone, setting, condition
  A1_clinical_only.csv             clinical-only LR / RF / XGBoost
  A2_B1_C1_C2_clinical_gain.csv    image only, image + clinical, the clinical gain, and gain minus the clean-photo gain
  B2_two_stage_vs_end_to_end.csv   P2 = AP(two-stage image+all) - AP(end-to-end image+all)
  B3_B4_controls.csv               gain with real, shuffled (mean of SHUFFLE_REPEATS) and missing-only records
  B5_B6_C4_feature_ablations.csv   add-one = AP(image + feature) - AP(image); drop-one = AP(image+all) - AP(image+all - feature)
  B7_mechanism.csv                 two-stage score decomposition: image-term separation d, clinical share of variance
  B7_loss_vs_gain.csv              image AP loss vs clinical gain over the single degradations (backbone means)
  C3_two_by_two.csv                standard / degradation-augmented training x image only / + clinical
  sensitivity_fpr.csv              sensitivity and false-positive rate at a fixed threshold (Youden index on the clean
                                   validation photos, one per model), image only vs image + clinical
  inadequate_dataset.csv           photos, patients and DR-positive counts of the photos rated inadequate
  inadequate_clinical_gain.csv     on those photos (clean, own patient-level bootstrap): image only, image + clinical,
                                   clinical gain
  inadequate_two_stage_vs_end_to_end.csv
                                   on those photos: AP(two-stage image+all) - AP(end-to-end image+all)
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import common as C

COLUMNS = ['pipeline', 'experiment', 'backbone', 'setting', 'classifier', 'image_id', 'patient_id', 'eval_set',
           'condition', 'y', 'prob'] + [f'prob_f{k}' for k in range(C.FOLDS)]
KEYS = ['pipeline', 'experiment', 'backbone', 'setting', 'classifier', 'condition']
CLASSIFIER = {'two_stage': 'lr', 'end_to_end': 'joint'}
POOLED = {'mean_single': C.SINGLE_CONDITIONS, 'mean_combined': C.COMBINED_CONDITIONS}
TABLE_CONDITIONS = C.TEST_CONDITIONS + list(POOLED)
TAILS = [(100 - C.CI_LEVEL) / 2, 100 - (100 - C.CI_LEVEL) / 2]
EPS = 1e-6


def read(path):
    frame = pd.read_csv(path, dtype={'image_id': str, 'patient_id': str}, usecols=lambda c: c in COLUMNS)
    return frame[frame.eval_set.isin(['test', 'inadequate']) | ((frame.eval_set == 'val') & (frame.condition == 'clean'))]


def load_predictions():
    paths = sorted((C.PREDICTIONS_DIR / 'two_stage').glob('*/*.csv.gz'))
    paths += sorted((C.PREDICTIONS_DIR / 'end_to_end').glob('*/*.csv.gz'))
    clinical = C.PREDICTIONS_DIR / 'clinical_only' / 'A.csv.gz'
    if clinical.is_file():
        paths.append(clinical)
    if not paths:
        raise SystemExit(f'No predictions in {C.PREDICTIONS_DIR}')
    return pd.concat([read(p) for p in paths], ignore_index=True)


class Bootstrap:
    def __init__(self, pred):
        photos = pred[['image_id', 'patient_id']].drop_duplicates('image_id').sort_values('image_id')
        codes, patients = pd.factorize(photos.patient_id)
        rng = np.random.default_rng(C.SEED)
        draws = rng.integers(0, len(patients), size=(C.BOOTSTRAP, len(patients)))
        counts = np.stack([np.bincount(d, minlength=len(patients)) for d in draws]).astype(np.float32)
        self.weights = counts[:, codes]
        self.column = pd.Series(np.arange(len(photos)), index=photos.image_id.to_numpy())

    def take(self, image_ids):
        return self.weights[:, self.column.reindex(image_ids).to_numpy()]


def weighted_ap(y, s, w):
    order = np.argsort(-s, kind='mergesort')
    y, s, w = y[order], s[order], w[:, order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(w * y, axis=1)[:, last]
    seen = np.cumsum(w, axis=1)[:, last]
    precision = np.divide(tp, seen, out=np.zeros_like(tp), where=seen > 0)
    with np.errstate(invalid='ignore', divide='ignore'):
        recall = tp / tp[:, -1:]
    return np.sum(np.diff(np.c_[np.zeros(len(w)), recall], axis=1) * precision, axis=1)


def ci(draws):
    lo, hi = np.nanpercentile(draws, TAILS)
    return float(lo), float(hi)


class Rates:
    def __init__(self, pred, val, boot):
        self.point, self.draws = {}, {}
        thresholds = {key[:5]: C.youden_threshold(g.y.to_numpy(), g.prob.to_numpy(float))
                      for key, g in val.groupby(KEYS[:5], sort=False)}
        for key, g in pred.groupby(KEYS, sort=False):
            if key[:5] not in thresholds:
                continue
            y = g.y.to_numpy()
            flag = (g.prob.to_numpy(float) >= thresholds[key[:5]]).astype(float)
            w = boot.take(g.image_id)
            for metric, group in (('sensitivity', y == 1), ('fpr', y == 0)):
                self.point[key + (metric,)] = float(flag[group].mean())
                self.draws[key + (metric,)] = (w[:, group] * flag[group]).sum(axis=1) / w[:, group].sum(axis=1)

    def view(self, metric):
        rates = self

        class View(AP):
            def __init__(self):
                self.point = {k[:-1]: v for k, v in rates.point.items() if k[-1] == metric}
                self.draws = {k[:-1]: v for k, v in rates.draws.items() if k[-1] == metric}
        return View()


class AP:
    def __init__(self, pred, boot):
        self.point, self.draws, self.auc = {}, {}, {}
        for key, g in pred.groupby(KEYS, sort=False):
            y, s = g.y.to_numpy(), g.prob.to_numpy(float)
            self.point[key] = C.average_precision(y, s)
            self.auc[key] = float(roc_auc_score(y, s))
            self.draws[key] = weighted_ap(y, s, boot.take(g.image_id))

    def get(self, pipeline, experiment, backbone, setting, condition, draws):
        if condition in POOLED:
            return np.mean([self.get(pipeline, experiment, backbone, setting, c, draws) for c in POOLED[condition]], axis=0)
        key = (pipeline, experiment, backbone, setting, CLASSIFIER[pipeline], condition)
        store = self.draws if draws else self.point
        if key not in store:
            raise KeyError(key)
        return store[key]

    def getter(self, ident, backbone, draws):
        def g(setting, **override):
            x = {**ident, **override}
            return self.get(x['pipeline'], x['experiment'], backbone, setting, x['condition'], draws)
        return g


def estimate_columns(row, point, draws):
    for name in point:
        row[name] = point[name]
        row[f'{name}_ci_lo'], row[f'{name}_ci_hi'] = ci(draws[name])
    return row


def table(ap, idents, quantities):
    rows = []
    for ident in idents:
        points, draws = [], []
        for backbone in C.BACKBONES:
            try:
                p = {q: f(ap.getter(ident, backbone, False)) for q, f in quantities.items()}
                d = {q: f(ap.getter(ident, backbone, True)) for q, f in quantities.items()}
            except KeyError:
                continue
            rows.append(estimate_columns({**ident, 'backbone': backbone}, p, d))
            points.append(p)
            draws.append(d)
        if len(points) == len(C.BACKBONES):
            p = {q: float(np.mean([x[q] for x in points])) for q in quantities}
            d = {q: np.mean([x[q] for x in draws], axis=0) for q in quantities}
            rows.append(estimate_columns({**ident, 'backbone': 'mean'}, p, d))
    return ordered(pd.DataFrame(rows))


def ordered(frame):
    order = {c: i for i, c in enumerate(TABLE_CONDITIONS)}
    backbones = {b: i for i, b in enumerate([*C.BACKBONES, 'mean'])}
    keys = [k for k in ['pipeline', 'experiment', 'feature', 'backbone', 'condition'] if k in frame]
    return frame.sort_values(keys, key=lambda s: s.map(order) if s.name == 'condition'
                             else s.map(backbones) if s.name == 'backbone' else s).reset_index(drop=True)


def idents(**levels):
    names = list(levels)
    grid = [dict()]
    for name in names:
        grid = [{**g, name: v} for g in grid for v in levels[name]]
    return grid


PIPELINES = ['two_stage', 'end_to_end']


def clinical_gain(ap):
    return table(ap, idents(pipeline=PIPELINES, experiment=list(C.EXPERIMENTS), condition=TABLE_CONDITIONS), {
        'ap_image': lambda g: g('image'),
        'ap_fusion': lambda g: g('image+all'),
        'clinical_gain': lambda g: g('image+all') - g('image'),
        'gain_minus_clean_gain': lambda g: (g('image+all') - g('image')) - (g('image+all', condition='clean') - g('image', condition='clean')),
    })


def pipeline_comparison(ap):
    return table(ap, idents(pipeline=['two_stage'], experiment=list(C.EXPERIMENTS), condition=TABLE_CONDITIONS), {
        'two_stage_fusion': lambda g: g('image+all'),
        'end_to_end_fusion': lambda g: g('image+all', pipeline='end_to_end'),
        'P2': lambda g: g('image+all') - g('image+all', pipeline='end_to_end'),
    }).drop(columns='pipeline')


def controls(ap):
    shuffled = ['image+shuffled' if r == 0 else f'image+shuffled_r{r}' for r in range(C.SHUFFLE_REPEATS)]
    mean_shuffled = lambda g: np.mean([g(s) for s in shuffled], axis=0)
    return table(ap, idents(pipeline=PIPELINES, experiment=['B'], condition=TABLE_CONDITIONS), {
        'gain_real': lambda g: g('image+all') - g('image'),
        'gain_shuffled': lambda g: mean_shuffled(g) - g('image'),
        'real_minus_shuffled': lambda g: g('image+all') - mean_shuffled(g),
        'gain_missing_only': lambda g: g('image+missing') - g('image'),
    })


def feature_ablations(ap):
    frames = []
    for feature in C.CLINICAL:
        frames.append(table(ap, idents(pipeline=PIPELINES, experiment=list(C.EXPERIMENTS), feature=[feature],
                                       condition=TABLE_CONDITIONS), {
            'add_one': lambda g, f=feature: g(f'image+{f}') - g('image'),
            'drop_one': lambda g, f=feature: g('image+all') - g(f'image+all-{f}'),
        }))
    return ordered(pd.concat(frames, ignore_index=True))


def two_by_two(ap):
    return table(ap, idents(pipeline=PIPELINES, experiment=['B'], condition=TABLE_CONDITIONS), {
        'image_standard': lambda g: g('image'),
        'image_robust': lambda g: g('image', experiment='C2'),
        'fusion_standard': lambda g: g('image+all'),
        'fusion_robust': lambda g: g('image+all', experiment='C2'),
        'robust_training_gain': lambda g: g('image', experiment='C2') - g('image'),
        'both': lambda g: g('image+all', experiment='C2') - g('image'),
        'interaction': lambda g: (g('image+all', experiment='C2') - g('image', experiment='C2')) - (g('image+all') - g('image')),
    }).drop(columns='experiment')


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def weighted_stats(y, image_term, clinical_term, w):
    def moments(x, mask):
        ww = w * mask
        n = ww.sum(axis=1)
        mean = (ww * x).sum(axis=1) / n
        var = (ww * (x - mean[:, None]) ** 2).sum(axis=1) / (n - 1)
        return mean, var
    pos, neg, every = (y == 1).astype(float), (y == 0).astype(float), np.ones_like(y, dtype=float)
    m1, v1 = moments(image_term, pos)
    m0, v0 = moments(image_term, neg)
    _, vi = moments(image_term, every)
    _, vc = moments(clinical_term, every)
    return (m1 - m0) / np.sqrt((v1 + v0) / 2), vc / (vc + vi)


def mechanism(pred, ap, boot):
    """The two-stage fusion logit splits exactly into image term = coef_image * z and clinical term = everything
    else (constant for a photo, because the clinical features do not change with degradation)."""
    quantities = ['ap_image', 'ap_fusion', 'clinical_gain', 'image_term_separation_d', 'clinical_share_of_variance']
    cells = {}
    two_stage = pred[(pred.pipeline == 'two_stage') & pred.setting.isin(['image', 'image+all'])]
    for (experiment, backbone), data in two_stage.groupby(['experiment', 'backbone']):
        models = json.loads((C.PREDICTIONS_DIR / 'two_stage' / experiment / f'{backbone}_models.json').read_text())
        c_img = models['lr:image']['coefficients']['image_logit']
        b_img = models['lr:image']['intercept']
        c_fus = models['lr:image+all']['coefficients']['image_logit']
        key = ['condition', 'image_id']
        img = data[data.setting == 'image'].set_index(key).sort_index()
        fus = data[data.setting == 'image+all'].set_index(key).sort_index()
        z = np.stack([(logit(img[f'prob_f{k}']) - b_img) / c_img for k in range(C.FOLDS)], axis=1)
        clinical = np.stack([logit(fus[f'prob_f{k}']) for k in range(C.FOLDS)], axis=1) - c_fus * z
        frame = pd.DataFrame({'y': img.y.to_numpy(), 'image_term': c_fus * z.mean(axis=1),
                              'clinical_term': clinical.mean(axis=1)}, index=img.index).reset_index()
        for condition, g in frame.groupby('condition'):
            y, ti, tc = g.y.to_numpy(), g.image_term.to_numpy(), g.clinical_term.to_numpy()
            ones = np.ones((1, len(y)))
            d_point, share_point = weighted_stats(y, ti, tc, ones)
            d_draws, share_draws = weighted_stats(y, ti, tc, boot.take(g.image_id))
            get = lambda s, draws: ap.get('two_stage', experiment, backbone, s, condition, draws)
            cells[(experiment, backbone, condition)] = (
                {'ap_image': get('image', False), 'ap_fusion': get('image+all', False),
                 'clinical_gain': get('image+all', False) - get('image', False),
                 'image_term_separation_d': float(d_point[0]), 'clinical_share_of_variance': float(share_point[0])},
                {'ap_image': get('image', True), 'ap_fusion': get('image+all', True),
                 'clinical_gain': get('image+all', True) - get('image', True),
                 'image_term_separation_d': d_draws, 'clinical_share_of_variance': share_draws})
    rows = []
    for experiment in C.EXPERIMENTS:
        for condition in C.TEST_CONDITIONS:
            found = [cells[(experiment, b, condition)] for b in C.BACKBONES if (experiment, b, condition) in cells]
            for b in C.BACKBONES:
                if (experiment, b, condition) in cells:
                    p, d = cells[(experiment, b, condition)]
                    rows.append(estimate_columns({'experiment': experiment, 'condition': condition, 'backbone': b}, p, d))
            if len(found) == len(C.BACKBONES):
                p = {q: float(np.mean([f[0][q] for f in found])) for q in quantities}
                d = {q: np.mean([f[1][q] for f in found], axis=0) for q in quantities}
                rows.append(estimate_columns({'experiment': experiment, 'condition': condition, 'backbone': 'mean'}, p, d))
    return ordered(pd.DataFrame(rows))


def correlation_and_slope(loss, gain):
    loss_c = loss - loss.mean(axis=-1, keepdims=True)
    gain_c = gain - gain.mean(axis=-1, keepdims=True)
    cov = (loss_c * gain_c).sum(axis=-1)
    return cov / np.sqrt((loss_c ** 2).sum(axis=-1) * (gain_c ** 2).sum(axis=-1)), cov / (loss_c ** 2).sum(axis=-1)


def loss_vs_gain(ap):
    rows = []
    for pipeline in PIPELINES:
        for experiment in C.EXPERIMENTS:
            out = {}
            for draws in (False, True):
                try:
                    mean = lambda s, c: np.mean([ap.get(pipeline, experiment, b, s, c, draws) for b in C.BACKBONES], axis=0)
                    clean = mean('image', 'clean')
                    loss = np.stack([clean - mean('image', c) for c in C.SINGLE_CONDITIONS], axis=-1)
                    gain = np.stack([mean('image+all', c) - mean('image', c) for c in C.SINGLE_CONDITIONS], axis=-1)
                except KeyError:
                    break
                out[draws] = correlation_and_slope(loss, gain)
            if len(out) == 2:
                rows.append(estimate_columns({'pipeline': pipeline, 'experiment': experiment},
                                             {'correlation': float(out[False][0]), 'slope': float(out[False][1])},
                                             {'correlation': out[True][0], 'slope': out[True][1]}))
    return pd.DataFrame(rows)


def sensitivity_fpr(rates):
    sens, fpr = rates.view('sensitivity'), rates.view('fpr')
    grid = idents(pipeline=PIPELINES, experiment=list(C.EXPERIMENTS), condition=TABLE_CONDITIONS)
    a = table(sens, grid, {'sensitivity_image': lambda g: g('image'), 'sensitivity_fusion': lambda g: g('image+all'),
                           'sensitivity_change': lambda g: g('image+all') - g('image')})
    b = table(fpr, grid, {'fpr_image': lambda g: g('image'), 'fpr_fusion': lambda g: g('image+all'),
                          'fpr_change': lambda g: g('image+all') - g('image')})
    keys = ['pipeline', 'experiment', 'condition', 'backbone']
    return ordered(a.merge(b, on=keys))


def inadequate_dataset(pred):
    photos = pred.drop_duplicates('image_id')
    patients = photos.groupby('patient_id').y.max()
    return pd.DataFrame([{'unit': 'photos', 'total': len(photos), 'dr_positive': int(photos.y.sum()),
                          'dr_positive_share': photos.y.mean()},
                         {'unit': 'patients', 'total': len(patients), 'dr_positive': int(patients.sum()),
                          'dr_positive_share': patients.mean()}])


def inadequate_tables(ap):
    gain = table(ap, idents(pipeline=PIPELINES, experiment=list(C.EXPERIMENTS), condition=['clean']), {
        'ap_image': lambda g: g('image'),
        'ap_fusion': lambda g: g('image+all'),
        'clinical_gain': lambda g: g('image+all') - g('image'),
    }).drop(columns='condition')
    comparison = table(ap, idents(pipeline=['two_stage'], experiment=list(C.EXPERIMENTS), condition=['clean']), {
        'two_stage_fusion': lambda g: g('image+all'),
        'end_to_end_fusion': lambda g: g('image+all', pipeline='end_to_end'),
        'P2': lambda g: g('image+all') - g('image+all', pipeline='end_to_end'),
    }).drop(columns=['pipeline', 'condition'])
    return gain, comparison


def clinical_only(pred, boot):
    rows = []
    for classifier, g in pred[(pred.pipeline == 'clinical_only') & (pred.condition == 'clean')].groupby('classifier'):
        y, s = g.y.to_numpy(), g.prob.to_numpy(float)
        rows.append(estimate_columns({'classifier': classifier, 'roc_auc': float(roc_auc_score(y, s))},
                                     {'ap': C.average_precision(y, s)}, {'ap': weighted_ap(y, s, boot.take(g.image_id))}))
    return pd.DataFrame(rows)


def ap_all(ap):
    rows = []
    for key, point in ap.point.items():
        lo, hi = ci(ap.draws[key])
        rows.append({**dict(zip(KEYS, key)), 'ap': point, 'ap_ci_lo': lo, 'ap_ci_hi': hi, 'roc_auc': ap.auc[key]})
    return ordered(pd.DataFrame(rows))


def save(frame, name):
    frame.to_csv(C.SUMMARY_DIR / name, index=False)
    print(f'saved {name} ({len(frame)} rows)', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()
    C.SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    pred = load_predictions()
    val = pred[pred.eval_set == 'val']
    inadequate = pred[(pred.eval_set == 'inadequate') & (pred.pipeline != 'clinical_only')]
    pred = pred[pred.eval_set == 'test']
    boot = Bootstrap(pred)
    ap = AP(pred[pred.pipeline != 'clinical_only'], boot)
    print(f'bootstrap: {C.BOOTSTRAP} patient-level resamples, {len(ap.point)} prediction series', flush=True)
    save(ap_all(ap), 'ap_all.csv')
    if (pred.pipeline == 'clinical_only').any():
        save(clinical_only(pred, boot), 'A1_clinical_only.csv')
    save(clinical_gain(ap), 'A2_B1_C1_C2_clinical_gain.csv')
    pipelines = set(pred.pipeline)
    if {'two_stage', 'end_to_end'} <= pipelines:
        save(pipeline_comparison(ap), 'B2_two_stage_vs_end_to_end.csv')
    save(controls(ap), 'B3_B4_controls.csv')
    save(feature_ablations(ap), 'B5_B6_C4_feature_ablations.csv')
    if 'two_stage' in pipelines:
        save(mechanism(pred, ap, boot), 'B7_mechanism.csv')
    save(loss_vs_gain(ap), 'B7_loss_vs_gain.csv')
    save(two_by_two(ap), 'C3_two_by_two.csv')
    save(sensitivity_fpr(Rates(pred[pred.pipeline != 'clinical_only'], val, boot)), 'sensitivity_fpr.csv')
    if len(inadequate):
        save(inadequate_dataset(inadequate), 'inadequate_dataset.csv')
        gain, comparison = inadequate_tables(AP(inadequate, Bootstrap(inadequate)))
        save(gain, 'inadequate_clinical_gain.csv')
        if {'two_stage', 'end_to_end'} <= set(inadequate.pipeline):
            save(comparison, 'inadequate_two_stage_vs_end_to_end.csv')


if __name__ == '__main__':
    main()
