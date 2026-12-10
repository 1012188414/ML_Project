"""Two-stage fusion and the clinical-only baselines. Nothing here is tuned: every model has a fixed
configuration, so no selection takes place on the training or validation data.

  --stage A           clinical-only LR, random forest, XGBoost (fixed small configurations)
  --stage B | C1 | C2 two-stage LR on that experiment's image networks:
                        image | image+all | image + one feature (x5) | image + all but one feature (x5)
                      B only: image + missing indicators only (does record completeness, rather than the
                      clinical values, carry the gain?) and image + shuffled clinical (SHUFFLE_REPEATS
                      permutations; negative control)

Fusion model: logistic regression, L2, C = 1, balanced class weights. L is one fold network's logit,
standardised on the (weighted) training rows; x the encoded clinical features (common.ClinicalEncoder, fitted
on the clean training photos). Training photos use their out-of-fold logit; for validation / test photos the
fitted model is applied with each fold network's logit and the four probabilities are averaged. Every fitted
fusion model is saved in full next to the predictions (*_models.joblib: LR, standardisation constants, clinical
preprocessing state, feature order), and its coefficients in readable form (*_models.json).
Output: predictions/<pipeline>/<stage>/<backbone>.csv.gz
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import common as C


def fusion_lr(c=C.LR_C):
    return LogisticRegression(C=c, class_weight='balanced', solver='liblinear', max_iter=5000)


def output_frame(rows, fold_probs, pipeline, experiment, backbone, setting, classifier):
    out = pd.DataFrame({'pipeline': pipeline, 'experiment': experiment, 'backbone': backbone, 'setting': setting,
                        'classifier': classifier, 'image_id': rows.image_id.to_numpy(),
                        'patient_id': rows.patient_id.to_numpy(), 'eval_set': rows.eval_set.to_numpy(),
                        'condition': rows.condition.to_numpy(), 'y': rows.y.to_numpy()})
    fold_probs = np.asarray(fold_probs, dtype=float)
    if fold_probs.ndim == 1:
        out['prob'] = fold_probs
        for k in range(C.FOLDS):
            out[f'prob_f{k}'] = np.nan
    else:
        out['prob'] = fold_probs.mean(axis=1)
        for k in range(C.FOLDS):
            out[f'prob_f{k}'] = fold_probs[:, k]
    return out


def save(frames, path, info=None, models=None):
    """Model files first, predictions last: the predictions file marks the step as finished."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if models is not None:
        joblib.dump(models, path.with_name(path.name.replace('.csv.gz', '_models.joblib')))
    if info is not None:
        path.with_name(path.name.replace('.csv.gz', '_models.json')).write_text(json.dumps(info, indent=2, default=str) + '\n')
    tmp = path.with_name('.' + path.name + '.tmp')
    pd.concat(frames, ignore_index=True).to_csv(tmp, index=False, compression='gzip')
    tmp.replace(path)


# ---------------------------------------------------------------- A: clinical only
def clinical_models():
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier
    return {'lr': fusion_lr(),
            'rf': RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=20, class_weight='balanced',
                                         random_state=C.SEED, n_jobs=-1),
            'xgb': XGBClassifier(objective='binary:logistic', tree_method='hist', n_estimators=100, learning_rate=0.1,
                                 max_depth=2, min_child_weight=10, subsample=0.8, random_state=C.SEED, n_jobs=1)}


def stage_a(args):
    path = C.PREDICTIONS_DIR / 'clinical_only' / 'A.csv.gz'
    if path.is_file() and not args.force:
        print('[skip] clinical-only predictions exist', flush=True)
        return
    table = C.load_table()
    tr = (table.split == 'train').to_numpy()
    encoder = C.ClinicalEncoder().fit(table[tr])
    X = encoder.transform(table)
    y = table[C.TARGET].to_numpy()
    rows = []
    for r in table[~tr].itertuples(index=False):
        for cond in C.eval_conditions(r.split):
            rows.append({'image_id': r.image_id, 'patient_id': r.patient_id, 'eval_set': r.split, 'condition': cond})
    rows = pd.DataFrame(rows)
    idx = pd.Series(np.arange(len(table)), index=table.image_id).reindex(rows.image_id).to_numpy()
    rows['y'] = y[idx]
    frames, info, fitted = [], {}, {'clinical_preprocessing': encoder.state, 'features': encoder.names}
    for name, model in clinical_models().items():
        if name == 'xgb':
            model.set_params(scale_pos_weight=float((y[tr] == 0).sum() / max(1, (y[tr] == 1).sum())))
        model.fit(X[tr], y[tr])
        frames.append(output_frame(rows, model.predict_proba(X[idx])[:, 1], 'clinical_only', 'A', 'no_image', 'clinical', name))
        info[name] = {'features': encoder.names}
        fitted[name] = model
        if name == 'lr':
            info[name]['coefficients'] = dict(zip(encoder.names, model.coef_[0].round(4).tolist()))
        print(f'clinical {name}: fitted', flush=True)
    save(frames, path, info, fitted)


# ---------------------------------------------------------------- two-stage fusion
def load_features(experiment, backbone, table):
    f = np.load(C.FEATURES_DIR / experiment / f'{backbone}.npz')
    frame = pd.DataFrame({k: f[k] for k in ['image_id', 'split', 'condition', 'patient_id', 'fold', 'weight']})
    frame['y'] = table.set_index('image_id')[C.TARGET].reindex(frame.image_id).to_numpy()
    return frame, f['logits'].astype(float)


def weighted_mean_sd(values, weights):
    mean = np.average(values, weights=weights)
    return float(mean), float(np.sqrt(np.average((values - mean) ** 2, weights=weights)) or 1.0)


def two_stage(frame, logits, clinical_table, features, c=C.LR_C):
    """Fit on the out-of-fold training rows; predict the evaluation rows with each fold network's logit.
    features: list of clinical features, or ['missing'] for the missing indicators only."""
    tr = (frame.split == 'train').to_numpy()
    ev = ~tr
    weights = frame.weight.to_numpy()[tr]
    train_idx = np.flatnonzero(tr)
    L_train = logits[train_idx, frame.fold.to_numpy()[train_idx]]
    mu, sd = weighted_mean_sd(L_train, weights)
    X, x_names, encoder, cols = None, [], None, []
    if features:
        clin_rows = clinical_table.set_index('image_id').loc[frame.image_id].reset_index()
        encoder = C.ClinicalEncoder().fit(clin_rows[tr & (frame.condition == 'clean').to_numpy()])
        if features == ['missing']:
            cols = [i for i, n in enumerate(encoder.names) if n.endswith('_missing')]
        else:
            cols = encoder.columns_for(features)
        X, x_names = encoder.transform(clin_rows)[:, cols], [encoder.names[i] for i in cols]

    def rows_of(mask, L):
        parts = [((L - mu) / sd)[:, None]]
        if X is not None:
            parts.append(X[mask])
        return np.hstack(parts)

    names = ['image_logit'] + x_names
    model = fusion_lr(c).fit(rows_of(tr, L_train), frame.y.to_numpy()[tr], sample_weight=weights)
    probs = np.zeros((ev.sum(), C.FOLDS))
    for k in range(C.FOLDS):
        probs[:, k] = model.predict_proba(rows_of(ev, logits[ev, k]))[:, 1]
    info = {'C': c, 'coefficients': dict(zip(names, model.coef_[0].round(4).tolist())),
            'intercept': round(float(model.intercept_[0]), 4)}
    full = {'model': model, 'feature_names': names, 'logit_mean': mu, 'logit_sd': sd,
            'clinical_preprocessing': encoder.state if encoder else None,
            'clinical_columns': x_names}
    return frame[ev].rename(columns={'split': 'eval_set'}), probs, info, full


def fusion_jobs(stage, table):
    """(setting, clinical features, clinical table)"""
    jobs = [('image', [], table), ('image+all', C.CLINICAL, table)]
    jobs += [(f'image+{c}', [c], table) for c in C.CLINICAL]
    jobs += [(f'image+all-{c}', [f for f in C.CLINICAL if f != c], table) for c in C.CLINICAL]
    if stage == 'B':
        jobs.append(('image+missing', ['missing'], table))
        for r in range(C.SHUFFLE_REPEATS):
            jobs.append(('image+shuffled' if r == 0 else f'image+shuffled_r{r}', C.CLINICAL,
                         C.shuffled_clinical(table, repeat=r)))
    return jobs


def stage_two(stage, args):
    table = C.load_table()
    for backbone in args.backbones:
        path = C.PREDICTIONS_DIR / 'two_stage' / stage / f'{backbone}.csv.gz'
        if path.is_file() and not args.force:
            print(f'[skip] two_stage {stage} {backbone}: predictions exist', flush=True)
            continue
        frame, logits = load_features(stage, backbone, table)
        jobs = fusion_jobs(stage, table)
        frames, info, models = [], {}, {}
        for setting, features, clin_table in jobs:
            rows, probs, fit_info, full = two_stage(frame, logits, clin_table, features)
            frames.append(output_frame(rows, probs, 'two_stage', stage, backbone, setting, 'lr'))
            info[f'lr:{setting}'] = fit_info
            models[f'lr:{setting}'] = full
        save(frames, path, info, models)
        print(f'two_stage {stage} {backbone}: {len(jobs)} fusion models fitted', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stage', choices=['A', *C.EXPERIMENTS], required=True)
    parser.add_argument('--backbones', nargs='+', choices=list(C.BACKBONES), default=list(C.BACKBONES))
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    if args.stage == 'A':
        stage_a(args)
    else:
        stage_two(args.stage, args)


if __name__ == '__main__':
    main()
