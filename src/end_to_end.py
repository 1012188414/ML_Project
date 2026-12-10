"""End-to-end pipeline: jointly trained feature fusion (adapted from Rispoli et al.) and its matched image control.

Model sets (common.END_TO_END_SETS), each trained for every backbone x fold and scored on validation (clean) and
test photos (every test condition); the four fold probabilities are averaged:
  <EXP>_image, <EXP>_clin               image only / image + all clinical features   (EXP = B, C1, C2)
  <EXP>_add_<feature>, <EXP>_drop_<feature>   one feature only / all but one feature
  B_missing_only                        missing indicators only
  B_shuf, B_shuf_r1 ... r9              clinical records shuffled between patients (same permutations as the
                                        two-stage negative control)
Output: predictions/end_to_end/<model_set>/<backbone>.csv.gz
"""
import argparse

import numpy as np
import pandas as pd
import torch

import common as C
import nets
import train

PIPELINE = 'end_to_end'


def eval_rows(table):
    rows = []
    for r in table.itertuples(index=False):
        if r.split == 'train':
            continue
        for cond in C.eval_conditions(r.split):
            source, kind = ('test', cond) if r.split == 'test' else ('base', 'clean')
            rows.append({'image_id': r.image_id, 'patient_id': r.patient_id, 'eval_set': r.split, 'condition': cond,
                         'source': source, 'kind': kind, 'value': 0.0, 'y': getattr(r, C.TARGET)})
    return pd.DataFrame(rows)


def load_fold(model_set, backbone, fold, device):
    path = C.model_dir(PIPELINE, model_set, backbone, fold) / 'best.pt'
    model, config = nets.load_model(path, device)
    if (config.get('architecture'), config.get('model_set'), config.get('backbone'), config.get('fold')) != (
        C.END_TO_END_ARCHITECTURE, model_set, backbone, fold
    ):
        raise ValueError(f'Checkpoint does not match the requested end-to-end model: {path}')
    return model, config


@torch.inference_mode()
def image_embeddings(model, rows, config, workers, device):
    norm = config['normalization']
    dataset = nets.PhotoSet(rows.image_id, rows.y, norm['mean'], norm['std'],
                            sources=rows.source, kinds=rows.kind, values=rows.value)
    loader = nets.make_loader(dataset, C.BATCH_SIZE, workers, False, device=device)
    embeddings = torch.empty((len(rows), C.EMBEDDING_SIZE), device=device)
    for images, _, _, indices in loader:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=nets.use_amp(device)):
            encoded = model.image_embedding(images.to(device, non_blocking=True))
        embeddings[indices.to(device)] = encoded.float()
    return embeddings


@torch.inference_mode()
def probabilities(model, embeddings, config, frame):
    clinical = None
    if config['clinical_preprocessing']:
        encoder = C.ClinicalEncoder(config['clinical_preprocessing'])
        clinical = torch.from_numpy(encoder.transform(frame, config['clinical_features'])).to(embeddings.device)
    logits = model.classify(embeddings, clinical).float().cpu().numpy()
    if not np.isfinite(logits).all():
        raise FloatingPointError('Some photos received a non-finite score.')
    return C.sigmoid(logits)


def output_frame(rows, fold_probs, spec, backbone):
    out = rows[['image_id', 'patient_id', 'eval_set', 'condition', 'y']].copy()
    out.insert(0, 'classifier', 'joint')
    out.insert(0, 'setting', spec['setting'])
    out.insert(0, 'backbone', backbone)
    out.insert(0, 'experiment', spec['experiment'])
    out.insert(0, 'pipeline', PIPELINE)
    out['prob'] = fold_probs.mean(axis=1)
    for k in range(C.FOLDS):
        out[f'prob_f{k}'] = fold_probs[:, k]
    return out


def predict(model_set, backbone, workers, device, force=False):
    target = C.PREDICTIONS_DIR / PIPELINE / model_set / f'{backbone}.csv.gz'
    checkpoints = [C.model_dir(PIPELINE, model_set, backbone, fold) / 'best.pt' for fold in range(C.FOLDS)]
    if (not force and target.is_file()
            and target.stat().st_mtime_ns >= max(p.stat().st_mtime_ns for p in checkpoints)):
        print(f'[skip] {model_set} {backbone}: predictions already exist', flush=True)
        return
    spec = C.END_TO_END_SETS[model_set]
    table = C.load_table()
    if spec['clinical'] == 'shuffled':
        table = C.shuffled_clinical(table, repeat=spec['shuffle_repeat'])
    rows = eval_rows(table)
    frame = table.set_index('image_id').loc[rows.image_id].reset_index()
    probs = np.empty((len(rows), C.FOLDS))
    for fold in range(C.FOLDS):
        model, config = load_fold(model_set, backbone, fold, device)
        embeddings = image_embeddings(model, rows, config, workers, device)
        probs[:, fold] = probabilities(model, embeddings, config, frame)
        del model, embeddings
        print(f'[score] {model_set} {backbone} fold {fold}: {len(rows)} photo-condition pairs', flush=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f'.{target.name}.tmp')
    output_frame(rows, probs, spec, backbone).to_csv(tmp, index=False, compression='gzip')
    tmp.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model-sets', nargs='+', choices=list(C.END_TO_END_SETS), default=list(C.END_TO_END_SETS))
    parser.add_argument('--backbones', nargs='+', choices=list(C.BACKBONES), default=list(C.BACKBONES))
    parser.add_argument('--device', default='auto', choices=['auto', 'cuda', 'mps', 'cpu'])
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--force', action='store_true', help='Retrain and rescore finished networks.')
    args = parser.parse_args()
    device = nets.resolve_device(args.device)
    for model_set in args.model_sets:
        for backbone in args.backbones:
            for fold in range(C.FOLDS):
                train.run_one(PIPELINE, model_set, backbone, fold, args, device)
            predict(model_set, backbone, args.workers, device, args.force)


if __name__ == '__main__':
    main()
