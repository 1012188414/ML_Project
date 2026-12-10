"""Cross-fitted image logits for the two-stage fusion.

For one experiment (B, C1, C2) the four fold networks of its image-only model set score:
  training photos of fold k  -> the fold-k network only (out-of-fold). For C2 each training photo also gets
                                TRAIN_COPIES degraded copies, degraded like the C2 training data. Weights:
                                clean CLEAN_WEIGHT + copies COPY_WEIGHT each = 1 per photo, so clean : degraded
                                = 1 : 1 (like the end-to-end networks) and every photo counts once in the LR.
  validation photos (clean), test photos (every test condition, pre-degraded cache)
                             -> all four fold networks
Output: features/<experiment>/<backbone>.npz with one row per photo x condition:
  image_id, split, condition, patient_id, fold, weight, logits (N, 4; NaN where a fold network did not score
  the row).
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

import common as C
import degrade
import nets


def build_rows(experiment, table):
    family = C.degradation_family(C.EXPERIMENTS[experiment])
    rows = []
    for r in table.itertuples(index=False):
        base = {'image_id': r.image_id, 'patient_id': r.patient_id, 'split': r.split, 'fold': r.fold}
        if r.split == 'test':
            for cond in C.TEST_CONDITIONS:
                rows.append({**base, 'condition': cond, 'source': 'test', 'kind': cond, 'value': 0.0, 'weight': 1.0})
            continue
        copies = r.split == 'train' and family
        rows.append({**base, 'condition': 'clean', 'source': 'base', 'kind': 'clean', 'value': 0.0,
                     'weight': C.CLEAN_WEIGHT if copies else 1.0})
        if copies:
            rng = np.random.default_rng(C.stable_seed(experiment, r.image_id))
            for copy in range(C.TRAIN_COPIES):
                kind, value = degrade.sample_spec(rng, family, force=True)
                rows.append({**base, 'condition': f'aug{copy}_{kind}{value:.2f}', 'source': 'base', 'kind': kind,
                             'value': value, 'weight': C.COPY_WEIGHT})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--experiment', choices=list(C.EXPERIMENTS), required=True)
    parser.add_argument('--backbones', nargs='+', choices=list(C.BACKBONES), default=list(C.BACKBONES))
    parser.add_argument('--device', default='auto', choices=['auto', 'cuda', 'mps', 'cpu'])
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    device = nets.resolve_device(args.device)
    model_set = f'{args.experiment}_image'
    out_dir = C.FEATURES_DIR / args.experiment
    out_dir.mkdir(parents=True, exist_ok=True)
    table = C.load_table()
    rows = build_rows(args.experiment, table)
    labels = table.set_index('image_id')[C.TARGET].reindex(rows.image_id).to_numpy()
    print(f'{args.experiment}: {len(rows)} photo x condition rows', flush=True)

    for backbone in args.backbones:
        target = out_dir / f'{backbone}.npz'
        if target.is_file() and not args.force:
            print(f'[skip] features {args.experiment} {backbone}: already extracted', flush=True)
            continue
        logits = np.full((len(rows), C.FOLDS), np.nan, dtype=np.float32)
        provenance = {'experiment': args.experiment, 'model_set': model_set, 'backbone': backbone, 'folds': {}}
        for k in range(C.FOLDS):
            path = C.model_dir('two_stage', model_set, backbone, k) / 'best.pt'
            model, config = nets.load_model(path, device)
            wanted = np.flatnonzero(((rows.split == 'train') & (rows.fold == k)).to_numpy() | (rows.split != 'train').to_numpy())
            sub = rows.iloc[wanted]
            dataset = nets.PhotoSet(sub.image_id, labels[wanted], config['normalization']['mean'], config['normalization']['std'],
                                    sources=sub.source, kinds=sub.kind, values=sub.value)
            started = time.perf_counter()
            logits[wanted, k] = nets.score(model, nets.make_loader(dataset, C.BATCH_SIZE, args.workers, False, device=device), device)
            provenance['folds'][k] = {'checkpoint': str(path), 'rows_scored': int(len(wanted))}
            print(f'{args.experiment} {backbone} fold {k}: scored {len(wanted)} rows in {time.perf_counter() - started:.0f}s', flush=True)
            del model
        arrays = {c: rows[c].to_numpy(str) for c in ['image_id', 'split', 'condition', 'patient_id']}
        arrays.update(fold=rows.fold.to_numpy(int), weight=rows.weight.to_numpy(float), logits=logits)
        tmp = out_dir / f'.{backbone}.tmp.npz'
        np.savez_compressed(tmp, **arrays)
        tmp.replace(target)
        (out_dir / f'{backbone}.json').write_text(json.dumps(provenance, indent=2) + '\n')
        print(f'{args.experiment} {backbone}: saved {target.name}', flush=True)


if __name__ == '__main__':
    main()
