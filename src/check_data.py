"""Check the dataset before anything is trained: files, splits, folds and patient separation."""
import sys

import pandas as pd

import common as C


def main():
    problems = []
    table = C.load_table()
    missing = [i for i in table.image_id if not (C.IMAGES / f'{i}.jpg').is_file()]
    if missing:
        problems.append(f'{len(missing)} photos missing from {C.IMAGES} (first: {missing[:3]})')
    main = table[table.split != 'inadequate']
    if (main.groupby('patient_id').split.nunique() > 1).any():
        problems.append('Some patients appear in more than one of train / val / test.')
    inadequate = set(table.loc[table.split == 'inadequate', 'patient_id'])
    if inadequate & set(main.loc[main.split.isin(['train', 'val']), 'patient_id']):
        problems.append('Some inadequate-set patients are in train / val.')
    if inadequate:
        print(f'NOTE: {len(inadequate & set(main.loc[main.split == "test", "patient_id"]))} inadequate-set patients also '
              f'have photos in the test split (none in train / val).')
    train = table[table.split == 'train']
    if sorted(train.fold.unique()) != list(range(C.FOLDS)):
        problems.append(f'Training photos must have folds 0..{C.FOLDS - 1}.')
    if (train.groupby('patient_id').fold.nunique() > 1).any():
        problems.append('A patient is spread over several folds.')
    raw = pd.concat([pd.read_csv(f, dtype={'image_id': str, 'patient_id': str})
                     for f in (C.DIABETIC_CSV, C.INADEQUATE_CSV) if f.is_file()], ignore_index=True)
    for field, patients in C.clinical_conflicts(raw).items():
        if patients:
            print(f'NOTE: {len(patients)} patient(s) with contradictory {field} in BRSET '
                  f'({raw.patient_id.isin(patients).sum()} photos; patients {patients}); set to missing for these patients.')
    for split, part in table.groupby('split'):
        positive = part[part[C.TARGET] == 1]
        print(f'{split:10s} {len(part):5d} photos  {part.patient_id.nunique():4d} patients  '
              f'{len(positive):4d} DR-positive photos ({part[C.TARGET].mean():.1%})  '
              f'{positive.patient_id.nunique():4d} DR-positive patients')
    print('training folds:', train.groupby('fold').size().to_dict())
    print('missing in training photos:', {c: f'{train[c].isna().mean():.1%}' for c in C.CLINICAL})
    if problems:
        print('\n'.join('PROBLEM: ' + p for p in problems))
        sys.exit(1)
    print('data check passed')


if __name__ == '__main__':
    main()
