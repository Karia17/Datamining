"""Validate saved runs and submission files for the verify command."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import optimize_ensemble as b


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit_run(path, train, test):
    path = Path(path)
    manifest = json.loads((path / 'run_manifest.json').read_text())
    assert manifest['status'] == 'complete', f'Incomplete run: {path}'
    expected = json.loads(Path('results/run_manifest.json').read_text())['input_sha256']
    assert manifest['input_sha256'] == expected
    assert all(sha(fn) == digest for fn, digest in expected.items())

    scores = pd.read_csv(path / 'fold_scores.csv')
    oof = pd.read_csv(path / 'oof.csv', dtype={'id': str})
    assert oof.id.tolist() == train.id.tolist() and oof.id.is_unique
    assert np.array_equal(oof.Label.to_numpy(int), train.Label.to_numpy(int))
    folds = json.loads((path / 'fold_manifest.json').read_text())
    assert sorted(oof.fold.unique().tolist()) == [0, 1, 2, 3, 4]
    for fold in folds:
        assert np.flatnonzero(oof.fold.to_numpy() == fold['fold']).tolist() == sorted(fold['valid'])

    errors = []
    for row in scores.itertuples():
        part = oof[oof.fold == row.fold]
        actual = b.metric(
            (part.Label.to_numpy() - 1) / 4,
            part[row.family].to_numpy(),
            part.id.to_numpy(),
        )
        errors.append(float(np.max(np.abs(actual - [row.Q, row.R, row.S]))))
    assert max(errors) < 1e-12

    summary = scores.groupby('family')[['Q', 'R', 'S']].mean()
    score = float(summary.loc['inner_selected', 'S'])
    assert abs(score - manifest['procedure_S']) < 1e-12
    for subpath in path.glob('submission_*.csv'):
        validate_csv(subpath, test)
    return (manifest, dict(
        S=score,
        Q=float(summary.loc['inner_selected', 'Q']),
        R=float(summary.loc['inner_selected', 'R']),
        max_metric_error=max(errors),
    ), folds)


def validate_csv(path, test):
    data = pd.read_csv(path, dtype={'id': str})
    assert list(data.columns) == ['id', 'priority']
    assert len(data) == 596 and data.id.is_unique and (data.id.tolist() == test.id.tolist())
    assert np.isfinite(data.priority.to_numpy(float)).all() and data.priority.ge(0).all()
    return data
