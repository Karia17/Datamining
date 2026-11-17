"""Compare a fresh run with immutable historical evidence; never train models."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(run_dir):
    run_dir = Path(run_dir)
    old = Path('results')
    manifest = json.loads((old / 'run_manifest.json').read_text())
    report = {'python': platform.python_version(), 'input_hashes_match': {
        p: sha(p) == h for p, h in manifest['input_sha256'].items()}}
    assert all(report['input_hashes_match'].values())
    report['fold_manifest_equal'] = json.loads((old / 'fold_manifest.json').read_text()) == json.loads((run_dir / 'fold_manifest.json').read_text())
    for filename in ['comparison.csv', 'fold_scores.csv']:
        a, b = [pd.read_csv(root / filename).query("family == 'baseline'").reset_index(drop=True)
                for root in [old, run_dir]]
        cols = a.select_dtypes('number').columns
        report[filename] = {'max_abs_difference': float(np.abs(a[cols].to_numpy()-b[cols].to_numpy()).max()),
                            'equal_at_1e-10': bool(np.allclose(a[cols], b[cols], atol=1e-10, rtol=0))}
    a = pd.read_csv(old / 'submission_retained.csv', dtype={'id': str})
    b = pd.read_csv(run_dir / 'submission_baseline.csv', dtype={'id': str})
    test = pd.read_csv('test_clean.csv', dtype=str)
    assert b.id.tolist() == a.id.tolist() == test.id.tolist()
    assert len(b) == 596 and np.isfinite(b.priority).all() and b.priority.ge(0).all()
    ranking = lambda d: d[d.priority > 0].sort_values(['priority', 'id'], ascending=[False, True]).id.tolist()
    report['submission'] = {'reference_sha256': sha(old / 'submission_retained.csv'),
                            'new_sha256': sha(run_dir / 'submission_baseline.csv'),
                            'byte_identical': (old / 'submission_retained.csv').read_bytes() == (run_dir / 'submission_baseline.csv').read_bytes(),
                            'selected_set_equal': a.loc[a.priority > 0, 'id'].tolist() == b.loc[b.priority > 0, 'id'].tolist(),
                            'ranking_equal': ranking(a) == ranking(b),
                            'max_abs_priority_difference': float(np.abs(a.priority-b.priority).max())}
    report['embedding_hashes'] = {p.name: sha(p) for p in Path('cache').glob('*.npy')}
    historical = json.loads((old / 'evidence_manifest.json').read_text())['embedding_sha256']
    report['embedding_hashes_match'] = {p: report['embedding_hashes'].get(p) == h for p, h in historical.items()}
    report['S_mean'] = float(pd.read_csv(run_dir / 'comparison.csv').query("family == 'baseline'").S_mean.iloc[0])
    report['numerically_reproduced'] = report['fold_manifest_equal'] and all(report[f]['equal_at_1e-10'] for f in ['comparison.csv', 'fold_scores.csv']) and report['submission']['ranking_equal'] and report['submission']['max_abs_priority_difference'] < 1e-8
    (run_dir / 'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', default='runs/baseline_repro')
    run(p.parse_args().run)
