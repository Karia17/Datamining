"""Frozen encoder embeddings, identical to previous experiment. Cache keyed by data/revisions."""
import argparse, hashlib
from pathlib import Path

import pandas as pd, numpy as np
import compare_mpnet as c
import optimize_ensemble as b


def run(train_path, test_path, cache):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(train_path, dtype=str, keep_default_na=False)
    te = pd.read_csv(test_path, dtype=str, keep_default_na=False)
    b.check_inputs(tr, te)
    for df in [tr, te]:
        df.title = df.title.map(b.clean_title)
    frame = pd.concat([tr, te], ignore_index=True)
    key = hashlib.sha256(('\n'.join(frame.title) + c.REV + b.MODEL_REVISION).encode()).hexdigest()[:16]
    assert key == '74ac9e973bcd0e15', (
        'This package is pinned to the validated competition input; unexpected data.'
    )

    for name in ['minilm', 'mpnet']:
        p = cache / f'{name}_{key}.npy'
        if p.exists():
            continue
        if name == 'minilm':
            tok, sess = b.load_minilm(cache / 'minilm')
            e = np.vstack([b._encode_titles(df.title.tolist(), tok, sess) for df in [tr, te]])
        else:
            e = np.vstack([c.encode_mpnet(df.title.tolist(), cache) for df in [tr, te]])
        np.save(p, e)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--train', default='train.csv')
    p.add_argument('--test', default='test_clean.csv')
    p.add_argument('--cache', default='cache')
    a = p.parse_args()
    run(a.train, a.test, a.cache)
