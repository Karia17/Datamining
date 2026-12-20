"""Compare two frozen-encoder ensembles with grouped nested CV; no hidden labels."""
import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse, json, hashlib, time, shutil, platform
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import onnxruntime as ort
from tokenizers import Tokenizer
from scipy.special import expit
from threadpoolctl import threadpool_limits

import optimize_ensemble as base

REV = 'e8c3b32edf5434bc2275fc9bab85f82640a19130'
NAMES = ['baseline_fixed', 'direction1_ridge_mpnet', 'direction2_three_branches']


def download(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=60) as r, open(str(path) + '.tmp', 'wb') as f:
            shutil.copyfileobj(r, f)
        Path(str(path) + '.tmp').replace(path)
    return path


def encode_mpnet(texts, cache):
    root = f'https://huggingface.co/sentence-transformers/all-mpnet-base-v2/resolve/{REV}'
    tokpath = download(root + '/tokenizer.json', cache / 'mpnet_tokenizer.json')
    modelpath = download(root + '/onnx/model_quint8_avx2.onnx', cache / 'mpnet.onnx')
    tok = Tokenizer.from_file(str(tokpath))
    tok.enable_padding()
    tok.enable_truncation(max_length=384)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(modelpath), sess_options=opts, providers=['CPUExecutionProvider'])
    names = {i.name for i in sess.get_inputs()}
    vectors = []
    for start in range(0, len(texts), 32):
        batch = tok.encode_batch(texts[start:start + 32])
        mask = np.array([x.attention_mask for x in batch], dtype=np.int64)
        inputs = {
            'input_ids': np.array([x.ids for x in batch], dtype=np.int64),
            'attention_mask': mask,
            'token_type_ids': np.array([x.type_ids for x in batch], dtype=np.int64),
        }
        hidden = sess.run(None, {k: v for k, v in inputs.items() if k in names})[0]
        if hidden.ndim == 3:
            weights = mask[:, :, None].astype(np.float32)
            hidden = (hidden * weights).sum(1) / weights.sum(1)
        vectors.append(hidden / np.maximum(np.linalg.norm(hidden, axis=1, keepdims=True), 1e-12))
        if start % 320 == 0:
            print('MPNet encoded', min(start + 32, len(texts)), '/', len(texts), flush=True)
    return np.vstack(vectors).astype(np.float64)


def priority(p, w, t):
    score = p @ np.asarray(w)
    return np.where(score >= t, 10 * expit(score), 0.0)


def choose(preds, gain, ids, method):
    # Columns Ridge, MiniLM, MPNet. Two directions have strictly positive named branches.
    if method == NAMES[1]:
        weights = [(i / 10, 0, 1 - i / 10) for i in range(1, 10)]
    else:
        weights = [(i / 10, j / 10, (10 - i - j) / 10) for i in range(1, 9) for j in range(1, 10 - i)]
    best = None
    for w in weights:
        for t in np.r_[-np.inf, np.arange(-2, 0.601, 0.1)]:
            scores = [base.metric(gain[v], priority(p, w, t), ids[v])[2] for v, p in preds]
            c = {'weights': w, 'threshold': float(t), 'inner_S': float(np.mean(scores))}
            if best is None or c['inner_S'] > best['inner_S'] + 1e-12:
                best = c
    return best


def run(train_path, test_path, out):
    start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / 'cache'
    cache.mkdir(exist_ok=True)
    train = pd.read_csv(train_path, dtype=str, keep_default_na=False)
    test = pd.read_csv(test_path, dtype=str, keep_default_na=False)
    base.check_inputs(train, test)
    for df in [train, test]:
        df.title = df.title.map(base.clean_title)
    frame = pd.concat([train, test], ignore_index=True)
    n = len(train)
    ix = np.arange(n)
    ids = frame.id.to_numpy()
    gain = (pd.to_numeric(train.Label).to_numpy() - 1) / 4
    key = hashlib.sha256(('\n'.join(frame.title) + REV + base.MODEL_REVISION).encode()).hexdigest()[:16]
    embeddings = []
    for name in ['minilm', 'mpnet']:
        path = cache / f'{name}_{key}.npy'
        if path.exists():
            e = np.load(path)
        else:
            print('Loading and encoding', name, flush=True)
            if name == 'minilm':
                tok, sess = base.load_minilm(cache / 'minilm')
                e = np.vstack([base._encode_titles(df.title.tolist(), tok, sess) for df in [train, test]])
            else:
                e = np.vstack([encode_mpnet(df.title.tolist(), cache) for df in [train, test]])
            np.save(path, e)
        assert e.shape == (len(frame), 384 if name == 'minilm' else 768) and np.isfinite(e).all()
        embeddings.append(e)
    banks = [base.Predictions(frame, e, out) for e in embeddings]
    spec = base.Spec(gamma_factor=2.0)

    def predict(a, b):
        m = banks[0].predict(a, b, spec)
        p = banks[1].predict(a, b, spec)
        return np.column_stack([m[:, 3], m[:, 2], p[:, 2]])

    rows = []
    choices = []
    manifest = []
    oof = pd.DataFrame({'id': train.id, 'Label': train.Label, 'fold': -1})
    for name in NAMES:
        oof[name] = np.nan

    with threadpool_limits(limits=1):
        for k, (fit, valid) in enumerate(base.fold_indices(train, ix, 5, base.SEED)):
            print('Outer fold', k + 1, '/5', flush=True)
            inner = base.fold_indices(train, fit, 4, base.SEED + 100 + k)
            manifest.append({
                'fold': k,
                'fit': fit.tolist(),
                'valid': valid.tolist(),
                'inner': [{'fit': a.tolist(), 'valid': b.tolist()} for a, b in inner],
            })
            preds = [(b, predict(a, b)) for a, b in inner]
            cs = {name: choose(preds, gain, ids, name) for name in NAMES[1:]}
            cs[NAMES[0]] = {'weights': (0.4, 0.6, 0), 'threshold': -0.3, 'inner_S': None}
            p = predict(fit, valid)
            for name in NAMES:
                c = cs[name]
                pr = priority(p, c['weights'], c['threshold'])
                q, r, s = base.metric(gain[valid], pr, ids[valid])
                rows.append(dict(method=name, fold=k, Q=q, R=r, S=s))
                choices.append(dict(method=name, fold=k, **c))
                oof.loc[valid, name] = pr
                print(name, round(s, 6), c, flush=True)
            oof.loc[valid, 'fold'] = k
            pd.DataFrame(rows).to_csv(out / 'fold_scores.csv', index=False)
            oof.to_csv(out / 'oof_predictions.csv', index=False)
            for b in banks:
                b.clear()
        scores = pd.DataFrame(rows)
        summary = scores.groupby('method', sort=False).agg(
            S_mean=('S', 'mean'),
            S_sd=('S', 'std'),
            Q_mean=('Q', 'mean'),
            R_mean=('R', 'mean'),
        )
        winner = summary.loc[NAMES[1:], 'S_mean'].idxmax()
        summary.to_csv(out / 'comparison.csv')
        print('COMPARISON\n', summary, '\nWinner:', winner, flush=True)
        preds = [(b, predict(a, b)) for a, b in base.fold_indices(train, ix, 4, base.SEED + 1000)]
        final = {name: choose(preds, gain, ids, name) for name in NAMES[1:]}
        final[NAMES[0]] = {'weights': (0.4, 0.6, 0), 'threshold': -0.3, 'inner_S': None}
        p = predict(ix, np.arange(n, len(frame)))
        for name, c in final.items():
            pr = priority(p, c['weights'], c['threshold'])
            sub = pd.DataFrame({'id': test.id, 'priority': pr})
            base.validate_submission(sub, test, out / f'submission_{name}.csv')
        shutil.copyfile(out / f'submission_{winner}.csv', out / 'submission_selected.csv')
    oof.to_csv(out / 'oof_predictions.csv', index=False)
    for filename, value in [
        ('fold_choices.json', choices),
        ('fold_manifest.json', manifest),
        ('final_choices.json', final),
    ]:
        (out / filename).write_text(json.dumps(value, indent=2))
    import sklearn, scipy, tokenizers
    result = {
        'winner': winner,
        'final_choices': final,
        'seconds': time.time() - start,
        'public_kaggle_score': None,
        'selection_note': 'Winner selected by outer CV comparison; '
        'its reported maximum is selection-biased, not an untouched test estimate.',
        'mpnet_revision': REV,
        'minilm_revision': base.MODEL_REVISION,
        'encoders': 'frozen quantized ONNX avx2, mean pooling and L2 normalization',
        'input_sha256': {Path(p).name: base._sha256(Path(p)) for p in [train_path, test_path]},
        'model_sha256': {p.name: base._sha256(p) for p in cache.rglob('*.onnx')},
        'versions': {m.__name__: m.__version__ for m in [np, pd, sklearn, scipy, ort, tokenizers]},
        'python': platform.python_version(),
    }
    (out / 'run_manifest.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--train', default='train.csv')
    p.add_argument('--test', default='test_clean.csv')
    p.add_argument('--out', default='results')
    a = p.parse_args()
    run(a.train, a.test, a.out)
