"""Controlled title/abstract MiniLM ablation using the shared nested evaluation."""
import argparse
import json
from pathlib import Path
import numpy as np
import evaluate_specter2 as e


def load_cache(path,train,test,model_lock=None):
    manifest=json.loads(Path(path).with_name('embedding_manifest.json').read_text())
    assert manifest['complete'] and manifest['embedding_sha256']==e.sha(path)
    assert all(e.sha(fn)==digest for fn,digest in manifest['input_sha256'].items())
    assert e.sha(manifest['papers_path'])==manifest['papers_sha256']
    expected=[('train',str(i)) for i in train.id]+[('test',str(i)) for i in test.id]
    with np.load(path,allow_pickle=False) as data:
        keys=list(zip(data['splits'].tolist(),data['ids'].tolist()))
        assert len(set(keys))==len(keys)==len(expected) and set(keys)==set(expected)
        position={key:i for i,key in enumerate(keys)}
        order=[position[k] for k in expected]
        embeddings={}
        for name in e.VARIANTS:
            x=data[name][order]
            assert x.shape==(len(expected),384) and np.isfinite(x).all()
            assert (np.linalg.norm(x,axis=1)>0).all()
            embeddings[name]=x
    return embeddings,manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache-zip',required=True,help='Local embeddings.npz')
    parser.add_argument('--out',required=True)
    parser.add_argument('--seed',type=int,default=20261111,choices=[20261111,20261113])
    parser.add_argument('--replay')
    args=parser.parse_args()
    e.load_cache=load_cache
    root=Path(args.out);root.mkdir(parents=True,exist_ok=True)
    design=dict(experiment='minilm_abstract_ablation',grid=e.GRID,
        source_sha256={f:e.sha(f) for f in [__file__,'evaluate_specter2.py','optimize_ensemble.py']},
        embedding_manifest_sha256=e.sha(Path(args.cache_zip).with_name('embedding_manifest.json')),
        rationale='The existing MiniLM title branch is strong; test whether this encoder uses the same verified abstracts better than SPECTER2.',
        development_caveat='Adaptive development CV; all fitting and selection inside training folds.')
    if (root/'design.json').exists():raise ValueError('Use a fresh output directory.')
    if args.replay:assert design==json.loads((Path(args.replay)/'design.json').read_text())
    (root/'design.json').write_text(json.dumps(design,indent=2))
    e.run(args)
