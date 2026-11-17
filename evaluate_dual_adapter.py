"""Nested comparison of proximity/regression adapter RBF kernel mixtures.

Round-4 OOF recovered 70 worthwhile title-only records but lost 42 versus
proximity. Test complementary geometry with weights chosen in inner CV only.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVR
import evaluate_specter2 as e

GRID=[dict(kind='dual_adapter_svr',C=c,regression_weight=w) for c in [1.,3.] for w in [.25,.5,.75]]
original_load=e.load_cache


def load_combined(path,train,test,model_lock):
    regression,m=original_load(path,train,test,model_lock)
    proximity,p=original_load('specter2_cache.zip',train,test)
    assert m['config']['papers_sha256']==p['config']['papers_sha256'], 'Text must be identical for the adapter comparison.'
    return {name:np.hstack([proximity[name],regression[name]]) for name in e.VARIANTS},m


def predictions(embeddings,frame,fit,valid,banks):
    a=banks[0].predict(fit,valid,e.b.Spec(gamma_factor=2.))
    c=banks[1].predict(fit,valid,e.b.Spec(gamma_factor=2.))
    out={'baseline':.4*a[:,3]+.5*a[:,2]+.1*c[:,2]}
    gain=(frame.Label.iloc[fit].to_numpy(float)-1)/4
    for name,emb in embeddings.items():
        kernels=[]
        for x in np.split(emb,2,axis=1):
            gamma=1/(x[fit].shape[1]*x[fit].var())
            kernels.append((rbf_kernel(x[fit],x[fit],gamma=gamma),rbf_kernel(x[valid],x[fit],gamma=gamma)))
        for i,config in enumerate(GRID):
            w=config['regression_weight']
            k=(1-w)*kernels[0][0]+w*kernels[1][0];kv=(1-w)*kernels[0][1]+w*kernels[1][1]
            m=SVR(kernel='precomputed',C=config['C'],epsilon=.05).fit(k,gain)
            t=m.predict(k);p=m.predict(kv)
            out[f'{name}:{i}']=(p-t.mean())/max(t.std(),1e-12)
    for bank in banks:bank.clear()
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache-zip',default='specter2_regression_cache.zip');p.add_argument('--out',required=True)
    p.add_argument('--model-lock',default='runs/specter2_regression_preparation/model_lock.json')
    p.add_argument('--seed',type=int,default=20261111,choices=[20261111,20261113]);p.add_argument('--replay')
    args=p.parse_args();e.GRID=GRID;e.model_predictions=predictions;e.load_cache=load_combined
    root=Path(args.out);root.mkdir(parents=True,exist_ok=True)
    design=dict(experiment='dual_adapter_kernel',grid=GRID,source_sha256=e.sha(__file__),
        proximity_cache_sha256=e.sha('specter2_cache.zip'),regression_cache_sha256=e.sha(args.cache_zip),
        gamma_factor=1,rationale='Different OOF errors between adapters; test complementary information.',
        development_caveat='Adaptive development CV, not an untouched test.')
    if (root/'design.json').exists():raise ValueError('Use a fresh output directory.')
    if args.replay:
        previous=json.loads((Path(args.replay)/'design.json').read_text())
        assert previous==design, 'Replay cache or implementation mismatch.'
    (root/'design.json').write_text(json.dumps(design,indent=2))
    e.run(args)
