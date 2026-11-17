"""Expand SVR capacity after every round-6 inner fold selected the old C upper bound."""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVR
import evaluate_specter2 as e
from evaluate_dual_adapter import load_combined

GRID=[dict(kind='dual_capacity_svr',C=c,gamma_factor=g,regression_weight=w)
      for c in [3.,10.,30.] for g in [.5,1.] for w in [.5,.75]]


def predictions(embeddings,frame,fit,valid,banks):
    a=banks[0].predict(fit,valid,e.b.Spec(gamma_factor=2.))
    c=banks[1].predict(fit,valid,e.b.Spec(gamma_factor=2.))
    out={'baseline':.4*a[:,3]+.5*a[:,2]+.1*c[:,2]}
    gain=(frame.Label.iloc[fit].to_numpy(float)-1)/4
    for name,emb in embeddings.items():
        components=np.split(emb,2,axis=1)
        for g in [.5,1.]:
            kernels=[]
            for x in components:
                gamma=g/(x[fit].shape[1]*x[fit].var())
                kernels.append((rbf_kernel(x[fit],x[fit],gamma=gamma),
                                rbf_kernel(x[valid],x[fit],gamma=gamma)))
            for i,config in enumerate(GRID):
                if config['gamma_factor']!=g:continue
                w=config['regression_weight']
                k=(1-w)*kernels[0][0]+w*kernels[1][0]
                kv=(1-w)*kernels[0][1]+w*kernels[1][1]
                model=SVR(kernel='precomputed',C=config['C'],epsilon=.05).fit(k,gain)
                t=model.predict(k);p=model.predict(kv)
                out[f'{name}:{i}']=(p-t.mean())/max(t.std(),1e-12)
    for bank in banks:bank.clear()
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache-zip',default='specter2_regression_cache.zip')
    p.add_argument('--out',required=True)
    p.add_argument('--model-lock',default='runs/specter2_regression_preparation/model_lock.json')
    p.add_argument('--seed',type=int,default=20261111,choices=[20261111,20261113])
    p.add_argument('--replay')
    args=p.parse_args()
    e.GRID=GRID;e.model_predictions=predictions;e.load_cache=load_combined
    root=Path(args.out);root.mkdir(parents=True,exist_ok=True)
    design=dict(experiment='dual_adapter_capacity',grid=GRID,
        source_sha256={f:e.sha(f) for f in [__file__,'evaluate_specter2.py','evaluate_dual_adapter.py','optimize_ensemble.py']},
        proximity_cache_sha256=e.sha('specter2_cache.zip'),regression_cache_sha256=e.sha(args.cache_zip),
        rationale='All five round-6 inner folds chose C=3, the old grid maximum. Test C=10/30 and broader RBF.',
        development_caveat='Adaptive development CV. All model, blend and threshold selection stays in inner folds.')
    if (root/'design.json').exists():raise ValueError('Use a fresh output directory.')
    if args.replay:assert design==json.loads((Path(args.replay)/'design.json').read_text())
    (root/'design.json').write_text(json.dumps(design,indent=2))
    e.run(args)
