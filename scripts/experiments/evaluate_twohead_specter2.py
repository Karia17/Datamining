"""Separate worthwhile selection from expected-gain ordering, nested tuning only."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVR
import evaluate_specter2 as e
from evaluate_dual_adapter import load_combined

GRID=[dict(kind='twohead_svr',C=c,selector_weight=w) for c in [1.,3.] for w in [0.,.5,1.]]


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
        k=(kernels[0][0]+kernels[1][0])/2;kv=(kernels[0][1]+kernels[1][1])/2
        fitted={}
        for i,config in enumerate(GRID):
            C=config['C']
            if C not in fitted:
                heads=[]
                for target in [gain,(gain>0).astype(float)]:
                    model=SVR(kernel='precomputed',C=C,epsilon=.05).fit(k,target)
                    t=model.predict(k);v=model.predict(kv);heads.append((v-t.mean())/max(t.std(),1e-12))
                fitted[C]=np.stack(heads)
            out[f'{name}:{i}']=fitted[C]
    for bank in banks:bank.clear()
    return out


def priority(pred,rule):
    if rule['model']=='baseline':
        rank=sel=pred['baseline']
    else:
        gain,worth=pred[rule['model']]
        rank=(1-rule['weight'])*pred['baseline']+rule['weight']*gain
        config=GRID[int(rule['model'].split(':')[-1])];w=config['selector_weight']
        sel=(1-w)*rank+w*worth
    return np.where(sel>=rule['threshold'],10*expit(rank),0.)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache-zip',default='specter2_regression_cache.zip');p.add_argument('--out',required=True)
    p.add_argument('--model-lock',default='runs/specter2_regression_preparation/model_lock.json')
    p.add_argument('--seed',type=int,default=20261111,choices=[20261111,20261113]);p.add_argument('--replay')
    args=p.parse_args();e.GRID=GRID;e.model_predictions=predictions;e.load_cache=load_combined;e.priority=priority
    root=Path(args.out);root.mkdir(parents=True,exist_ok=True)
    design=dict(experiment='worthwhile_selector_gain_ranker',grid=GRID,source_sha256=e.sha(__file__),
        proximity_cache_sha256=e.sha('specter2_cache.zip'),regression_cache_sha256=e.sha(args.cache_zip),
        kernel='Equal mixture of proximity/regression RBF, gamma factor 1.',
        rationale='Reduce false negatives using a distinct worthwhile head while retaining a gain ranker.',
        development_caveat='Adaptive development CV; choose all weights and thresholds in inner folds.')
    if (root/'design.json').exists():raise ValueError('Use a fresh output directory.')
    if args.replay:assert design==json.loads((Path(args.replay)/'design.json').read_text())
    (root/'design.json').write_text(json.dumps(design,indent=2))
    e.run(args)
