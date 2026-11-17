"""Align the lexical/general encoders with the SPECTER2 worthwhile-adjusted target."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVR
import evaluate_specter2 as e
import evaluate_recall_target as prior
from evaluate_dual_adapter import load_combined

GRID=[dict(**c,alignment='all_branches') for c in prior.GRID]


def predictions(embeddings,frame,fit,valid,banks):
    a=banks[0].predict(fit,valid,e.b.Spec(gamma_factor=2.))
    c=banks[1].predict(fit,valid,e.b.Spec(gamma_factor=2.))
    fixed=.4*a[:,3]+.5*a[:,2]+.1*c[:,2]
    out={'baseline':fixed}
    x,v=banks[0].get_features(fit,valid,False,False)
    gain=(frame.Label.iloc[fit].to_numpy(float)-1)/4
    aligned={0.:fixed}
    kernels=[]
    for bank in banks:
        tx,tv=bank.embeddings[fit],bank.embeddings[valid]
        gamma=2/(tx.shape[1]*tx.var())
        kernels.append((rbf_kernel(tx,tx,gamma=gamma),rbf_kernel(tv,tx,gamma=gamma)))
    for bonus in [.25,.5]:
        y=(gain+bonus*(gain>0))/(1+bonus)
        model=Ridge(alpha=12.,solver='lsqr',tol=1e-7).fit(x,y)
        t=model.predict(x)
        lex=(model.predict(v)-t.mean())/max(t.std(),1e-12)
        dense=[]
        for k,kv in kernels:
            model=SVR(kernel='precomputed',C=1.,epsilon=.05).fit(k,y)
            t=model.predict(k)
            dense.append((model.predict(kv)-t.mean())/max(t.std(),1e-12))
        aligned[bonus]=.4*lex+.5*dense[0]+.1*dense[1]
    spectral=prior.predictions(embeddings,frame,fit,valid,banks)
    for name in e.VARIANTS:
        for i,config in enumerate(GRID):
            out[f'{name}:{i}']=np.stack([aligned[config['worthwhile_bonus']],spectral[f'{name}:{i}']])
    return out


def priority(pred,rule):
    if rule['model']=='baseline':score=pred['baseline']
    else:
        base,spectral=pred[rule['model']]
        score=(1-rule['weight'])*base+rule['weight']*spectral
    return np.where(score>=rule['threshold'],10*expit(score),0.)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache-zip',default='specter2_regression_cache.zip')
    parser.add_argument('--model-lock',default='runs/specter2_regression_preparation/model_lock.json')
    parser.add_argument('--out',required=True)
    parser.add_argument('--seed',type=int,default=20261111,choices=[20261111,20261113])
    parser.add_argument('--replay')
    args=parser.parse_args()
    e.load_cache=load_combined;e.model_predictions=predictions;e.priority=priority;e.GRID=GRID
    root=Path(args.out);root.mkdir(parents=True,exist_ok=True)
    design=dict(experiment='all_branch_target_alignment',grid=GRID,
        source_sha256={f:e.sha(f) for f in [__file__,'evaluate_recall_target.py','evaluate_specter2.py','evaluate_dual_adapter.py','optimize_ensemble.py']},
        proximity_cache_sha256=e.sha('specter2_cache.zip'),regression_cache_sha256=e.sha(args.cache_zip),
        rationale='Round12 improved with a recall-adjusted spectral target; lexical/MiniLM/MPNet still optimize unadjusted gain. Test aligned targets with bonus=0 control.',
        development_caveat='Adaptive local CV; only train-fold labels; no leaderboard-derived targets.')
    if (root/'design.json').exists():raise ValueError('Use a fresh output directory.')
    if args.replay:assert design==json.loads((Path(args.replay)/'design.json').read_text())
    (root/'design.json').write_text(json.dumps(design,indent=2));e.run(args)
