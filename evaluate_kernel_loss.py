"""Compare SVR error tolerance and squared-loss regression on fixed dual kernels."""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVR
import evaluate_specter2 as e
from evaluate_dual_adapter import load_combined


def grid(loss):
    if loss=='svr':
        return [dict(kind='svr_epsilon',C=c,worthwhile_bonus=w,epsilon=eps)
                for c in [3.,10.] for w in [0.,.25,.5] for eps in [.01,.05,.1]]
    return [dict(kind='dual_kernel_ridge',alpha=a,worthwhile_bonus=w)
            for a in [.03,.1,.3,1.] for w in [0.,.25,.5]]


GRID=grid('svr')


def predictions(embeddings,frame,fit,valid,banks):
    a=banks[0].predict(fit,valid,e.b.Spec(gamma_factor=2.))
    c=banks[1].predict(fit,valid,e.b.Spec(gamma_factor=2.))
    out={'baseline':.4*a[:,3]+.5*a[:,2]+.1*c[:,2]}
    gain=(frame.Label.iloc[fit].to_numpy(float)-1)/4
    bonuses=[0.,.25,.5]
    targets=np.column_stack([(gain+w*(gain>0))/(1+w) for w in bonuses])
    for name,emb in embeddings.items():
        kernels=[]
        for x in np.split(emb,2,axis=1):
            gamma=1/(x[fit].shape[1]*x[fit].var())
            kernels.append((rbf_kernel(x[fit],x[fit],gamma=gamma),rbf_kernel(x[valid],x[fit],gamma=gamma)))
        k=(kernels[0][0]+kernels[1][0])/2;kv=(kernels[0][1]+kernels[1][1])/2
        ridge={}
        for i,config in enumerate(GRID):
            column=bonuses.index(config['worthwhile_bonus'])
            if config['kind']=='svr_epsilon':
                model=SVR(kernel='precomputed',C=config['C'],epsilon=config['epsilon']).fit(k,targets[:,column])
                t=model.predict(k);p=model.predict(kv)
            else:
                alpha=config['alpha']
                if alpha not in ridge:
                    mean=targets.mean(axis=0)
                    model=KernelRidge(kernel='precomputed',alpha=alpha).fit(k,targets-mean)
                    ridge[alpha]=(model.predict(k)+mean,model.predict(kv)+mean)
                t=ridge[alpha][0][:,column];p=ridge[alpha][1][:,column]
            out[f'{name}:{i}']=(p-t.mean())/max(t.std(),1e-12)
    for bank in banks:bank.clear()
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--loss',choices=['svr','ridge'],required=True)
    parser.add_argument('--cache-zip',default='specter2_regression_cache.zip')
    parser.add_argument('--model-lock',default='runs/specter2_regression_preparation/model_lock.json')
    parser.add_argument('--out',required=True)
    parser.add_argument('--seed',type=int,default=20261111,choices=[20261111,20261113])
    parser.add_argument('--replay')
    args=parser.parse_args();GRID=grid(args.loss)
    e.load_cache=load_combined;e.model_predictions=predictions;e.GRID=GRID
    root=Path(args.out);root.mkdir(parents=True,exist_ok=True)
    design=dict(experiment='kernel_loss_'+args.loss,grid=GRID,
        source_sha256={f:e.sha(f) for f in [__file__,'evaluate_specter2.py','evaluate_dual_adapter.py','optimize_ensemble.py']},
        proximity_cache_sha256=e.sha('specter2_cache.zip'),regression_cache_sha256=e.sha(args.cache_zip),
        rationale='Aligned targets and averaging did not improve primary CV. Test SVR tolerance around .05 and squared-loss conditional-mean regression using the same dual kernels.',
        controlled='Frozen representations, equal dual RBF, gamma factor 1, bonus-adjusted train target, unchanged baseline and inner blending/cutoff grids.',
        development_caveat='Adaptive development CV, no hidden labels or leaderboard-derived training targets.')
    if (root/'design.json').exists():raise ValueError('Use a fresh output directory.')
    if args.replay:assert design==json.loads((Path(args.replay)/'design.json').read_text())
    (root/'design.json').write_text(json.dumps(design,indent=2));e.run(args)
