"""Trade off expected gain and worthwhile recall within one SVR target."""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVR
import evaluate_specter2 as e
from evaluate_dual_adapter import load_combined

GRID=[dict(kind='recall_target_svr',C=c,worthwhile_bonus=w)
      for c in [3.,10.] for w in [0.,.25,.5]]


def predictions(embeddings,frame,fit,valid,banks):
    a=banks[0].predict(fit,valid,e.b.Spec(gamma_factor=2.))
    c=banks[1].predict(fit,valid,e.b.Spec(gamma_factor=2.))
    out={'baseline':.4*a[:,3]+.5*a[:,2]+.1*c[:,2]}
    gain=(frame.Label.iloc[fit].to_numpy(float)-1)/4
    for name,emb in embeddings.items():
        kernels=[]
        for x in np.split(emb,2,axis=1):
            gamma=1/(x[fit].shape[1]*x[fit].var())
            kernels.append((rbf_kernel(x[fit],x[fit],gamma=gamma),
                            rbf_kernel(x[valid],x[fit],gamma=gamma)))
        k=(kernels[0][0]+kernels[1][0])/2
        kv=(kernels[0][1]+kernels[1][1])/2
        for i,config in enumerate(GRID):
            bonus=config['worthwhile_bonus']
            target=(gain+bonus*(gain>0))/(1+bonus)
            model=SVR(kernel='precomputed',C=config['C'],epsilon=.05).fit(k,target)
            t=model.predict(k);p=model.predict(kv)
            out[f'{name}:{i}']=(p-t.mean())/max(t.std(),1e-12)
    for bank in banks:bank.clear()
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache-zip',default='specter2_regression_cache.zip')
    parser.add_argument('--model-lock',default='runs/specter2_regression_preparation/model_lock.json')
    parser.add_argument('--out',required=True)
    parser.add_argument('--seed',type=int,default=20261111,choices=[20261111,20261113])
    parser.add_argument('--replay')
    args=parser.parse_args()
    e.load_cache=load_combined;e.model_predictions=predictions;e.GRID=GRID
    root=Path(args.out);root.mkdir(parents=True,exist_ok=True)
    design=dict(experiment='recall_adjusted_training_target',grid=GRID,
        source_sha256={f:e.sha(f) for f in [__file__,'evaluate_specter2.py','evaluate_dual_adapter.py','optimize_ensemble.py']},
        proximity_cache_sha256=e.sha('specter2_cache.zip'),regression_cache_sha256=e.sha(args.cache_zip),
        kernel='Equal proximity/regression mixture, gamma factor 1',
        target='(gain + bonus * (gain > 0)) / (1 + bonus)',
        rationale='Round-6 OOF misses 200/514 label-2 papers but only 4/272 label-5. Test a smooth shared recall/gain target, with bonus=0 control.',
        development_caveat='Adaptive development CV; target bonus and all choices selected in inner folds, never outer labels.')
    if (root/'design.json').exists():raise ValueError('Use a fresh output directory.')
    if args.replay:assert design==json.loads((Path(args.replay)/'design.json').read_text())
    (root/'design.json').write_text(json.dumps(design,indent=2))
    e.run(args)
