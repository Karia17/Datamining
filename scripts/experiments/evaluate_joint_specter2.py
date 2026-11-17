"""Round 2: joint lexical/semantic kernels, gain vs gain+worthwhile targets.

Motivation from round-1 OOF: recall improves at a cost to precision; combining
independently fitted z scores may lose interactions. Compare joint fitting using
identical folds and inner tuning. This is adaptive development CV, not a new test.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVR
import evaluate_specter2 as e

GRID = ([dict(kind='joint_svr', C=c, recall_weight=w) for c in [.3,1.,3.] for w in [0.,.25]] +
        [dict(kind='joint_ridge',alpha=a,recall_weight=0.) for a in [.1,1.]])


def predictions(embeddings,frame,fit,valid,banks):
    a=banks[0].predict(fit,valid,e.b.Spec(gamma_factor=2.))
    c=banks[1].predict(fit,valid,e.b.Spec(gamma_factor=2.))
    out={'baseline':.4*a[:,3]+.5*a[:,2]+.1*c[:,2]}
    x,v=banks[0].get_features(fit,valid,False,False)
    # Two independently L2-normalized TF-IDF blocks => divide dot product by 2.
    lexical=(x@x.T).toarray()/2; lexical_valid=(v@x.T).toarray()/2
    mini=banks[0].embeddings
    gamma=2/(mini[fit].shape[1]*mini[fit].var())
    common=.4*lexical+.3*rbf_kernel(mini[fit],mini[fit],gamma=gamma)
    common_valid=.4*lexical_valid+.3*rbf_kernel(mini[valid],mini[fit],gamma=gamma)
    gain=(frame.Label.iloc[fit].to_numpy(float)-1)/4
    for name,emb in embeddings.items():
        gamma=2/(emb[fit].shape[1]*emb[fit].var())
        k=common+.3*rbf_kernel(emb[fit],emb[fit],gamma=gamma)
        kv=common_valid+.3*rbf_kernel(emb[valid],emb[fit],gamma=gamma)
        for i,config in enumerate(GRID):
            y=gain+config['recall_weight']*(gain>0)
            if config['kind']=='joint_svr':
                m=SVR(kernel='precomputed',C=config['C'],epsilon=.05).fit(k,y)
                train=m.predict(k);pred=m.predict(kv)
            else:
                coef=solve(k+config['alpha']*np.eye(len(fit)),y-y.mean(),assume_a='pos')
                train=k@coef+y.mean();pred=kv@coef+y.mean()
            out[f'{name}:{i}']=(pred-train.mean())/max(train.std(),1e-12)
    for bank in banks:bank.clear()
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache-zip',default='specter2_cache.zip');p.add_argument('--out',required=True)
    p.add_argument('--seed',type=int,default=20261111,choices=[20261111,20261113]);p.add_argument('--replay')
    args=p.parse_args()
    e.GRID=GRID;e.model_predictions=predictions
    root=Path(args.out);root.mkdir(parents=True,exist_ok=True)
    design=dict(experiment='joint_lexical_semantic_kernel',kernel_weights={'tfidf':.4,'minilm':.3,'specter2':.3},
        gamma_factor=2,grid=GRID,source_sha256=e.sha(__file__),
        rationale='Joint fitting and optional worthwhile target to address OOF false negatives; all tuning in inner CV.',
        development_caveat='Adaptive experiment after inspecting round1 OOF; not an independent test.')
    if (root/'design.json').exists():raise ValueError('Use a fresh output directory.')
    (root/'design.json').write_text(json.dumps(design,indent=2))
    e.run(args)
