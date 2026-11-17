"""Train-fold PCA whitening of scientific embeddings, followed by SVR.

Round 4 adapters give only modest gains. Test whether variance concentrated in
shared embedding directions obscures preference signal. PCA is fitted inside
every inner/outer training fold; no validation/test statistics enter whitening.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from sklearn.svm import SVR
import evaluate_specter2 as e

GRID=[dict(kind='whitened_svr',components=n,C=c,gamma_factor=1.) for n in [32,128,256] for c in [.3,1.,3.]]


def predictions(embeddings,frame,fit,valid,banks):
    a=banks[0].predict(fit,valid,e.b.Spec(gamma_factor=2.))
    c=banks[1].predict(fit,valid,e.b.Spec(gamma_factor=2.))
    out={'baseline':.4*a[:,3]+.5*a[:,2]+.1*c[:,2]}
    gain=(frame.Label.iloc[fit].to_numpy(float)-1)/4
    for name,emb in embeddings.items():
        transformed={}
        for i,config in enumerate(GRID):
            n=min(config['components'],len(fit)-1,emb.shape[1])
            if n not in transformed:
                pca=PCA(n_components=n,whiten=True,svd_solver='full')
                x=normalize(pca.fit_transform(emb[fit]));v=normalize(pca.transform(emb[valid]))
                transformed[n]=(x,v)
            x,v=transformed[n]
            m=SVR(C=config['C'],epsilon=.05,gamma=config['gamma_factor']/(x.shape[1]*x.var())).fit(x,gain)
            t=m.predict(x);p=m.predict(v)
            out[f'{name}:{i}']=(p-t.mean())/max(t.std(),1e-12)
    for bank in banks:bank.clear()
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache-zip',default='specter2_regression_cache.zip');p.add_argument('--out',required=True)
    p.add_argument('--model-lock',default='runs/specter2_regression_preparation/model_lock.json')
    p.add_argument('--seed',type=int,default=20261111,choices=[20261111,20261113]);p.add_argument('--replay')
    args=p.parse_args();e.GRID=GRID;e.model_predictions=predictions
    root=Path(args.out);root.mkdir(parents=True,exist_ok=True)
    if (root/'design.json').exists():raise ValueError('Use a fresh output directory.')
    (root/'design.json').write_text(json.dumps(dict(experiment='PCA_whitened_SPECTER2',grid=GRID,
        source_sha256=e.sha(__file__),normalization='PCA whitening fitted on fit rows, then per-row L2',
        rationale='Test removal of dominant common embedding directions; avoid using held-out covariance.',
        development_caveat='Adaptive development CV; not an untouched test.'),indent=2))
    e.run(args)
