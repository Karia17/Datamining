"""Round 3: test author signal jointly with lexical/scientific title features.

Author vocabulary/IDF is fitted only on fit rows. The zero-author-weight arm
controls for the joint-kernel change. No IDs, DOI or hidden test labels are used.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVR
import evaluate_specter2 as e

GRID=[dict(kind='author_joint_svr',C=c,author_weight=w) for c in [.3,1.,3.] for w in [0.,.1,.25]]


def predictions(embeddings,frame,fit,valid,banks):
    a=banks[0].predict(fit,valid,e.b.Spec(gamma_factor=2.))
    c=banks[1].predict(fit,valid,e.b.Spec(gamma_factor=2.))
    out={'baseline':.4*a[:,3]+.5*a[:,2]+.1*c[:,2]}
    x,v=banks[0].get_features(fit,valid,False,False)
    enc=TfidfVectorizer(analyzer=e.b.author_tokens,sublinear_tf=True)
    ax=enc.fit_transform(frame.authors.iloc[fit]);av=enc.transform(frame.authors.iloc[valid])
    ak=(ax@ax.T).toarray();akv=(av@ax.T).toarray()
    mini=banks[0].embeddings
    gamma=2/(mini[fit].shape[1]*mini[fit].var())
    common=.4*(x@x.T).toarray()/2+.3*rbf_kernel(mini[fit],mini[fit],gamma=gamma)
    commonv=.4*(v@x.T).toarray()/2+.3*rbf_kernel(mini[valid],mini[fit],gamma=gamma)
    gain=(frame.Label.iloc[fit].to_numpy(float)-1)/4
    for name,emb in embeddings.items():
        gamma=2/(emb[fit].shape[1]*emb[fit].var())
        content=common+.3*rbf_kernel(emb[fit],emb[fit],gamma=gamma)
        contentv=commonv+.3*rbf_kernel(emb[valid],emb[fit],gamma=gamma)
        for i,config in enumerate(GRID):
            w=config['author_weight'];k=(1-w)*content+w*ak;kv=(1-w)*contentv+w*akv
            m=SVR(kernel='precomputed',C=config['C'],epsilon=.05).fit(k,gain)
            t=m.predict(k);p=m.predict(kv)
            out[f'{name}:{i}']=(p-t.mean())/max(t.std(),1e-12)
    for bank in banks:bank.clear()
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache-zip',default='specter2_cache.zip');p.add_argument('--out',required=True)
    p.add_argument('--seed',type=int,default=20261111,choices=[20261111,20261113]);p.add_argument('--replay')
    args=p.parse_args();e.GRID=GRID;e.model_predictions=predictions
    root=Path(args.out);root.mkdir(parents=True,exist_ok=True)
    if (root/'design.json').exists():raise ValueError('Use a fresh output directory.')
    (root/'design.json').write_text(json.dumps(dict(experiment='joint_author_content_kernel',grid=GRID,
        source_sha256=e.sha(__file__),content_weights=dict(tfidf=.4,minilm=.3,specter2=.3),
        rationale='Test whether author identity complements text for personal reading preference; zero author weight is a control.',
        development_caveat='Adaptive development CV; report both seeds before promoting.'),indent=2))
    e.run(args)
