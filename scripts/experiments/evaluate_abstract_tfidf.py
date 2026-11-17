"""Test exact lexical information in verified abstracts, with a title-bigram control."""
import argparse
import io
import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
import evaluate_specter2 as e

GRID=[dict(kind='lexical_ridge',alpha=a,abstract_scale=w) for a in [3.,12.,48.] for w in [.25,1.]]
ABSTRACTS=None


def predictions(embeddings,frame,fit,valid,banks):
    a=banks[0].predict(fit,valid,e.b.Spec(gamma_factor=2.))
    c=banks[1].predict(fit,valid,e.b.Spec(gamma_factor=2.))
    out={'baseline':.4*a[:,3]+.5*a[:,2]+.1*c[:,2]}
    gain=(frame.Label.iloc[fit].to_numpy(float)-1)/4
    x,v=banks[0].get_features(fit,valid,True,False)
    enc=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=60000,sublinear_tf=True)
    ax=enc.fit_transform(ABSTRACTS[fit]);av=enc.transform(ABSTRACTS[valid])
    for name in e.VARIANTS:
        features={}
        for i,config in enumerate(GRID):
            scale=config['abstract_scale'] if name=='title_abstract' else 0.
            if scale not in features:
                features[scale]=(sparse.hstack([x,scale*ax],format='csr'),sparse.hstack([v,scale*av],format='csr'))
            tx,tv=features[scale]
            m=Ridge(alpha=config['alpha'],solver='lsqr',tol=1e-7).fit(tx,gain)
            t=m.predict(tx);p=m.predict(tv);rz=(p-t.mean())/max(t.std(),1e-12)
            out[f'{name}:{i}']=.4*rz+.5*a[:,2]+.1*c[:,2]
    for bank in banks:bank.clear()
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache-zip',default='specter2_regression_cache.zip');p.add_argument('--out',required=True)
    p.add_argument('--model-lock',default='runs/specter2_regression_preparation/model_lock.json')
    p.add_argument('--papers',help='Expanded verified papers CSV for the lexical branch.')
    p.add_argument('--seed',type=int,default=20261111,choices=[20261111,20261113]);p.add_argument('--replay')
    args=p.parse_args()
    if args.papers:
        papers=pd.read_csv(args.papers,dtype=str,keep_default_na=False)
        provenance=json.loads(Path(args.papers).with_name('abstract_manifest.json').read_text())
        assert e.sha(args.papers)==provenance['papers_sha256']
        assert all(e.sha(fn)==digest for fn,digest in provenance['input_sha256'].items())
    else:
        with zipfile.ZipFile(args.cache_zip) as z:
            papers=pd.read_csv(io.BytesIO(z.read('papers.csv')),dtype=str,keep_default_na=False)
    assert not papers.duplicated(['split','id']).any() and len(papers)==3090
    lookup={(r.split,r.id):r.abstract for r in papers.itertuples()}
    ABSTRACTS=np.array([lookup[(split,ident)] for split,fn in [('train','train.csv'),('test','test_clean.csv')] for ident in pd.read_csv(fn,dtype=str).id])
    e.GRID=GRID;e.model_predictions=predictions
    root=Path(args.out);root.mkdir(parents=True,exist_ok=True)
    if (root/'design.json').exists():raise ValueError('Use a fresh output directory.')
    (root/'design.json').write_text(json.dumps(dict(experiment='verified_abstract_lexical_features',grid=GRID,
        source_sha256=e.sha(__file__),papers_path=args.papers,papers_sha256=e.sha(args.papers) if args.papers else None,
        rationale='Scientific abstracts may contain exact topic terms lost in pooled embeddings; compare with title bigrams.',
        branch_meaning={'title_only':'title bigram Ridge + MiniLM/MPNet SVR','title_abstract':'same plus abstract TF-IDF fitted only on fit rows'},
        development_caveat='Adaptive development CV; all threshold/model choices remain in inner folds.'),indent=2))
    e.run(args)
