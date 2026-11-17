"""Refine lexical/semantic blend and cutoffs around the validated recall-target pipeline."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
import evaluate_specter2 as e
import evaluate_recall_target as target
from evaluate_dual_adapter import load_combined

GRID=[dict(**cfg,target_index=i,lexical_fraction=f)
      for i,cfg in enumerate(target.GRID) for f in [.25,.4,.55]]
WEIGHTS=[.1,.25,.375,.5,1.]
THRESHOLDS=[-.6,-.5,-.4,-.35,-.3,-.25,-.2,-.1,0.]


def predictions(embeddings,frame,fit,valid,banks):
    a=banks[0].predict(fit,valid,e.b.Spec(gamma_factor=2.))
    c=banks[1].predict(fit,valid,e.b.Spec(gamma_factor=2.))
    prior=target.predictions(embeddings,frame,fit,valid,banks)
    out={'baseline':prior['baseline']}
    for name in e.VARIANTS:
        for i,config in enumerate(GRID):
            out[f'{name}:{i}']=np.stack([prior[f"{name}:{config['target_index']}"],a[:,3],a[:,2],c[:,2]])
    return out


def priority(pred,rule):
    if rule['model']=='baseline':
        score=pred['baseline']
    else:
        specter,lexical,minilm,mpnet=pred[rule['model']]
        f=GRID[int(rule['model'].split(':')[-1])]['lexical_fraction']
        old=f*lexical+(.9-f)*minilm+.1*mpnet
        score=rule['weight']*specter+(1-rule['weight'])*old
    return np.where(score>=rule['threshold'],10*expit(score),0.)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache-zip',default='specter2_regression_cache.zip')
    parser.add_argument('--model-lock',default='runs/specter2_regression_preparation/model_lock.json')
    parser.add_argument('--out',required=True)
    parser.add_argument('--seed',type=int,default=20261111,choices=[20261111,20261113])
    parser.add_argument('--replay')
    args=parser.parse_args()
    e.load_cache=load_combined;e.model_predictions=predictions;e.priority=priority
    e.GRID=GRID;e.WEIGHTS=WEIGHTS;e.THRESHOLDS=THRESHOLDS
    root=Path(args.out);root.mkdir(parents=True,exist_ok=True)
    design=dict(experiment='refined_recall_blend',grid=GRID,weights=WEIGHTS,thresholds=THRESHOLDS,
        source_sha256={f:e.sha(f) for f in [__file__,'evaluate_recall_target.py','evaluate_specter2.py','evaluate_dual_adapter.py','optimize_ensemble.py']},
        proximity_cache_sha256=e.sha('specter2_cache.zip'),regression_cache_sha256=e.sha(args.cache_zip),
        rationale='Round 12 improved Q but reduced R; test more precise cutoffs and lexical/dense mixing rather than keeping the original baseline mix fixed.',
        controlled='Same data, frozen caches, target models, fixed outer folds, train-only z normalization.',
        blend='w*SPECTER2 + (1-w)*(f*TFIDF_Ridge + (0.9-f)*MiniLM_SVR + 0.1*MPNet_SVR)',
        development_caveat='Adaptive development CV. All per-fold and final choices use inner CV.')
    if (root/'design.json').exists():raise ValueError('Use a fresh output directory.')
    if args.replay:assert design==json.loads((Path(args.replay)/'design.json').read_text())
    (root/'design.json').write_text(json.dumps(design,indent=2))
    e.run(args)
