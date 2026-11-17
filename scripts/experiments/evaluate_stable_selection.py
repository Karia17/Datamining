"""Penalize unstable inner-fold improvements while keeping the round-12 models."""
import argparse
import json
from pathlib import Path
import numpy as np
import evaluate_specter2 as e
import evaluate_recall_target as prior
from evaluate_dual_adapter import load_combined

PENALTY=.5


def select(preds,gain,ids,family):
    control=dict(model='baseline',weight=0.,threshold=-.3)
    base=np.array([e.b.metric(gain[v],e.priority(p,control),ids[v])[2] for v,p in preds])
    if family=='baseline':return dict(**control,inner_S=float(base.mean()))
    best=None
    for i in range(len(prior.GRID)):
        for w in e.WEIGHTS:
            for threshold in e.THRESHOLDS:
                rule=dict(model=f'{family}:{i}',weight=w,threshold=threshold)
                scores=np.array([e.b.metric(gain[v],e.priority(p,rule),ids[v])[2] for v,p in preds])
                improvement=scores-base
                dispersion=float(improvement.std(ddof=1)) if len(improvement)>1 else 0.
                utility=float(improvement.mean())-PENALTY*dispersion
                if best is None or utility>best['robust_inner_score']+1e-12:
                    best=dict(**rule,inner_S=float(scores.mean()),robust_inner_score=utility,
                              inner_delta_sd=dispersion,selection_penalty=PENALTY)
    return best


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache-zip',default='specter2_regression_cache.zip')
    parser.add_argument('--model-lock',default='runs/specter2_regression_preparation/model_lock.json')
    parser.add_argument('--out',required=True)
    parser.add_argument('--seed',type=int,default=20261111,choices=[20261111,20261113])
    parser.add_argument('--replay')
    args=parser.parse_args()
    e.load_cache=load_combined;e.model_predictions=prior.predictions;e.GRID=prior.GRID;e.select=select
    root=Path(args.out);root.mkdir(parents=True,exist_ok=True)
    design=dict(experiment='stable_inner_improvement_selection',grid=prior.GRID,penalty=PENALTY,
        source_sha256={f:e.sha(f) for f in [__file__,'evaluate_recall_target.py','evaluate_specter2.py','evaluate_dual_adapter.py','optimize_ensemble.py']},
        proximity_cache_sha256=e.sha('specter2_cache.zip'),regression_cache_sha256=e.sha(args.cache_zip),
        rationale='Averaging and broader blend searches improve some outer folds but lose others. Prefer configurations with consistent improvement over baseline within the existing inner folds.',
        rule='Within each family, maximize mean(inner S minus baseline S) - 0.5 * sample SD of paired differences.',
        family_choice='Preserve mean actual inner S for selecting family. Report inner_S as the actual mean, not the penalized criterion.',
        development_caveat='Adaptive local CV; penalty fixed before this run; no outer/test label use in selection.')
    if (root/'design.json').exists():raise ValueError('Use a fresh output directory.')
    if args.replay:assert design==json.loads((Path(args.replay)/'design.json').read_text())
    (root/'design.json').write_text(json.dumps(design,indent=2));e.run(args)
