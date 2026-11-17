"""Reduce hyperparameter selection noise by averaging related SVR target models."""
import argparse
import json
from pathlib import Path
import numpy as np
import evaluate_specter2 as e
import evaluate_recall_target as prior
from evaluate_dual_adapter import load_combined

GRID=[dict(kind='target_average',members=members) for members in [[0,1,2],[3,4,5],[0,1,2,3,4,5]]]


def predictions(embeddings,frame,fit,valid,banks):
    original=prior.predictions(embeddings,frame,fit,valid,banks)
    out={'baseline':original['baseline']}
    for name in e.VARIANTS:
        for i,config in enumerate(GRID):
            out[f'{name}:{i}']=np.mean([original[f'{name}:{j}'] for j in config['members']],axis=0)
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
    design=dict(experiment='average_related_target_models',grid=GRID,component_grid=prior.GRID,
        source_sha256={f:e.sha(f) for f in [__file__,'evaluate_recall_target.py','evaluate_specter2.py','evaluate_dual_adapter.py','optimize_ensemble.py']},
        proximity_cache_sha256=e.sha('specter2_cache.zip'),regression_cache_sha256=e.sha(args.cache_zip),
        rationale='Round13 more flexible blending failed to improve both seeds. Reduce selection variance by averaging standardized related target models before inner-selected blending/cutoff.',
        development_caveat='Adaptive local CV; only train-fold labels; no leaderboard-derived targets.')
    if (root/'design.json').exists():raise ValueError('Use a fresh output directory.')
    if args.replay:assert design==json.loads((Path(args.replay)/'design.json').read_text())
    (root/'design.json').write_text(json.dumps(design,indent=2));e.run(args)
