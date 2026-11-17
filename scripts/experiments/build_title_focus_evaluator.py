"""Fork the frozen evaluation runner without changing historical replay dependencies."""
from pathlib import Path

source=Path('evaluate_specter2.py').read_text(encoding='utf-8')
source=source[:source.index("if __name__=='__main__':")]
source=source.replace("VARIANTS = ['title_only', 'title_abstract']","VARIANTS = ['title_only']")
start=source.index('                # Controlled text ablation:')
end=source.index('            pred=model_predictions',start)
source=source[:start]+source[end:]
source='''# Derived from evaluate_specter2.py: title-only family plus baseline control.
# Separate file preserves the historical runner for byte-exact replay.
'''+source
source+='''
from evaluate_kernel_loss import predictions as model_predictions, grid
from evaluate_dual_adapter import load_combined
GRID=grid('svr')


def load_cache(path,train,test,model_lock):
    combined,manifest=load_combined(path,train,test,model_lock)
    return {'title_only':combined['title_only']},manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache-zip',default='specter2_regression_cache.zip')
    parser.add_argument('--model-lock',default='runs/specter2_regression_preparation/model_lock.json')
    parser.add_argument('--out',required=True)
    parser.add_argument('--seed',type=int,default=20261111,choices=[20261111,20261113])
    parser.add_argument('--replay')
    args=parser.parse_args()
    root=Path(args.out);root.mkdir(parents=True,exist_ok=True)
    design=dict(experiment='title_only_epsilon',grid=GRID,
        source_sha256={f:sha(f) for f in [__file__,'evaluate_kernel_loss.py','evaluate_specter2.py','evaluate_dual_adapter.py','optimize_ensemble.py']},
        proximity_cache_sha256=sha('specter2_cache.zip'),regression_cache_sha256=sha(args.cache_zip),
        rationale='Abstract selection repeatedly hurts development folds. Commit to title-only and evaluate the entire restricted pipeline against baseline; tune C/bonus/epsilon/weight/cutoff only in inner CV.',
        development_caveat='Title-only restriction chosen after observing OOF. Both seeds are development comparisons, not independent holdout confirmation.',
        family_policy='Baseline control or title-only, chosen by inner CV. No abstract-family selection or ablation.')
    if (root/'design.json').exists():raise ValueError('Use a fresh output directory.')
    if args.replay:assert design==json.loads((Path(args.replay)/'design.json').read_text())
    (root/'design.json').write_text(json.dumps(design,indent=2));run(args)
'''
compile(source,'evaluate_title_focus.py','exec')
target=Path('evaluate_title_focus.py')
if target.exists():raise ValueError('Generated runner exists; do not replace completed replay dependencies.')
target.write_text(source,encoding='utf-8')
print('Built title-only evaluation runner.')
