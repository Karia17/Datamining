# Derived from evaluate_specter2.py: title-only family plus baseline control.
# Separate file preserves the historical runner for byte-exact replay.
"""Grouped nested evaluation of frozen SPECTER2, strictly joined by split + ID.

Main folds are read from historical manifest. All tuning uses inner folds.
Run again with --seed 20261113 for split sensitivity, --replay RUN for exact rules.
"""
import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits
import optimize_ensemble as b

VARIANTS = ['title_only']
GRID = ([{'kind':'ridge', 'alpha':a} for a in [1.,10.,100.]] +
        [{'kind':'svr','C':c,'gamma_factor':g} for c in [.3,1.,3.] for g in [1.,2.]])
WEIGHTS = [.1,.25,.5,1.]
THRESHOLDS = [-.6,-.5,-.4,-.3,-.2,-.1,0.]


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_cache(path, train, test, model_lock='runs/specter2_preparation/model_lock.json'):
    expected = [('train', x) for x in train.id] + [('test', x) for x in test.id]
    with zipfile.ZipFile(path) as z:
        m = json.loads(z.read('cache_manifest.json'))
        assert m['complete'] and m['config']['rows'] == len(expected), 'Partial cache rejected.'
        assert hashlib.sha256(z.read('papers.csv')).hexdigest() == m['config']['papers_sha256']
        provenance = json.loads(z.read('abstract_manifest.json'))
        assert provenance['papers_sha256'] == m['config']['papers_sha256']
        for filename, digest in provenance['input_sha256'].items():
            assert filename in ['train.csv', 'test_clean.csv'] and sha(filename) == digest
        lock = json.loads(z.read('model_lock.json'))
        assert lock == m['config']['lock']
        assert lock == json.loads(Path(model_lock).read_text())
        assert m['config']['pooling'] == 'CLS' and m['config']['max_length'] == 512
        paper_rows = pd.read_csv(io.BytesIO(z.read('papers.csv')),dtype=str,keep_default_na=False)
        assert set(zip(paper_rows.split,paper_rows.id)) == set(expected) and len(paper_rows)==len(expected)
        result = {}
        for variant in VARIANTS:
            by_id = {}
            for shard in m['shards']:
                if shard['variant'] != variant: continue
                raw = z.read(shard['file'])
                assert hashlib.sha256(raw).hexdigest() == shard['sha256']
                with np.load(io.BytesIO(raw), allow_pickle=False) as s:
                    assert s['embeddings'].shape == (shard['rows'],768)
                    assert len(s['ids']) == len(s['splits']) == shard['rows']
                    assert np.isfinite(s['embeddings']).all()
                    for split, ident, embedding in zip(s['splits'],s['ids'],s['embeddings']):
                        key = (str(split),str(ident))
                        assert key not in by_id, 'Duplicate split/ID in cache.'
                        by_id[key] = embedding
            assert set(by_id) == set(expected), 'Missing or extra record in cache.'
            e = np.stack([by_id[k] for k in expected]).astype(np.float64)
            norms = np.linalg.norm(e,axis=1,keepdims=True)
            assert (norms>0).all()
            result[variant] = e / norms  # per-record, no corpus fitting
    return result, m


def model_predictions(embeddings, frame, fit, valid, banks):
    # Established three-branch baseline, all learned statistics from fit rows.
    a = banks[0].predict(fit,valid,b.Spec(gamma_factor=2.))
    c = banks[1].predict(fit,valid,b.Spec(gamma_factor=2.))
    base = .4*a[:,3]+.5*a[:,2]+.1*c[:,2]
    out = {'baseline':base}
    gain = (frame.Label.iloc[fit].to_numpy(float)-1)/4
    for name,e in embeddings.items():
        x,v = e[fit],e[valid]
        for i,config in enumerate(GRID):
            if config['kind']=='ridge':
                model = Ridge(alpha=config['alpha'])
            else:
                model = SVR(C=config['C'],epsilon=.05,gamma=config['gamma_factor']/(x.shape[1]*x.var()))
            model.fit(x,gain)
            t = model.predict(x)
            out[f'{name}:{i}'] = (model.predict(v)-t.mean())/max(t.std(),1e-12)
    for bank in banks: bank.clear()
    return out


def priority(pred, rule):
    score = pred['baseline'] if rule['model']=='baseline' else (1-rule['weight'])*pred['baseline'] + rule['weight']*pred[rule['model']]
    return np.where(score>=rule['threshold'],10*expit(score),0.)


def select(preds, gain, ids, family):
    rules = [dict(model='baseline',weight=0.,threshold=-.3)] if family=='baseline' else [
        dict(model=f'{family}:{i}',weight=w,threshold=t) for i in range(len(GRID)) for w in WEIGHTS for t in THRESHOLDS]
    best = None
    for rule in rules:
        score = float(np.mean([b.metric(gain[v],priority(p,rule),ids[v])[2] for v,p in preds]))
        if best is None or score>best['inner_S']+1e-12:
            best = dict(**rule,inner_S=score)
    return best


def run(args):
    out = Path(args.out)
    if (out/'run_manifest.json').exists():
        raise ValueError('Use a new output directory; completed evidence is immutable.')
    out.mkdir(parents=True,exist_ok=True)
    tr = pd.read_csv('train.csv',dtype=str,keep_default_na=False)
    te = pd.read_csv('test_clean.csv',dtype=str,keep_default_na=False)
    b.check_inputs(tr,te)
    historical = json.loads(Path('results/run_manifest.json').read_text())['input_sha256']
    assert all(sha(p)==h for p,h in historical.items())
    for d in [tr,te]: d.title=d.title.map(b.clean_title)
    embeddings, cache_manifest = load_cache(args.cache_zip,tr,te,getattr(args,'model_lock','runs/specter2_preparation/model_lock.json'))
    frame = pd.concat([tr,te],ignore_index=True); ix=np.arange(len(tr)); ids=tr.id.to_numpy()
    gain=(tr.Label.to_numpy(float)-1)/4
    old_embeddings=[np.load(f'cache/{name}_74ac9e973bcd0e15.npy') for name in ['minilm','mpnet']]
    banks=[b.Predictions(frame,e,out) for e in old_embeddings]
    if args.seed == 20261111:
        folds=json.loads(Path('results/fold_manifest.json').read_text())
    else:
        folds=[dict(fold=k,fit=f.tolist(),valid=v.tolist(),inner=[dict(fit=a.tolist(),valid=z.tolist())
            for a,z in b.fold_indices(tr,f,3,20262113+k)]) for k,(f,v) in enumerate(b.fold_indices(tr,ix,5,args.seed))]
    assert sorted(j for fold in folds for j in fold['valid']) == ix.tolist()
    groups=tr.title.map(b.group_key).to_numpy()
    for fold in folds:
        assert set(fold['fit'])|set(fold['valid']) == set(ix)
        for f in [fold]+fold['inner']:
            assert not set(groups[f['fit']]) & set(groups[f['valid']])
        assert sorted(j for f in fold['inner'] for j in f['valid']) == sorted(fold['fit'])
    replay = Path(args.replay) if args.replay else None
    inputs=dict(seed=args.seed,cache_zip_sha256=sha(args.cache_zip),input_sha256=historical,
        baseline_embedding_sha256={p.name:sha(p) for p in Path('cache').glob('*_74ac9e973bcd0e15.npy')},
        grid=GRID,weights=WEIGHTS,thresholds=THRESHOLDS,fold_manifest_sha256=sha('results/fold_manifest.json'),
        status='running',target=0.66600)
    if replay:
        previous=json.loads((replay/'run_manifest.json').read_text())
        for k in inputs:
            if k!='status': assert inputs[k]==previous[k], f'Replay mismatch: {k}'
    (out/'run_manifest.json').write_text(json.dumps(inputs,indent=2))
    (out/'fold_manifest.json').write_text(json.dumps(folds,indent=2))
    oof=pd.DataFrame({'id':tr.id,'Label':tr.Label,'fold':-1}); rows=[]; choices=[]
    with threadpool_limits(limits=1):
        for fold in folds:
            fit,val=np.array(fold['fit']),np.array(fold['valid']); k=fold['fold']
            print('Outer',k+1,'seed',args.seed,flush=True)
            if replay:
                rules=json.loads((replay/'choices.json').read_text())[k]['rules']
            else:
                preds=[(np.array(f['valid']),model_predictions(embeddings,frame,np.array(f['fit']),np.array(f['valid']),banks)) for f in fold['inner']]
                rules={family:select(preds,gain,ids,family) for family in ['baseline']+VARIANTS}
                winner=max(rules,key=lambda family:rules[family]['inner_S'])
                rules['inner_selected']=dict(rules[winner],selected_family=winner)
            pred=model_predictions(embeddings,frame,fit,val,banks)
            for family,rule in rules.items():
                pr=priority(pred,rule); q,r,s=b.metric(gain[val],pr,ids[val])
                rows.append(dict(family=family,fold=k,Q=q,R=r,S=s)); oof.loc[val,family]=pr
            oof.loc[val,'fold']=k; choices.append(dict(fold=k,rules=rules))
            pd.DataFrame(rows).to_csv(out/'fold_scores.csv',index=False); oof.to_csv(out/'oof.csv',index=False)
            (out/'choices.json').write_text(json.dumps(choices,indent=2))
        summary=pd.DataFrame(rows).groupby('family').agg(S_mean=('S','mean'),S_sd=('S','std'),Q_mean=('Q','mean'),R_mean=('R','mean'))
        summary['delta_vs_baseline']=summary.S_mean-summary.loc['baseline','S_mean']
        summary.to_csv(out/'comparison.csv')
        paired=pd.DataFrame(rows).pivot(index='fold',columns='family',values='S')
        paired.subtract(paired.baseline,axis=0).to_csv(out/'fold_deltas.csv')
        if replay:
            final=json.loads((replay/'final_choices.json').read_text())
        else:
            preds=[(v,model_predictions(embeddings,frame,f,v,banks)) for f,v in b.fold_indices(tr,ix,4,args.seed+1000)]
            final={family:select(preds,gain,ids,family) for family in ['baseline']+VARIANTS}
        winner=max(final,key=lambda family:final[family]['inner_S'])
        (out/'final_choices.json').write_text(json.dumps(final,indent=2))
        pred=model_predictions(embeddings,frame,ix,np.arange(len(tr),len(frame)),banks)
        for family,rule in final.items():
            b.validate_submission(pd.DataFrame({'id':te.id,'priority':priority(pred,rule)}),te,out/f'submission_{family}.csv')
        (out/'submission_candidate.csv').write_bytes((out/f'submission_{winner}.csv').read_bytes())
    inputs.update(status='complete',winner_by_full_train_inner=winner,
        procedure_S=float(summary.loc['inner_selected','S_mean']),
        exceeds_target=bool(summary.loc['inner_selected','S_mean']>.666),
        next_step='Replay saved rules and report seed 20261113 if target exceeded; otherwise inspect OOF errors before next experiment.',
        public_score=None)
    (out/'run_manifest.json').write_text(json.dumps(inputs,indent=2))
    print(summary.to_string()); print('Candidate is for review; no Kaggle submission performed.')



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
