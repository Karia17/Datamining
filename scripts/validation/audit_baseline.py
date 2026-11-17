"""Audit local repeatability and OOF errors without modifying historical results."""
import json
import platform
import sys
from pathlib import Path

# Cho phép chạy trực tiếp từ gốc repo sau khi tách thư mục validation.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import onnxruntime as ort
from threadpoolctl import threadpool_limits
import optimize_ensemble as b
from scripts.preparation import compare_mpnet as c
from scripts.experiments.venue_models import predictions
from scripts.experiments.advanced_search import priority


def run():
    out = Path('runs/baseline_repro')
    tr = pd.read_csv('train.csv', dtype=str, keep_default_na=False)
    te = pd.read_csv('test_clean.csv', dtype=str, keep_default_na=False)
    for d in [tr, te]: d.title = d.title.map(b.clean_title)
    frame = pd.concat([tr, te], ignore_index=True)
    embs = [np.load(f'cache/{name}_74ac9e973bcd0e15.npy') for name in ['minilm','mpnet']]
    tok, session = b.load_minilm(Path('cache/minilm'))
    fresh = [np.vstack([b._encode_titles(d.title.tolist(), tok, session) for d in [tr,te]]),
             np.vstack([c.encode_mpnet(d.title.tolist(), Path('cache')) for d in [tr,te]])]
    report = {'platform': platform.platform(), 'processor': platform.processor(), 'onnxruntime': ort.__version__,
              'embedding_repeat_max_abs': {name: float(np.abs(a-z).max()) for name,a,z in zip(['minilm','mpnet'],embs,fresh)}}
    g = (tr.Label.to_numpy(float)-1)/4
    rows = []
    rule = dict(model='baseline', mode='z', mix=1., threshold=-.3)
    folds = json.loads(Path('results/fold_manifest.json').read_text())
    with threadpool_limits(limits=1):
        for fold in folds:
            fit, val = np.array(fold['fit']), np.array(fold['valid'])
            pr = priority(predictions(frame, embs, fit, val), rule)
            q,r,s = b.metric(g[val],pr,tr.id.to_numpy()[val])
            rows.append(dict(fold=fold['fold'],Q=q,R=r,S=s))
        pr = priority(predictions(frame, embs, np.arange(len(tr)), np.arange(len(tr),len(frame))), rule)
    pd.DataFrame(rows).to_csv(out/'baseline_repeat_scores.csv',index=False)
    b.validate_submission(pd.DataFrame({'id':te.id,'priority':pr}),te,out/'submission_baseline_repeat.csv')
    report['repeat_S_mean'] = float(np.mean([r['S'] for r in rows]))
    report['repeat_submission_byte_equal'] = (out/'submission_baseline.csv').read_bytes() == (out/'submission_baseline_repeat.csv').read_bytes()
    old = pd.read_csv('results/submission_retained.csv',dtype={'id':str})
    new = pd.read_csv(out/'submission_baseline.csv',dtype={'id':str})
    switches = old.id[(old.priority>0)!=(new.priority>0)].tolist()
    report['selection_changed_ids_vs_history'] = switches
    report['selected_historical'] = int((old.priority>0).sum())
    report['selected_local'] = int((new.priority>0).sum())
    report['max_abs_on_common_selected'] = float(np.abs(old.priority-new.priority)[(old.priority>0)&(new.priority>0)].max())
    report['historical_status'] = 'Not reproduced exactly: folds/data match; both regenerated embedding hashes differ. Historical arrays unavailable for element-wise comparison. Platform-dependent quantized ONNX numerical differences are a hypothesis, not proven cause.'
    oof = pd.read_csv(out/'oof.csv',dtype={'id':str})
    data = tr.merge(oof[['id','fold','baseline']],on='id',validate='one_to_one')
    data['Label'] = data.Label.astype(int)
    data['false_positive'] = (data.Label==1)&(data.baseline>0)
    data['false_negative'] = (data.Label>1)&(data.baseline==0)
    data.groupby('venue').agg(n=('id','size'),false_positive=('false_positive','sum'),false_negative=('false_negative','sum')).to_csv(out/'error_by_venue.csv')
    data.groupby('Label').agg(n=('id','size'),false_positive=('false_positive','sum'),false_negative=('false_negative','sum')).to_csv(out/'error_by_label.csv')
    data[data.false_positive|data.false_negative].sort_values(['Label','baseline'],ascending=[False,False]).to_csv(out/'oof_error_examples.csv',index=False)
    (out/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__': run()
