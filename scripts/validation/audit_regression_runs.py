"""Recompute saved metrics and validate submissions from the regression follow-ups."""
import json
import sys
from pathlib import Path

# Cho phép import module gốc khi chạy trực tiếp script này.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import optimize_ensemble as b

NAMES=['specter2_regression_round4','specter2_regression_seed20261113','specter2_whitened_round5',
       'specter2_dual_round6','specter2_dual_seed20261113','specter2_dual_round6_replay',
       'abstract_tfidf_round7','specter2_twohead_round8','expanded_abstract_tfidf_round9',
       'specter2_capacity_round10','minilm_abstract_round11','specter2_recall_target_round12',
       'specter2_recall_target_seed20261113','specter2_recall_target_round12_replay']


def run():
    reports={};summaries=[];test=pd.read_csv('test_clean.csv',dtype=str)
    for name in NAMES:
        root=Path('runs')/name;m=json.loads((root/'run_manifest.json').read_text())
        assert m['status']=='complete'
        scores=pd.read_csv(root/'fold_scores.csv');oof=pd.read_csv(root/'oof.csv',dtype={'id':str})
        errors=[]
        for row in scores.itertuples():
            d=oof[oof.fold==row.fold]
            actual=b.metric((d.Label.to_numpy()-1)/4,d[row.family].to_numpy(),d.id.to_numpy())
            errors.append(float(np.abs(actual-[row.Q,row.R,row.S]).max()))
        assert max(errors)<1e-12
        for path in root.glob('submission_*.csv'):
            sub=pd.read_csv(path,dtype={'id':str})
            assert list(sub.columns)==['id','priority'] and sub.id.tolist()==test.id.tolist()
            assert sub.id.is_unique and np.isfinite(sub.priority).all() and sub.priority.ge(0).all()
        reports[name]=dict(metrics_recomputed=True,max_metric_difference=max(errors),submissions_valid=True)
        d=pd.read_csv(root/'comparison.csv').assign(experiment=name,seed=m['seed']);summaries.append(d)
    out=Path('runs/regression_analysis')
    (out/'verification.json').write_text(json.dumps(reports,indent=2))
    pd.concat(summaries,ignore_index=True).to_csv(out/'comparison_all.csv',index=False)
    print(json.dumps(reports,indent=2))


if __name__=='__main__':run()
