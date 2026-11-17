"""Adaptive follow-up stability check, not an untouched test."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
import advanced_search as a
from venue_models import predictions

def run(train_path,test_path,cache,out):
 out=Path(out);out.mkdir(exist_ok=True,parents=True)
 tr=pd.read_csv(train_path,dtype=str,keep_default_na=False);te=pd.read_csv(test_path,dtype=str,keep_default_na=False)
 for d in [tr,te]:d.title=d.title.map(a.b.clean_title)
 frame=pd.concat([tr,te],ignore_index=True);g=(tr.Label.to_numpy(float)-1)/4;ids=tr.id.to_numpy();ix=np.arange(len(tr));embs=[np.load(Path(cache)/f'{n}_74ac9e973bcd0e15.npy') for n in ['minilm','mpnet']]
 rows=[];choices=[]
 with threadpool_limits(limits=1):
  for k,(fit,val) in enumerate(a.b.fold_indices(tr,ix,5,20261113)):
   print('Replication outer',k+1,flush=True)
   preds=[(v,predictions(frame,embs,f,v)) for f,v in a.b.fold_indices(tr,fit,3,20262113+k)]
   p=predictions(frame,embs,fit,val)
   for family in ['baseline','venue_interactions']:
    rule=a.select(preds,g,ids,family);choices.append(dict(fold=k,family=family,**rule));pr=a.priority(p,rule)
    for scope in ['all','four_venues']:
     mask=np.ones(len(val),bool) if scope=='all' else tr.venue.iloc[val].to_numpy()!='iclp'
     q,r,s=a.b.metric(g[val][mask],pr[mask],ids[val][mask]);rows.append(dict(fold=k,family=family,scope=scope,Q=q,R=r,S=s))
   print(rows[-4:],flush=True)
   pd.DataFrame(rows).to_csv(out/'replication_scores.csv',index=False)
 pd.DataFrame(rows).groupby(['scope','family']).agg(S_mean=('S','mean'),S_sd=('S','std')).to_csv(out/'replication_summary.csv')
 (out/'replication_choices.json').write_text(json.dumps(choices,indent=2))
 print('Replication complete',flush=True)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--train',required=True);p.add_argument('--test',required=True);p.add_argument('--cache',required=True);p.add_argument('--out',required=True);v=p.parse_args();run(v.train,v.test,v.cache,v.out)
