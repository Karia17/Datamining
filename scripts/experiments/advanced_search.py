"""Predeclared grouped nested comparison of classification, hybrid kernels and metadata.
No leaderboard labels or hidden split membership are used.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse,json,time,hashlib,shutil
from pathlib import Path
import numpy as np,pandas as pd
from scipy import sparse
from scipy.special import expit
from scipy.linalg import solve
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits
import optimize_ensemble as b

FAMILIES=['baseline','classification','hybrid_kernel','venue_interactions','combined_selector']

def z(v,t):return (v-t.mean())/max(t.std(),1e-12)
def proba_gain(m,x):
 p=m.predict_proba(x);return p@((m.classes_.astype(float)-1)/4),1-p[:,np.where(m.classes_==1)[0][0]]

def predictions(frame,embs,fit,valid):
 tr=frame.iloc[fit];va=frame.iloc[valid];y=tr.Label.to_numpy(int);g=(y-1)/4
 out={};w=TfidfVectorizer(ngram_range=(1,1),min_df=1,sublinear_tf=True,token_pattern=r'(?u)\b\w+\b',max_features=30000)
 c=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2,sublinear_tf=True,max_features=40000)
 x=sparse.hstack([w.fit_transform(tr.title),c.fit_transform(tr.title)],format='csr');v=sparse.hstack([w.transform(va.title),c.transform(va.title)],format='csr')
 r=Ridge(alpha=12,solver='lsqr',tol=1e-7).fit(x,g);rz=z(r.predict(v),r.predict(x))
 zs=[]
 for e in embs:
  a=e[fit];q=e[valid];m=SVR(C=1,epsilon=.05,gamma=2/(a.shape[1]*a.var())).fit(a,g);zs.append(z(m.predict(q),m.predict(a)))
 base=.4*rz+.5*zs[0]+.1*zs[1];out['baseline']=(base,base)
 # Supervised multi-class probability gives both expected gain and worthwhile probability.
 xx=sparse.hstack([x,np.sqrt(2)*embs[0][fit],np.sqrt(2)*embs[1][fit]],format='csr')
 vv=sparse.hstack([v,np.sqrt(2)*embs[0][valid],np.sqrt(2)*embs[1][valid]],format='csr')
 for C in [.3,1.,3.]:
  m=LogisticRegression(C=C,max_iter=700,solver='lbfgs',tol=1e-5).fit(xx,y)
  eg,pw=proba_gain(m,vv);tg,tp=proba_gain(m,xx)
  out[f'cls{C}']=(eg,pw)
  # Keep established ranker, use classifier only to improve selection.
  out[f'dual{C}']=(base,z(pw,tp))
 # Hybrid PSD kernel: sparse lexical cosine-like dot product + semantic RBF.
 k0=(x@x.T).toarray()/2;kv0=(v@x.T).toarray()/2
 for gamma in [.5,2.]:
  k=.4*k0;kv=.4*kv0
  for e,wt in zip(embs,[.4,.2]):
   ga=gamma/(e[fit].shape[1]*e[fit].var())
   k+=wt*rbf_kernel(e[fit],e[fit],gamma=ga);kv+=wt*rbf_kernel(e[valid],e[fit],gamma=ga)
  for alpha in [.03,.1,.3,1.]:
   a=solve(k+alpha*np.eye(len(fit)),g-g.mean(),assume_a='pos');pr=kv@a+g.mean();pt=k@a+g.mean();kz=z(pr,pt)
   out[f'krr{gamma}_{alpha}']=(kz,kz)
 # Sparse source-specific lexical deviations + regularized venue/year metadata.
 o=OneHotEncoder(handle_unknown='ignore');ot=o.fit_transform(tr[['venue']]);ov=o.transform(va[['venue']])
 venues=sorted(tr.venue.unique());a=sparse.hstack([x.multiply((tr.venue.to_numpy()==s)[:,None]) for s in venues],format='csr');q=sparse.hstack([v.multiply((va.venue.to_numpy()==s)[:,None]) for s in venues],format='csr')
 year=(tr.year.to_numpy(float)-tr.year.to_numpy(float).mean())/max(tr.year.to_numpy(float).std(),1)
 yv=(va.year.to_numpy(float)-tr.year.to_numpy(float).mean())/max(tr.year.to_numpy(float).std(),1)
 for scale in [.3,1.]:
  xm=sparse.hstack([x,scale*a,.2*ot,.05*year[:,None]],format='csr');vm=sparse.hstack([v,scale*q,.2*ov,.05*yv[:,None]],format='csr')
  m=Ridge(alpha=12,solver='lsqr',tol=1e-7).fit(xm,g);mz=z(m.predict(vm),m.predict(xm));p=.4*mz+.5*zs[0]+.1*zs[1]
  out[f'venue{scale}']=(p,p)
 return out

def priority(pred,rule):
 rank,sel=pred[rule['model']];mode=rule['mode'];t=rule['threshold'];mix=rule['mix']
 if mode=='cls':selection=(1-mix)*rank+mix*sel;score=rank
 elif mode=='dual':selection=(1-mix)*rank+mix*sel;score=rank
 else:
  base=pred['baseline'][0];score=(1-mix)*base+mix*rank;selection=score
 return np.where(selection>=t,10*expit(score),0)

def rules(family):
 if family=='baseline':return [dict(model='baseline',mode='z',mix=1.,threshold=-.3)]
 if family=='classification':
  return [dict(model=f'cls{C}',mode='cls',mix=w,threshold=float(t)) for C in [.3,1.,3.] for w in [0,.25,.5] for t in np.r_[-np.inf,np.arange(.1,.701,.025)]]
 if family=='combined_selector':
  return [dict(model=f'dual{C}',mode='dual',mix=w,threshold=float(t)) for C in [.3,1.,3.] for w in [.25,.5,.75] for t in np.r_[-np.inf,np.arange(-.8,.101,.1)]]
 models=[f'krr{g}_{a}' for g in [.5,2.] for a in [.03,.1,.3,1.]] if family=='hybrid_kernel' else [f'venue{s}' for s in [.3,1.]]
 return [dict(model=m,mode='z',mix=w,threshold=float(t)) for m in models for w in ([.5,1.] if family=='hybrid_kernel' else [1.]) for t in np.r_[-np.inf,np.arange(-.8,.101,.1)]]

def select(preds,gain,ids,family):
 best=None
 for rule in rules(family):
  scores=[b.metric(gain[ix],priority(p,rule),ids[ix])[2] for ix,p in preds];score=float(np.mean(scores))
  if best is None or score>best['inner_S']+1e-12:best=dict(**rule,inner_S=score)
 return best

def run(train_path,test_path,cache,out):
 start=time.time();out=Path(out);out.mkdir(parents=True,exist_ok=True)
 tr=pd.read_csv(train_path,dtype=str,keep_default_na=False);te=pd.read_csv(test_path,dtype=str,keep_default_na=False);b.check_inputs(tr,te)
 for d in [tr,te]:d.title=d.title.map(b.clean_title)
 frame=pd.concat([tr,te],ignore_index=True);ids=frame.id.to_numpy();g=(tr.Label.to_numpy(float)-1)/4;ix=np.arange(len(tr))
 embs=[np.load(Path(cache)/f'{name}_74ac9e973bcd0e15.npy') for name in ['minilm','mpnet']]
 assert all(e.shape[0]==len(frame) for e in embs)
 rows=[];choices=[];oof=pd.DataFrame({'id':tr.id,'Label':tr.Label,'fold':-1});manifest=[]
 for f in FAMILIES+['inner_selected']:oof[f]=np.nan
 with threadpool_limits(limits=1):
  for k,(fit,val) in enumerate(b.fold_indices(tr,ix,5,b.SEED)):
   print('Outer',k+1,'/5',flush=True);folds=b.fold_indices(tr,fit,3,b.SEED+200+k)
   preds=[]
   for j,(a,v) in enumerate(folds):
    print(' inner',j+1,flush=True);preds.append((v,predictions(frame,embs,a,v)))
   cs={f:select(preds,g,ids,f) for f in FAMILIES};winner=max(cs,key=lambda f:cs[f]['inner_S'])
   cs['inner_selected']=dict(cs[winner],selected_family=winner)
   p=predictions(frame,embs,fit,val)
   for f,r in cs.items():
    pr=priority(p,r);q,rec,s=b.metric(g[val],pr,ids[val]);rows.append(dict(family=f,fold=k,Q=q,R=rec,S=s));choices.append(dict(family=f,fold=k,**r));oof.loc[val,f]=pr
    print(f,round(s,6),r,flush=True)
   oof.loc[val,'fold']=k;pd.DataFrame(rows).to_csv(out/'fold_scores.csv',index=False);oof.to_csv(out/'oof.csv',index=False)
   manifest.append(dict(fold=k,fit=fit.tolist(),valid=val.tolist(),inner=[dict(fit=a.tolist(),valid=v.tolist()) for a,v in folds]))
  summary=pd.DataFrame(rows).groupby('family',sort=False).agg(S_mean=('S','mean'),S_sd=('S','std'),Q_mean=('Q','mean'),R_mean=('R','mean'));summary.to_csv(out/'comparison.csv');print(summary,flush=True)
  # Full train CV chooses a family/configuration. Outer scores only report procedure performance.
  folds=b.fold_indices(tr,ix,4,b.SEED+1000);preds=[(v,predictions(frame,embs,a,v)) for a,v in folds];cs={f:select(preds,g,ids,f) for f in FAMILIES};winner=max(cs,key=lambda f:cs[f]['inner_S']);print('FINAL',winner,cs,flush=True)
  p=predictions(frame,embs,ix,np.arange(len(tr),len(frame)))
  for f,r in cs.items():b.validate_submission(pd.DataFrame({'id':te.id,'priority':priority(p,r)}),te,out/f'submission_{f}.csv')
  shutil.copyfile(out/f'submission_{winner}.csv',out/'submission_candidate.csv')
 for name,data in [('choices.json',choices),('fold_manifest.json',manifest),('final_choices.json',cs),('run_manifest.json',dict(winner=winner,seconds=time.time()-start,public_score=None,protocol='5 outer x 3 inner; final 4-fold; baseline fixed from past tuning',seed=b.SEED,input_sha256={Path(p).name:b._sha256(Path(p)) for p in [train_path,test_path]}))]:
  (out/name).write_text(json.dumps(data,indent=2))
 print('DONE',winner,time.time()-start,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--train',required=True);p.add_argument('--test',required=True);p.add_argument('--cache',required=True);p.add_argument('--out',default='results');a=p.parse_args();run(a.train,a.test,a.cache,a.out)
