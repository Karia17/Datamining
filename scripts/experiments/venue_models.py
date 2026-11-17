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

