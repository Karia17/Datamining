import hashlib
import html
import re
import shutil
import sys
import unicodedata
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
import pandas as pd
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits
from tokenizers import Tokenizer


MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_URL = f"https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/{MODEL_REVISION}"
CACHE_DIR = Path.home() / ".cache" / "minilm_svr" / MODEL_REVISION
BATCH_SIZE = 48

def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def _model_file(cache_dir: Path, remote_path: str, expected_hash: str) -> Path:
    path = cache_dir / Path(remote_path).name
    if path.is_file() and _sha256(path) == expected_hash:
        return path

    cache_dir.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(dir=cache_dir, delete=False) as temporary:
            temporary_path = Path(temporary.name)
            with urlopen(f"{MODEL_URL}/{remote_path}", timeout=60) as response:
                shutil.copyfileobj(response, temporary)
        if _sha256(temporary_path) != expected_hash:
            raise ValueError(f"Checksum không khớp: {remote_path}")
        temporary_path.replace(path)
    except (URLError, TimeoutError) as error:
        raise RuntimeError(f"Không tải được {remote_path} từ Hugging Face: {error}") from error
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return path

def _encode_titles(
    titles: list[str], tokenizer: Tokenizer, session: ort.InferenceSession
) -> np.ndarray:
    vectors = []
    for start in range(0, len(titles), BATCH_SIZE):
        batch = tokenizer.encode_batch(titles[start : start + BATCH_SIZE])
        attention_mask = np.array([item.attention_mask for item in batch], dtype=np.int64)
        inputs = {
            "input_ids": np.array([item.ids for item in batch], dtype=np.int64),
            "attention_mask": attention_mask,
            "token_type_ids": np.array([item.type_ids for item in batch], dtype=np.int64),
        }
        hidden = session.run(None, inputs)[0]
        # Average non-padding token vectors, then normalize each title vector.
        weights = attention_mask[:, :, None].astype(np.float32)
        pooled = (hidden * weights).sum(axis=1) / weights.sum(axis=1)
        vectors.append(pooled / np.linalg.norm(pooled, axis=1, keepdims=True))
    return np.vstack(vectors).astype(np.float64)

def load_minilm(cache_dir):
    cache_dir = Path(cache_dir)
    tokenizer_path = _model_file(
        cache_dir, "tokenizer.json",
        "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    )
    weights_path = _model_file(
        cache_dir, "onnx/model_quint8_avx2.onnx",
        "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
    )
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.enable_padding()
    tokenizer.enable_truncation(max_length=256)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(
        str(weights_path), sess_options=options, providers=["CPUExecutionProvider"]
    )

    return tokenizer, session


"""Grouped nested CV, paired ablations, and strict submission validation."""
import argparse
import json
import hashlib
import html
import re
import unicodedata
import platform
import time
from pathlib import Path
from dataclasses import dataclass, asdict, replace
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

SEED = 20261111
OUTER_K, INNER_K = 5, 4
MIN_GAIN = 0.001  # Predeclared improvement gate; not statistical significance.
STAGES = ['B0_original_recipe', 'A1_raw_gain_blend', 'A2_word_bigrams',
          'A3_metadata', 'A4_regularization', 'A5_blend_weights']
KNOWN_PUBLIC_LB = 0.65709

def clean_title(s):
    return ' '.join(unicodedata.normalize('NFC', html.unescape(str(s))).split())

def group_key(s):
    return re.sub(r'\W+', ' ', unicodedata.normalize('NFKC', clean_title(s)).casefold()).strip()

def author_tokens(s):
    # Treat a complete author name as a token; unseen authors are ignored by TF-IDF.
    return [unicodedata.normalize('NFKC', x).casefold().strip() for x in str(s).split(',') if x.strip()]

def metric(gain, priority, ids):
    gain, priority, ids = np.asarray(gain), np.asarray(priority), np.asarray(ids).astype(str)
    assert len(gain) == len(priority) == len(ids)
    assert np.isfinite(priority).all() and (priority >= 0).all()
    ix = np.flatnonzero(priority > 0)
    if len(ix) == 0:
        return np.zeros(3)
    ix = ix[np.lexsort((ids[ix], -priority[ix]))]
    discount = 1 / np.log2(np.arange(len(ix)) + 2)
    q = np.average(gain[ix], weights=discount)
    r = np.count_nonzero(gain[ix]) / max(1, np.count_nonzero(gain))
    return np.array([q, r, 2*q*r/(q+r) if q+r else 0.])

@dataclass(frozen=True)
class Spec:
    bigrams: bool = False
    metadata: bool = False
    alpha: float = 12.
    C: float = 1.
    epsilon: float = .05
    gamma_factor: float = 1.
    mode: str = 'z'

def priority(pred, spec, weight, threshold):
    # Columns: SVR raw, Ridge raw, SVR z, Ridge z.
    a = pred[:, :2] if spec.mode == 'raw' else pred[:, 2:]
    s = a @ np.array([weight, 1-weight])
    # Strictly increasing map; no clipping/rank ties for selected records.
    return np.where(s >= threshold, 10*expit(s), 0.)

def fold_indices(frame, indices, k, seed):
    labels = frame.Label.to_numpy(dtype=int)
    groups = frame.title.map(group_key).to_numpy()
    splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    folds = [(indices[a], indices[b]) for a,b in splitter.split(indices, labels[indices], groups[indices])]
    for a,b in folds:
        assert not set(groups[a]) & set(groups[b]), 'Duplicate titles cross folds.'
        assert not set(a) & set(b)
    assert sorted(np.concatenate([b for _,b in folds]).tolist()) == sorted(indices.tolist())
    return folds

class Predictions:
    def __init__(self, frame, embeddings, output):
        self.frame, self.embeddings, self.output = frame, embeddings, Path(output)
        self.gain = (pd.to_numeric(frame.Label, errors='coerce').to_numpy()-1)/4
        self.features, self.values = {}, {}

    def clear(self):
        self.features.clear(); self.values.clear()

    def get_features(self, fit, valid, bigrams, metadata):
        key = (tuple(fit), tuple(valid), bigrams, metadata)
        if key in self.features:
            return self.features[key]
        tr, va = self.frame.iloc[fit], self.frame.iloc[valid]
        word = TfidfVectorizer(ngram_range=(1,2 if bigrams else 1), min_df=1,
                              sublinear_tf=True, token_pattern=r'(?u)\b\w+\b', max_features=30000)
        char = TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), min_df=2,
                              sublinear_tf=True, max_features=40000)
        xs, vs = [], []
        for enc in [word, char]:
            xs.append(enc.fit_transform(tr.title)); vs.append(enc.transform(va.title))
        if metadata:
            # Every learned vocabulary/category/scaler is fitted only on fit rows.
            cat = OneHotEncoder(handle_unknown='ignore', dtype=np.float64)
            xs.append(cat.fit_transform(tr[['venue']]))
            vs.append(cat.transform(va[['venue']]))
            year = StandardScaler()
            xs.append(sparse.csr_matrix(.25*year.fit_transform(tr[['year']].astype(float))))
            vs.append(sparse.csr_matrix(.25*year.transform(va[['year']].astype(float))))
            authors = TfidfVectorizer(analyzer=author_tokens, min_df=1, sublinear_tf=True)
            xs.append(.5*authors.fit_transform(tr.authors))
            vs.append(.5*authors.transform(va.authors))
        result = sparse.hstack(xs, format='csr'), sparse.hstack(vs, format='csr')
        self.features[key] = result
        return result

    def predict(self, fit, valid, spec):
        split_key = (tuple(fit), tuple(valid))
        rid_key = ('ridge', split_key, spec.bigrams, spec.metadata, spec.alpha)
        svr_key = ('svr', split_key, spec.C, spec.epsilon, spec.gamma_factor)
        if rid_key not in self.values:
            x,v = self.get_features(fit,valid,spec.bigrams,spec.metadata)
            model = Ridge(alpha=spec.alpha, solver='lsqr', tol=1e-7).fit(x,self.gain[fit])
            a,b = model.predict(x), model.predict(v)
            self.values[rid_key] = b, (b-a.mean())/max(a.std(),1e-12)
        if svr_key not in self.values:
            x,v = self.embeddings[fit], self.embeddings[valid]
            # sklearn gamma='scale', multiplied by a candidate constant; fit rows only.
            gamma = spec.gamma_factor / (x.shape[1] * x.var())
            model = SVR(C=spec.C, epsilon=spec.epsilon, gamma=gamma).fit(x,self.gain[fit])
            a,b = model.predict(x), model.predict(v)
            self.values[svr_key] = b, (b-a.mean())/max(a.std(),1e-12)
        r,rz = self.values[rid_key]; s,sz = self.values[svr_key]
        return np.column_stack([s,r,sz,rz])

def grid_search(bank, folds, spec, weights):
    thresholds = np.r_[-np.inf, np.arange(-2.,.601,.1)] if spec.mode=='z' else np.r_[-np.inf,np.arange(.10,.451,.025)]
    predictions = [(v,bank.predict(f,v,spec)) for f,v in folds]
    best = None
    ids = bank.frame.id.to_numpy()
    for w in weights:
        for t in thresholds:
            scores = np.array([metric(bank.gain[v],priority(p,spec,w,t),ids[v]) for v,p in predictions])
            item = dict(spec=spec,weight=float(w),threshold=float(t),cv_s=float(scores[:,2].mean()),
                        cv_sd=float(scores[:,2].std(ddof=1)))
            # Deterministic ties prefer earlier, simpler candidate.
            if best is None or item['cv_s'] > best['cv_s'] + 1e-12:
                best = item
    return best

def serial_choice(c):
    d = dict(c); d['spec'] = asdict(c['spec'])
    if not np.isfinite(d['threshold']): d['threshold'] = 'all'
    return d

def choose_stages(bank,folds,tag):
    weights = [.9,.8,.7]
    chosen = grid_search(bank,folds,Spec(),weights)
    results = [chosen.copy()]; logs = []
    logs.append(dict(stage=STAGES[0], trial='baseline',accepted=True,**serial_choice(chosen)))
    for stage in STAGES[1:]:
        s = chosen['spec']
        if stage.startswith('A1'):
            candidates = [replace(s,mode='raw')]
        elif stage.startswith('A2'):
            candidates = [replace(s,bigrams=True)]
        elif stage.startswith('A3'):
            candidates = [replace(s,metadata=True)]
        elif stage.startswith('A4'):
            # One component's hyperparameter changes per candidate; no giant grid.
            candidates = [replace(s,alpha=a) for a in [3.,6.,24.]]
            candidates += [replace(s,C=c) for c in [.3,3.]]
            candidates += [replace(s,gamma_factor=g) for g in [.5,2.]]
            candidates += [replace(s,epsilon=e) for e in [.025,.1]]
        else:
            candidates = [s]; weights = [.9,.8,.7,.6,.5,.4,.3,.2,.1,0.,1.]
        # Apart from the final weight stage, hold ensemble weight fixed.
        stage_weights = weights if stage.startswith('A5') else [chosen['weight']]
        trials = [grid_search(bank,folds,c,stage_weights) for c in candidates]
        winner = max(trials,key=lambda x:x['cv_s'])
        accepted = winner['cv_s'] >= chosen['cv_s'] + MIN_GAIN
        for trial in trials:
            logs.append(dict(stage=stage,trial='candidate',accepted=accepted and trial is winner,
                             **serial_choice(trial)))
        if accepted: chosen = winner
        results.append(chosen.copy())
    (bank.output/f'{tag}_search.json').write_text(json.dumps(logs,indent=2),encoding='utf-8')
    return results

def check_inputs(train,test):
    for name,df in [('train',train),('test',test)]:
        needed = {'id','title','venue','year','authors'} | ({'Label'} if name=='train' else set())
        assert needed <= set(df.columns), f'{name}: missing columns {needed-set(df.columns)}'
        assert len(df)>0 and df.id.is_unique and df.id.str.strip().ne('').all()
        assert df.title.str.strip().ne('').all()
        assert np.isfinite(pd.to_numeric(df.year,errors='raise')).all()
    assert 'Label' not in test, 'Test must have no labels.'
    assert not set(train.id)&set(test.id)
    y = pd.to_numeric(train.Label,errors='raise')
    assert y.isin([1,2,3,4,5]).all()
    assert len(train)==2494 and len(test)==596, 'Unexpected competition data size.'

def validate_submission(sub,test,path):
    assert list(sub.columns)==['id','priority'] and sub.shape==(len(test),2)
    assert sub.id.is_unique and sub.id.tolist()==test.id.tolist()
    assert np.isfinite(sub.priority).all() and sub.priority.ge(0).all()
    sub.to_csv(path,index=False,float_format='%.12g',lineterminator='\n')
    back=pd.read_csv(path,dtype={'id':str})
    assert back.shape==sub.shape and back.id.tolist()==test.id.tolist()
    assert np.isfinite(back.priority).all() and back.priority.ge(0).all()

def paired_proxy(frame,oof):
    # Resample labelled OOF records, NOT hidden test labels or membership.
    # Match only observed venue counts; disclose this unsupervised use of test metadata.
    rng=np.random.default_rng(SEED+999)
    b=oof.priority_B0_original_recipe.to_numpy(); p=oof.priority_A5_blend_weights.to_numpy()
    gains=(pd.to_numeric(frame.Label).to_numpy()-1)/4
    ids=frame.id.to_numpy()
    counts=frame.attrs['test_counts']
    venues=list(counts); probs=np.array([counts[v] for v in venues],float); probs/=probs.sum()
    pools={v:np.flatnonzero(frame.venue.to_numpy()==v) for v in venues}
    values=[]
    for _ in range(1000):
        allocation=rng.multinomial(298,probs)
        ix=np.concatenate([rng.choice(pools[v],size=n,replace=True) for v,n in zip(venues,allocation)])
        # Bootstrap copies require unique textual tie IDs.
        bid=np.array([f'{ids[j]}_copy{k}' for k,j in enumerate(ix)])
        sb=metric(gains[ix],b[ix],bid)[2]; sp=metric(gains[ix],p[ix],bid)[2]
        values.append([sb,sp,sp-sb])
    values=np.array(values)
    delta=values[:,2]
    return dict(known_public_lb=KNOWN_PUBLIC_LB,
        oof_298_venue_matched_mean=float(values[:,1].mean()),
        heuristic_public_lb=float(np.clip(KNOWN_PUBLIC_LB+delta.mean(),0,1)),
        heuristic_80pct_range=np.clip(KNOWN_PUBLIC_LB+np.quantile(delta,[.1,.9]),0,1).tolist(),
        mean_paired_delta=float(delta.mean()),
        actual_new_public_lb=None,
        note='Heuristic only: known LB + paired OOF delta; baseline is a re-tuned recipe, not the exact uploaded CSV. Range is resampling dispersion, not a calibrated LB interval. Models/folds are dependent; hidden distribution may differ.')

def run(train_path,test_path,out_dir,embeddings=None):
    started=time.time(); out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    train=pd.read_csv(train_path,dtype=str,keep_default_na=False)
    test=pd.read_csv(test_path,dtype=str,keep_default_na=False)
    check_inputs(train,test)
    train.title=train.title.map(clean_title);test.title=test.title.map(clean_title)
    frame=pd.concat([train,test],ignore_index=True)
    n=len(train); alltrain=np.arange(n)
    if embeddings is None:
        # Frozen pretrained encoder; each title encoded independently, no fitting on test.
        key=hashlib.sha256(('\n'.join(frame.title)+MODEL_REVISION+'separate_train_test_v2').encode()).hexdigest()
        cache=out/f'embeddings_{key[:16]}.npy'
        if cache.exists(): embeddings=np.load(cache)
        else:
            tok,session=load_minilm(CACHE_DIR)
            # Keep original training batch boundaries; quantized ONNX may show
            # small batch-composition numerical effects even without fitting.
            embeddings=np.vstack([_encode_titles(train.title.tolist(),tok,session),
                                  _encode_titles(test.title.tolist(),tok,session)])
            np.save(cache,embeddings)
    assert embeddings.shape==(len(frame),384) and np.isfinite(embeddings).all()
    bank=Predictions(frame,embeddings,out)
    outer=fold_indices(train,alltrain,OUTER_K,SEED)
    fold_manifest=[]; rows=[]; configs=[]
    oof=pd.DataFrame({'id':train.id,'Label':train.Label,'venue':train.venue,'outer_fold':-1})
    for stage in STAGES: oof['priority_'+stage]=np.nan
    with threadpool_limits(limits=1):
        for k,(fit,valid) in enumerate(outer):
            print(f'Outer fold {k+1}/{OUTER_K}: selecting with inner CV...',flush=True)
            inner=fold_indices(train,fit,INNER_K,SEED+100+k)
            fold_manifest.append(dict(outer_fold=k,fit_ids=train.id.iloc[fit].tolist(),valid_ids=train.id.iloc[valid].tolist(),
                inner=[dict(fit_ids=train.id.iloc[a].tolist(),valid_ids=train.id.iloc[b].tolist()) for a,b in inner]))
            chosen=choose_stages(bank,inner,f'outer{k}')
            # All choices fixed before reading outer fold labels for scoring.
            oof.loc[valid,'outer_fold']=k
            for stage,c in zip(STAGES,chosen):
                pred=bank.predict(fit,valid,c['spec']);p=priority(pred,c['spec'],c['weight'],c['threshold'])
                q,r,s=metric(bank.gain[valid],p,train.id.iloc[valid])
                rows.append(dict(stage=stage,fold=k,Q=q,R=r,S=s,selected=int((p>0).sum()),n=len(valid)))
                configs.append(dict(stage=stage,fold=k,**serial_choice(c)))
                oof.loc[valid,'priority_'+stage]=p
            print(pd.DataFrame(rows[-len(STAGES):])[['stage','S']].to_string(index=False),flush=True)
            pd.DataFrame(rows).to_csv(out/'cv_fold_scores.csv',index=False)
            oof.to_csv(out/'oof_predictions.csv',index=False)
            bank.clear()
        assert oof.filter(like='priority_').notna().all().all()
        results=pd.DataFrame(rows)
        summary=results.groupby('stage',sort=False).agg(Q_mean=('Q','mean'),R_mean=('R','mean'),S_mean=('S','mean'),S_sd=('S','std'))
        piv=results.pivot(index='fold',columns='stage',values='S')
        summary['delta_vs_baseline']=summary.S_mean-summary.loc[STAGES[0],'S_mean']
        summary['delta_vs_previous']=summary.S_mean.diff().fillna(0)
        summary['wins_vs_baseline']=[int((piv[s]>piv[STAGES[0]]).sum()) for s in summary.index]
        summary.to_csv(out/'cv_summary.csv')
        (out/'fold_choices.json').write_text(json.dumps(configs,indent=2))
        (out/'fold_manifest.json').write_text(json.dumps(fold_manifest,indent=2))
        # Reporting diagnostic only; no outer-label-based model selection.
        venue_rows=[]
        for stage in STAGES:
            for k in range(OUTER_K):
                for v in sorted(train.venue.unique()):
                    ix=np.flatnonzero((oof.outer_fold.to_numpy()==k)&(train.venue.to_numpy()==v))
                    q,r,s=metric(bank.gain[ix],oof['priority_'+stage].to_numpy()[ix],train.id.iloc[ix])
                    venue_rows.append(dict(stage=stage,fold=k,venue=v,n=len(ix),Q=q,R=r,S=s))
        pd.DataFrame(venue_rows).to_csv(out/'venue_diagnostics.csv',index=False)
        train.attrs['test_counts']=test.venue.value_counts().to_dict()
        proxy=paired_proxy(train,oof)
        (out/'public_lb_estimate.json').write_text(json.dumps(proxy,indent=2))
        print('Selecting final configuration on all labelled training data...',flush=True)
        final_folds=fold_indices(train,alltrain,INNER_K,SEED+1000)
        final_choices=choose_stages(bank,final_folds,'final')
        (out/'final_choices.json').write_text(json.dumps([dict(stage=s,**serial_choice(c)) for s,c in zip(STAGES,final_choices)],indent=2))
        # A5 is the predeclared final procedure; do NOT select the best outer-CV stage.
        test_ix=np.arange(n,len(frame))
        for name,c in [('baseline_reproduced',final_choices[0]),('optimized',final_choices[-1])]:
            p=priority(bank.predict(alltrain,test_ix,c['spec']),c['spec'],c['weight'],c['threshold'])
            sub=pd.DataFrame({'id':test.id,'priority':p})
            validate_submission(sub,test,out/f'submission_{name}.csv')
        # Exact old notebook selection protocol, useful for comparing the known LB file.
        old_outer=fold_indices(train,alltrain,5,20261110)
        old_dev,_=old_outer[0]
        old_inner=fold_indices(train,old_dev,4,42)
        old=grid_search(bank,old_inner,Spec(),[.9,.8,.7])
        old_p=priority(bank.predict(alltrain,test_ix,old['spec']),old['spec'],old['weight'],old['threshold'])
        validate_submission(pd.DataFrame({'id':test.id,'priority':old_p}),test,out/'submission_original_protocol.csv')
        (out/'original_protocol_choice.json').write_text(json.dumps(serial_choice(old),indent=2))
    import sklearn, scipy, onnxruntime, tokenizers
    manifest=dict(seed=SEED,outer_k=OUTER_K,inner_k=INNER_K,min_gain=MIN_GAIN,
        input_hashes={str(Path(p).name):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in [train_path,test_path]},
        python=platform.python_version(),packages={m.__name__:m.__version__ for m in [np,pd,scipy,sklearn,onnxruntime,tokenizers]},
        model_revision=MODEL_REVISION,elapsed_seconds=time.time()-started,
        test_metadata_use='Venue counts only for reporting the OOF LB proxy; not used for model/threshold selection or fitting.',
        validation='Grouped stratified nested K-fold. Exact normalized title duplicates grouped; semantic near-duplicates not exhaustively identified.',
        baseline_caveat='Previous notebook holdout and train labels have been explored historically; this is not an untouched external test.',
        submission_shape=[len(test),2])
    (out/'run_manifest.json').write_text(json.dumps(manifest,indent=2))
    print('\nNESTED CV\n'+summary.round(6).to_string(),flush=True)
    print('\nPUBLIC LB PROXY\n'+json.dumps(proxy,indent=2),flush=True)
    print('Validated submission_optimized.csv:',len(test),'rows; exact test ID order.',flush=True)
    return summary,proxy

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--train',default='train.csv');parser.add_argument('--test',default='test_clean.csv')
    parser.add_argument('--out',default='results')
    args=parser.parse_args()
    run(args.train,args.test,args.out)
