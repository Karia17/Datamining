"""Encode verified abstracts on CPU with the pinned baseline MiniLM; no new downloads."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import optimize_ensemble as b
from evaluate_specter2 import sha


def run(papers_path,out):
    root=Path(out);root.mkdir(parents=True,exist_ok=True)
    if (root/'embedding_manifest.json').exists():raise ValueError('Use a fresh output directory.')
    provenance=json.loads(Path(papers_path).with_name('abstract_manifest.json').read_text())
    assert sha(papers_path)==provenance['papers_sha256']
    assert all(sha(fn)==digest for fn,digest in provenance['input_sha256'].items())
    frame=pd.concat([pd.read_csv(fn,dtype=str,keep_default_na=False).assign(split=split)
                     for split,fn in [('train','train.csv'),('test','test_clean.csv')]],ignore_index=True)
    papers=pd.read_csv(papers_path,dtype=str,keep_default_na=False)
    assert len(papers)==len(frame) and not papers.duplicated(['split','id']).any()
    lookup=papers.set_index(['split','id'])
    abstracts=np.array([lookup.loc[(r.split,r.id),'abstract'] for r in frame.itertuples()])
    titles=frame.title.map(b.clean_title).to_numpy()
    # Reuse the exact title-only baseline arrays; missing abstracts are byte-identical.
    title_path='cache/minilm_74ac9e973bcd0e15.npy'
    title=np.load(title_path);abstract=title.copy()
    assert title.shape==(len(frame),384) and np.isfinite(title).all()
    for fn in ['cache/minilm/tokenizer.json','cache/minilm/model_quint8_avx2.onnx']:
        if not Path(fn).exists():raise FileNotFoundError('Run the established baseline embedding setup first.')
    tok,sess=b.load_minilm('cache/minilm')
    indices=np.flatnonzero(abstracts!='')
    for start in range(0,len(indices),48):
        chunk=indices[start:start+48]
        abstract[chunk]=b._encode_titles([titles[i]+'\n\n'+abstracts[i] for i in chunk],tok,sess)
        print('Encoded abstracts',min(start+48,len(indices)),'/',len(indices),flush=True)
    assert np.array_equal(title[abstracts==''],abstract[abstracts==''])
    path=root/'embeddings.npz'
    np.savez_compressed(path,ids=frame.id.to_numpy(str),splits=frame.split.to_numpy(str),
                        title_only=title,title_abstract=abstract)
    manifest=dict(complete=True,rows=len(frame),dimensions=384,papers_path=str(papers_path),
        papers_sha256=sha(papers_path),input_sha256=provenance['input_sha256'],
        embedding_sha256=sha(path),title_cache_sha256=sha(title_path),model_revision=b.MODEL_REVISION,
        model_sha256=sha('cache/minilm/model_quint8_avx2.onnx'),tokenizer_sha256=sha('cache/minilm/tokenizer.json'),
        encoder_source_sha256=sha('optimize_ensemble.py'),source_sha256=sha(__file__),
        pooling='attention-masked mean and row L2 normalization',max_length=256,
        text_format='baseline-cleaned title + two newlines + verified abstract',
        abstracts=len(indices),missing_policy='Reuse exact baseline title embedding',
        test_metadata_use='Frozen per-record encoding of public text only; no fitting on test.')
    (root/'embedding_manifest.json').write_text(json.dumps(manifest,indent=2))
    print('Completed',path,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--papers',default='runs/specter2_preparation/papers.csv')
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    run(args.papers,args.out)
