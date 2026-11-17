"""Regression checks for cache alignment, corruption and fold-only fitting."""
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import evaluate_specter2 as e


class CacheTests(unittest.TestCase):
    def fixture(self, path, duplicate=False, corrupt=False, complete=True):
        lock=json.loads(Path('runs/specter2_preparation/model_lock.json').read_text())
        papers=b'split,id,title,abstract\ntrain,0001,First,\ntest,002,Second,\n'
        values=np.stack([np.arange(1,769,dtype=np.float32),np.arange(768,0,-1,dtype=np.float32)])
        buff=io.BytesIO()
        np.savez_compressed(buff,ids=np.array(['002','002' if duplicate else '0001']),
                            splits=np.array(['test','test' if duplicate else 'train']),embeddings=values)
        raw=buff.getvalue()
        m=dict(complete=complete,config=dict(rows=2,papers_sha256=hashlib.sha256(papers).hexdigest(),lock=lock,pooling='CLS',max_length=512),shards=[])
        with zipfile.ZipFile(path,'w') as z:
            for v in e.VARIANTS:
                filename=v+'.npz'; z.writestr(filename,raw)
                m['shards'].append(dict(file=filename,variant=v,rows=2,sha256='bad' if corrupt else hashlib.sha256(raw).hexdigest()))
            z.writestr('cache_manifest.json',json.dumps(m));z.writestr('papers.csv',papers)
            z.writestr('model_lock.json',json.dumps(lock))
            z.writestr('abstract_manifest.json',json.dumps(dict(papers_sha256=m['config']['papers_sha256'],input_sha256={p:e.sha(p) for p in ['train.csv','test_clean.csv']})))
        return values

    def test_shuffled_records_align_by_split_and_string_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'cache.zip'; values=self.fixture(p)
            embeddings,_=e.load_cache(p,pd.DataFrame({'id':['0001']}),pd.DataFrame({'id':['002']}))
            expected=values[::-1]/np.linalg.norm(values[::-1],axis=1,keepdims=True)
            np.testing.assert_allclose(embeddings['title_only'],expected,rtol=1e-6)

    def test_reject_corruption_duplicate_and_partial(self):
        for options in [dict(corrupt=True),dict(duplicate=True),dict(complete=False)]:
            with self.subTest(options=options),tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp)/'cache.zip';self.fixture(p,**options)
                with self.assertRaises(AssertionError):
                    e.load_cache(p,pd.DataFrame({'id':['0001']}),pd.DataFrame({'id':['002']}))

    def test_validation_labels_do_not_change_predictions(self):
        self.check_validation_independence(e.model_predictions)

    def test_joint_validation_labels_do_not_change_predictions(self):
        from evaluate_joint_specter2 import predictions
        self.check_validation_independence(predictions)

    def test_author_validation_labels_do_not_change_predictions(self):
        from evaluate_author_specter2 import predictions
        self.check_validation_independence(predictions)

    def test_whitened_validation_labels_do_not_change_predictions(self):
        from evaluate_whitened_specter2 import predictions
        self.check_validation_independence(predictions)

    def test_dual_adapter_validation_labels_do_not_change_predictions(self):
        from evaluate_dual_adapter import predictions
        self.check_validation_independence(predictions)

    def test_abstract_lexical_validation_labels_do_not_change_predictions(self):
        import evaluate_abstract_tfidf as lexical
        lexical.ABSTRACTS=np.array(['logic reasoning theorem' if i%2 else 'program semantics model' for i in range(100)])
        self.check_validation_independence(lexical.predictions)

    def test_twohead_validation_labels_do_not_change_predictions(self):
        from evaluate_twohead_specter2 import predictions
        self.check_validation_independence(predictions)

    def test_dual_capacity_validation_labels_do_not_change_predictions(self):
        from evaluate_dual_capacity import predictions
        self.check_validation_independence(predictions)

    def test_recall_target_validation_labels_do_not_change_predictions(self):
        from evaluate_recall_target import predictions
        self.check_validation_independence(predictions)

    def check_validation_independence(self, predict):
        frame=pd.read_csv('train.csv',dtype=str,keep_default_na=False).iloc[:100].copy()
        frame.title=frame.title.map(e.b.clean_title)
        rng=np.random.default_rng(1)
        embs={v:rng.normal(size=(100,12)) for v in e.VARIANTS}
        base=[np.load(f'cache/{name}_74ac9e973bcd0e15.npy')[:100] for name in ['minilm','mpnet']]
        fit,valid=np.arange(80),np.arange(80,100)
        with tempfile.TemporaryDirectory() as tmp:
            banks=[e.b.Predictions(frame,x,tmp) for x in base]
            first=predict(embs,frame,fit,valid,banks)
            frame.loc[valid,'Label']='5'
            banks=[e.b.Predictions(frame,x,tmp) for x in base]
            second=predict(embs,frame,fit,valid,banks)
        for k in first: np.testing.assert_array_equal(first[k],second[k])


if __name__=='__main__': unittest.main()
