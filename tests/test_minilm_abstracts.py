"""Validate the new cache boundary, independently of the shared model tests."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from evaluate_specter2 import sha
from evaluate_minilm_abstracts import load_cache


class MiniLMCacheTests(unittest.TestCase):
    def test_reorder_by_split_id_and_reject_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'embeddings.npz';papers=root/'papers.csv'
            papers.write_text('fixture')
            manifest=dict(complete=True,papers_path=str(papers),papers_sha256=sha(papers),
                          input_sha256={},embedding_sha256='')
            x=np.zeros((2,384));x[0,1]=1;x[1,0]=1
            tr=pd.DataFrame({'id':['0001']});te=pd.DataFrame({'id':['002']})
            for duplicate in [False,True]:
                np.savez(path,splits=np.array(['test','test' if duplicate else 'train']),
                         ids=np.array(['002','002' if duplicate else '0001']),title_only=x,title_abstract=x)
                manifest['embedding_sha256']=sha(path)
                (root/'embedding_manifest.json').write_text(json.dumps(manifest))
                if duplicate:
                    with self.assertRaises(AssertionError):load_cache(path,tr,te)
                else:
                    result,_=load_cache(path,tr,te)
                    np.testing.assert_array_equal(result['title_only'],x[::-1])
                    with path.open('ab') as stream:stream.write(b'tamper')
                    with self.assertRaises(AssertionError):load_cache(path,tr,te)

    def test_real_missing_abstracts_reuse_baseline_vectors(self):
        root=Path('runs/minilm_original_text_embeddings')
        papers=pd.read_csv('runs/specter2_preparation/papers.csv',dtype=str,keep_default_na=False)
        keys={(r.split,r.id):r.abstract for r in papers.itertuples()}
        with np.load(root/'embeddings.npz',allow_pickle=False) as data:
            missing=np.array([not keys[(s,i)] for s,i in zip(data['splits'],data['ids'])])
            self.assertTrue(missing.any())
            np.testing.assert_array_equal(data['title_only'][missing],data['title_abstract'][missing])
            np.testing.assert_array_equal(data['title_only'],np.load('cache/minilm_74ac9e973bcd0e15.npy'))


if __name__=='__main__':unittest.main()
