import unittest
import numpy as np
from scipy.special import expit
import test_specter_pipeline as checks
import evaluate_aligned_target as aligned
import evaluate_target_average as averaged
import evaluate_kernel_loss as loss
from unittest.mock import patch


class TargetExtensionTests(unittest.TestCase):
    def test_aligned_validation_labels_independent(self):
        checks.CacheTests().check_validation_independence(aligned.predictions)

    def test_average_validation_labels_independent(self):
        checks.CacheTests().check_validation_independence(averaged.predictions)

    def test_blending_endpoints(self):
        base=np.array([-1.,.2,.7]);spectral=np.array([.3,-.5,.9])
        pred={'title_only:0':np.stack([base,spectral])}
        for w,expected in [(0.,base),(1.,spectral)]:
            actual=aligned.priority(pred,dict(model='title_only:0',weight=w,threshold=-.3))
            np.testing.assert_array_equal(actual,np.where(expected>=-.3,10*expit(expected),0.))

    def test_loss_validation_independence(self):
        for name in ['svr','ridge']:
            with self.subTest(loss=name),patch.object(loss,'GRID',loss.grid(name)):
                checks.CacheTests().check_validation_independence(loss.predictions)

    def test_stable_selector_ignores_outer_labels(self):
        import evaluate_stable_selection as stable
        rng=np.random.default_rng(41)
        gain=rng.choice([0.,.25,.5,.75,1.],size=15);ids=np.arange(15).astype(str)
        preds=[]
        for v in np.arange(12).reshape(3,4):
            p={'baseline':rng.normal(size=4)}
            p.update({f'title_only:{i}':rng.normal(size=4) for i in range(6)})
            preds.append((v,p))
        first=stable.select(preds,gain,ids,'title_only')
        gain[12:]=1-gain[12:]
        self.assertEqual(first,stable.select(preds,gain,ids,'title_only'))

    def test_title_focus_runner_isolates_families(self):
        import evaluate_title_focus as title
        self.assertEqual(title.VARIANTS,['title_only'])
        self.assertEqual(title.GRID,loss.grid('svr'))
        self.assertIs(title.model_predictions,loss.predictions)
        rng=np.random.default_rng(5)
        ids=np.arange(12).astype(str);gain=rng.choice([0.,.25,.5,.75,1.],size=12)
        preds=[]
        for v in np.arange(12).reshape(3,4):
            p={'baseline':rng.normal(size=4)}
            p.update({f'title_only:{i}':rng.normal(size=4) for i in range(len(title.GRID))})
            preds.append((v,p))
        rule=title.select(preds,gain,ids,'title_only')
        self.assertTrue(rule['model'].startswith('title_only:'))
        self.assertEqual(title.select(preds,gain,ids,'baseline')['model'],'baseline')


if __name__=='__main__':unittest.main()
