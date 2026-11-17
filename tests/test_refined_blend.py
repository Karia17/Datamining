"""Check fold isolation and exact inclusion of the prior scoring rule."""
import unittest
import numpy as np
import evaluate_refined_blend as refined
import evaluate_specter2 as e
from test_specter_pipeline import CacheTests


class RefinedBlendTests(unittest.TestCase):
    def test_validation_label_independence(self):
        CacheTests().check_validation_independence(refined.predictions)

    def test_original_mix_is_recovered(self):
        rng=np.random.default_rng(22)
        components=rng.normal(size=(4,40))
        baseline=.4*components[1]+.5*components[2]+.1*components[3]
        index=next(i for i,c in enumerate(refined.GRID) if c['lexical_fraction']==.4)
        key=f'title_only:{index}'
        for weight in [.1,.25,.5,1.]:
            rule=dict(model=key,weight=weight,threshold=-.3)
            actual=refined.priority({key:components,'baseline':baseline},rule)
            expected=e.priority({key:components[0],'baseline':baseline},rule)
            np.testing.assert_array_equal(actual,expected)


if __name__=='__main__':unittest.main()
