import unittest
from unittest.mock import patch

import numpy as np

import evaluate_kernel_loss as loss
from tests.helpers import assert_validation_independence


class TargetExtensionTests(unittest.TestCase):
    def test_loss_validation_independence(self):
        for name in ["svr", "ridge"]:
            with self.subTest(loss=name), patch.object(loss, "GRID", loss.grid(name)):
                assert_validation_independence(loss.predictions)

    def test_title_focus_runner_isolates_families(self):
        import evaluate_title_focus as title
        self.assertEqual(title.VARIANTS, ["title_only"])
        self.assertEqual(title.GRID, loss.grid("svr"))
        self.assertIs(title.model_predictions, loss.predictions)
        rng = np.random.default_rng(5)
        ids = np.arange(12).astype(str)
        gain = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=12)
        preds = []
        for v in np.arange(12).reshape(3, 4):
            p = {"baseline": rng.normal(size=4)}
            p.update({f"title_only:{i}": rng.normal(size=4) for i in range(len(title.GRID))})
            preds.append((v, p))
        rule = title.select(preds, gain, ids, "title_only")
        self.assertTrue(rule["model"].startswith("title_only:"))
        self.assertEqual(title.select(preds, gain, ids, "baseline")["model"], "baseline")


if __name__ == "__main__":
    unittest.main()
