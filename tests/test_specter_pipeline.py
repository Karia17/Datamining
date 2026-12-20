"""Regression checks for cache alignment, corruption and fold-only fitting."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate_specter2 as e
from tests.helpers import assert_validation_independence, build_cache_fixture


class CacheTests(unittest.TestCase):
    def test_shuffled_records_align_by_split_and_string_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.zip"
            values = build_cache_fixture(path)
            embeddings, _ = e.load_cache(
                path,
                pd.DataFrame({"id": ["0001"]}),
                pd.DataFrame({"id": ["002"]}),
            )
            expected = values[::-1] / np.linalg.norm(values[::-1], axis=1, keepdims=True)
            np.testing.assert_allclose(embeddings["title_only"], expected, rtol=1e-06)

    def test_reject_corruption_duplicate_and_partial(self):
        for options in [dict(corrupt=True), dict(duplicate=True), dict(complete=False)]:
            with self.subTest(options=options), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "cache.zip"
                build_cache_fixture(path, **options)
                with self.assertRaises(AssertionError):
                    e.load_cache(
                        path,
                        pd.DataFrame({"id": ["0001"]}),
                        pd.DataFrame({"id": ["002"]}),
                    )

    def test_validation_labels_do_not_change_predictions(self):
        assert_validation_independence(e.model_predictions)

    def test_dual_adapter_validation_labels_do_not_change_predictions(self):
        from evaluate_dual_adapter import predictions
        assert_validation_independence(predictions)


if __name__ == "__main__":
    unittest.main()
