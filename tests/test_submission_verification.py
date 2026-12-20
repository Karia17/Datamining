"""Kiểm tra sai số nền tảng không che lỗi ID, quyết định hoặc thứ tự đọc."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.validation.workflow_checks import compare_submissions


class SubmissionVerificationTests(unittest.TestCase):
    def compare(self, values, ids=None, reference=None):
        with tempfile.TemporaryDirectory() as folder:
            actual = Path(folder) / "actual.csv"
            expected = Path(folder) / "expected.csv"
            actual_frame = pd.DataFrame(
                {"id": ids or ["001", "2", "10"], "priority": values}
            )
            actual_frame.to_csv(actual, index=False)
            expected_frame = pd.DataFrame(
                {
                    "id": ["001", "2", "10"],
                    "priority": reference if reference is not None else [0, 5, 6],
                }
            )
            expected_frame.to_csv(expected, index=False)
            return compare_submissions(actual, expected)

    def test_tiny_error_is_accepted(self):
        result = self.compare([0, 5 + 1e-11, 6 - 1e-11])
        self.assertTrue(result["accepted"])
        self.assertEqual(result["different_values"], 2)

    def test_substantial_error_is_rejected(self):
        self.assertFalse(self.compare([0, 5 + 1e-8, 6])["accepted"])

    def test_changed_selection_is_rejected_even_with_small_error(self):
        self.assertFalse(self.compare([1e-12, 5, 6])["accepted"])

    def test_changed_order_and_ids_are_rejected(self):
        self.assertFalse(self.compare([0, 5, 6], ids=["001", "10", "2"])["accepted"])
        self.assertFalse(self.compare([0, 5, 6], ids=["1", "2", "10"])["accepted"])

    def test_changed_tie_ranking_is_rejected(self):
        self.assertFalse(self.compare([0, 5 + 1e-11, 5], reference=[0, 5, 5])["accepted"])

    def test_nonfinite_and_negative_are_rejected(self):
        for value in [float("nan"), float("inf"), -1e-12]:
            with self.subTest(value=value):
                self.assertFalse(self.compare([value, 5, 6])["accepted"])
