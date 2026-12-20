"""So bản viết lại với code gốc, gồm cả chống dùng nhãn validation."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import evaluate_title_focus as original
from model.data import load_specter_cache
from model.evaluation import calculate_metrics
from model.pipeline import make_priorities, predict_components
from model.workflows import settings_for_rules
from scripts.history.rule_selection import select_rule
from tests.helpers import build_cache_fixture


class ReadableModelTests(unittest.TestCase):
    def test_all_svr_configurations_match_original_and_ignore_validation_labels(self):
        frame = pd.read_csv("train.csv", dtype=str, keep_default_na=False).iloc[:100].copy()
        frame.title = frame.title.map(original.b.clean_title)
        random = np.random.default_rng(22)
        # Hai adapter, mỗi adapter 768 chiều như cache thật.
        specter = random.normal(size=(100, 1536))
        baseline_vectors = []
        for name in ["minilm", "mpnet"]:
            baseline_vectors.append(np.load(f"cache/{name}_74ac9e973bcd0e15.npy")[:100])
        data = {
            "titles": frame.title,
            "labels": frame.Label.to_numpy(float),
            "minilm": baseline_vectors[0],
            "mpnet": baseline_vectors[1],
            "specter": specter,
        }
        fit = np.arange(80)
        valid = np.arange(80, 100)
        settings = {f"title_only:{i}": setting for i, setting in enumerate(original.GRID)}
        with tempfile.TemporaryDirectory() as output, threadpool_limits(limits=1):
            banks = [original.b.Predictions(frame, vectors, output) for vectors in baseline_vectors]
            expected = original.model_predictions({"title_only": specter}, frame, fit, valid, banks)
            actual = predict_components(data, fit, valid, settings)
            data["labels"][valid] = 5
            after_label_change = predict_components(data, fit, valid, settings)

        self.assertEqual(set(actual), set(expected))
        for name in expected:
            np.testing.assert_array_equal(actual[name], expected[name])
            np.testing.assert_array_equal(actual[name], after_label_change[name])

    def test_metric_and_priority_match_with_ties_and_empty_selection(self):
        gain = np.array([0, 0.25, 1, 0.75, 0.5])
        ids = np.array(["2", "10", "003", "8", "1"])
        for priorities in [np.zeros(5), np.ones(5), np.array([0, 4, 4, 7, 0])]:
            np.testing.assert_array_equal(
                calculate_metrics(gain, priorities, ids), original.b.metric(gain, priorities, ids)
            )
        predictions = {"baseline": np.linspace(-1, 1, 5), "title_only:6": np.linspace(2, -2, 5)}
        for weight in [0, 0.5, 1]:
            rule = {"model": "title_only:6", "weight": weight, "threshold": -0.3}
            np.testing.assert_array_equal(
                make_priorities(predictions, rule), original.priority(predictions, rule)
            )

    def test_inner_selection_matches_original(self):
        random = np.random.default_rng(4)
        gain = random.choice([0, 0.25, 0.5, 0.75, 1], size=18)
        ids = np.arange(18).astype(str)
        inner_predictions = []
        for valid in np.arange(18).reshape(3, 6):
            predictions = {"baseline": random.normal(size=6)}
            for i in range(len(original.GRID)):
                predictions[f"title_only:{i}"] = random.normal(size=6)
            inner_predictions.append((valid, predictions))
        for family in ["baseline", "title_only"]:
            self.assertEqual(
                select_rule(inner_predictions, gain, ids, len(original.GRID), family),
                original.select(inner_predictions, gain, ids, family),
            )

    def test_cache_alignment_without_metadata_checks(self):
        train = pd.DataFrame({"id": ["0001"]})
        test = pd.DataFrame({"id": ["002"]})
        lock = "runs/specter2_preparation/model_lock.json"
        for options in [{}, {"corrupt": True}, {"complete": False}]:
            with self.subTest(options=options), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "cache.zip"
                vectors = build_cache_fixture(path, **options)
                actual = load_specter_cache(path, train, test)
                expected = vectors[::-1].astype(np.float64)
                expected /= np.linalg.norm(expected, axis=1, keepdims=True)
                np.testing.assert_array_equal(actual, expected)
                if not options:
                    # Loader gốc đối chiếu cache hợp lệ; metadata không còn được kiểm tra ở bản mới.
                    import evaluate_specter2
                    original_cache, _ = evaluate_specter2.load_cache(path, train, test, lock)
                    np.testing.assert_array_equal(actual, original_cache["title_only"])

    def test_saved_model_indices_resolve_to_original_grid(self):
        rules = {"baseline": {"model": "baseline"}, "chosen": {"model": "title_only:6"}}
        settings = settings_for_rules(rules, original.GRID)
        self.assertEqual(settings, {"title_only:6": {"kind": "svr_epsilon", "C": 3.0,
                                                  "worthwhile_bonus": 0.5, "epsilon": 0.01}})
