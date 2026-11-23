import unittest
from unittest.mock import patch

import numpy as np


class TestMlTrainingContract(unittest.TestCase):
    def test_refit_full_sample_uses_validation_best_iteration(self):
        from jq_framework.backtest.walk_forward import _train_ml_model

        rng = np.random.default_rng(7)
        X = rng.normal(size=(240, 3))
        y = 0.4 * X[:, 0] - 0.2 * X[:, 1] + rng.normal(scale=0.05, size=len(X))
        row_day_idx = np.repeat(np.arange(48), 5).tolist()
        feature_names = ["f0", "f1", "f2"]
        empty = (X, y, feature_names, row_day_idx, None)
        cfg = {
            "n_estimators": 20,
            "max_depth": 2,
            "num_leaves": 4,
            "learning_rate": 0.05,
            "min_child_samples": 5,
            "early_stopping_rounds": 3,
            "val_ratio": 0.2,
            "min_samples": 1,
            "seeds": [42, 7],
            "num_threads": 1,
            "refit_full_sample": True,
        }

        with patch("jq_framework.backtest.walk_forward._build_train_xy", return_value=empty):
            model, names, diag = _train_ml_model({}, [], 2, cfg)

        self.assertIsNotNone(model)
        self.assertEqual(names, feature_names)
        self.assertTrue(diag["refit_full_sample"])
        self.assertEqual(diag["n_train"], len(X))
        self.assertGreater(diag["n_val"], 0)
        self.assertEqual(diag["n_members"], 2)

    def test_default_keeps_validation_training_sample(self):
        from jq_framework.backtest.walk_forward import _train_ml_model

        rng = np.random.default_rng(11)
        X = rng.normal(size=(240, 2))
        y = X[:, 0] + rng.normal(scale=0.1, size=len(X))
        row_day_idx = np.repeat(np.arange(48), 5).tolist()
        empty = (X, y, ["f0", "f1"], row_day_idx, None)
        cfg = {
            "n_estimators": 10,
            "max_depth": 2,
            "num_leaves": 4,
            "learning_rate": 0.05,
            "min_child_samples": 5,
            "early_stopping_rounds": 2,
            "val_ratio": 0.2,
            "min_samples": 1,
            "seeds": [42, 7],
            "num_threads": 1,
        }

        with patch("jq_framework.backtest.walk_forward._build_train_xy", return_value=empty):
            _, _, diag = _train_ml_model({}, [], 2, cfg)

        self.assertFalse(diag["refit_full_sample"])
        self.assertLess(diag["n_train"], len(X))


if __name__ == "__main__":
    unittest.main()
