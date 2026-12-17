import unittest

import pandas as pd

from jq_framework.factors.composite_ml import composite_score_ml


class _Factor:
    def __init__(self, name, family, values):
        self.name = name
        self.family = family
        self._values = values

    def calc_cross_section(self, price_dfs, series_cache=None):
        return pd.Series(self._values, dtype=float)


class _Model:
    def predict(self, X):
        # Deliberately make model score equal to size, so neutralization is visible.
        return X[:, 0]


class MlPostprocessTests(unittest.TestCase):
    def test_size_neutralization_is_explicit_and_changes_score(self):
        syms = list("ABCDEFGHIJKL")
        size_values = {s: (i + 1) / 12 for i, s in enumerate(syms)}
        prices = {s: pd.DataFrame({"date": [pd.Timestamp("2026-01-01")]}) for s in syms}
        size = _Factor("size", "size", size_values)
        value = _Factor("value", "value", {s: 1.0 - v for s, v in size_values.items()})
        factors = [(size, 1.0), (value, 1.0)]
        plain = composite_score_ml(prices, factors, _Model(), ["size", "value"])
        neutral = composite_score_ml(
            prices, factors, _Model(), ["size", "value"],
            ml_cfg={"postprocess": {"neutralize_size": True}})
        pd.testing.assert_series_equal(plain, pd.Series(size_values, dtype=float))
        self.assertAlmostEqual(float(neutral.mean()), 0.0, places=10)
        self.assertFalse(neutral.equals(plain))

    def test_combine_does_not_implicitly_change_ml(self):
        syms = list("ABCD")
        prices = {s: pd.DataFrame({"date": [pd.Timestamp("2026-01-01")]}) for s in syms}
        size = _Factor("size", "size", {"A": 0.1, "B": 0.2, "C": 0.8, "D": 0.9})
        value = _Factor("value", "value", {"A": 0.9, "B": 0.8, "C": 0.2, "D": 0.1})
        factors = [(size, 1.0), (value, 1.0)]
        base = composite_score_ml(prices, factors, _Model(), ["size", "value"])
        cfg = {"combine": "twolevel", "neutralize_size": False}
        current = composite_score_ml(prices, factors, _Model(), ["size", "value"], ml_cfg=cfg)
        pd.testing.assert_series_equal(base, current)


if __name__ == "__main__":
    unittest.main()
