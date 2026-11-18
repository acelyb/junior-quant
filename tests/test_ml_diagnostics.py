import unittest

import pandas as pd

from jq_framework.factors.ml_diagnostics import summarize_ml_exposure


class MlExposureDiagnosticsTests(unittest.TestCase):
    def test_reports_size_family_and_buffer_concentration(self):
        class Factor:
            def __init__(self, name, family):
                self.name = name
                self.family = family

        score = pd.Series({"A": 4.0, "B": 3.0, "C": 2.0, "D": 1.0})
        factor_scores = {
            "size": pd.Series({"A": 0.1, "B": 0.2, "C": 0.8, "D": 0.9}),
            "value": pd.Series({"A": 0.9, "B": 0.8, "C": 0.2, "D": 0.1}),
        }
        result = summarize_ml_exposure(
            score, factor_scores,
            [(Factor("size", "size"), 1.0), (Factor("value", "value"), 1.0)],
            selected=["A", "C"], previous=["A", "D"], top_n=2, buffer=1)

        self.assertEqual(result["universe_n"], 4)
        self.assertEqual(result["selected_n"], 2)
        self.assertAlmostEqual(result["top_n_overlap"], 0.5)
        self.assertAlmostEqual(result["previous_retained"], 0.5)
        self.assertAlmostEqual(result["size_exposure"]["selected_minus_universe"], -0.05)
        self.assertAlmostEqual(result["family_exposure"]["value"]["selected_minus_universe"], 0.05)


if __name__ == "__main__":
    unittest.main()
