import unittest

from jq_framework.risk.futures_risk import FuturesRiskManager


class FuturesVolTargetInputTests(unittest.TestCase):
    def test_actual_is_default_and_gross_is_explicit(self):
        actual = FuturesRiskManager({"vol_target": {"enabled": True}})
        self.assertEqual(actual.vol_nav_source, "actual")

        gross = FuturesRiskManager({"vol_target": {
            "enabled": True, "nav_source": "gross"}})
        self.assertEqual(gross.vol_nav_source, "gross")

    def test_gross_source_uses_gross_nav(self):
        cfg = {"vol_target": {"enabled": True, "nav_source": "gross",
                               "window": 5, "sigma_target": 0.10,
                               "w_min": 0.20, "w_max": 1.0}}
        timer = FuturesRiskManager(cfg)
        # Feed a quiet actual NAV but a volatile gross NAV. Once warm, the
        # gross challenger must reduce risk; actual input alone would stay full.
        for i in range(30):
            gross_nav = 1.0 * (1.03 if i % 2 else 0.97)
            timer.apply({"RB": 1.0}, {"RB": 0.1},
                        nav_t=1.0, gross_nav_t=gross_nav)
        scaled, _ = timer.apply({"RB": 1.0}, {"RB": 0.1},
                                nav_t=1.0, gross_nav_t=1.0)
        self.assertLess(scaled["RB"], 1.0)

    def test_invalid_source_fails_loud(self):
        with self.assertRaises(ValueError):
            FuturesRiskManager({"vol_target": {"enabled": True,
                                                 "nav_source": "mystery"}})


if __name__ == "__main__":
    unittest.main()
