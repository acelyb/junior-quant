import unittest

from jq_framework.signals.ml_model_store import _factor_spec_list, _production_factor_specs


class SignalFactorAssemblyTest(unittest.TestCase):
    def _cfg(self):
        return {
            "multifactor": {
                "factors": {
                    "momentum": {
                        "module": "jq_alpha.factors.momentum",
                        "class": "MomentumFactor",
                        "weight": 1.0,
                        "family": "price_volume",
                        "layer": "medium",
                        "params": {"window": 20},
                    }
                },
                "walk_forward": {"weighting": "static"},
            }
        }

    def test_runtime_specs_preserve_composite_metadata(self):
        spec = _production_factor_specs(self._cfg())[0]
        self.assertEqual(spec["family"], "price_volume")
        self.assertEqual(spec["layer"], "medium")

    def test_artifact_contract_projection_remains_narrow(self):
        spec = _factor_spec_list(self._cfg())[0]
        self.assertNotIn("family", spec)
        self.assertNotIn("layer", spec)
        self.assertEqual(spec["params"], {"window": 20})


if __name__ == "__main__":
    unittest.main()
