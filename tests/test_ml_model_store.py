import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from jq_framework.signals.ml_model_store import load_model_artifact, save_model_artifact


class _FakeModel:
    best_iteration = 0

    def save_model(self, path, num_iteration=None):
        Path(path).write_text("model", encoding="utf-8")


class MlModelStoreReplayTest(unittest.TestCase):
    def test_historical_replay_rejects_future_artifact_before_model_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / "ml_h10_20231231"
            artifact.mkdir()
            (artifact / "meta.json").write_text(
                json.dumps({"data_end": "2023-12-31", "horizon": 10}),
                encoding="utf-8",
            )
            cfg = {"multifactor": {"ml_serving": {"horizon": 10}}}
            with patch("jq_framework.signals.ml_model_store.latest_artifact_dir",
                       return_value=artifact):
                with self.assertRaises(SystemExit):
                    load_model_artifact(cfg, available_dates=[], as_of="2023-12-01")

    def test_same_day_artifacts_are_append_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            meta = {"data_end": "2023-12-31", "horizon": 10}
            first = save_model_artifact(_FakeModel(), ["f0"], meta, tmp)
            second = save_model_artifact(_FakeModel(), ["f0"], meta, tmp)
            self.assertNotEqual(first, second)
            self.assertTrue((first / "meta.json").exists())
            self.assertTrue((second / "meta.json").exists())


if __name__ == "__main__":
    unittest.main()
