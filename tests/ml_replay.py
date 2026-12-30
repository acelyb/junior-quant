"""Isolated training and prediction fixtures for account replays."""

import contextlib
from pathlib import Path
import tempfile
from typing import Any
import unittest
from unittest import mock

import pandas as pd

from jq_framework.backtest import walk_forward
from jq_framework.config import loader
from jq_framework.signals import daily_portfolio, ml_model_store

TRAIN = 48
WINDOW = 4
DATES = pd.bdate_range("2024-01-02", periods=TRAIN + 2 * WINDOW)
DAYS = DATES[TRAIN:]
# The share ledger and the engine multiply prices and fee ratios in different
# orders. Allow rounding only, in units of initial capital or portfolio weight.
TOL = 1e-13


def _config() -> dict:
    """Use only the packaged demonstration factors and local model files."""
    cfg = loader.load_config("configs/example.yaml")
    mf = cfg["multifactor"]
    for spec in mf["factors"].values():
        spec["params"]["window"] = 1
    mf["select"] = {"top_n": 1, "rebalance_days": 1, "turnover_buffer": 0}
    mf["risk"] = {"stop_loss": None, "take_profit": None, "target_vol": None}
    mf["backtest"] = {
        "start": str(DAYS[0].date()),
        "end": str(DAYS[-1].date()),
        "cost": {"commission": 0.01, "stamp_duty": 0.01, "slippage": 0.0},
    }
    mf["ml_serving"] = {"horizon": 1, "max_age_days": WINDOW}
    mf["walk_forward"] = {
        "weighting": "ml",
        "ml": {
            "sample_start": str(DATES[1].date()),
            "freq": 1,
            "min_samples": 60,
            "min_child_samples": 4,
            "n_estimators": 12,
            "early_stopping_rounds": 4,
            "seeds": [7, 42],
            "num_threads": 1,
            "refit_full_sample": True,
        },
    }
    return cfg


class ReplayCase(unittest.TestCase):
    """Only the market data sources are replaced during the replay."""

    def setUp(self) -> None:
        """Keep each original model and its saved copy for comparison."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.cfg = _config()
        self.prices: dict[str, pd.DataFrame] = {}
        self.models: dict[int, Any] = {}

    def replay(
        self,
        root: Path,
        prices: dict[str, pd.DataFrame],
        models: dict[int, Any],
        *,
        reinvest_stop_loss: bool = True,
        reinvest_take_profit: bool = True,
    ) -> tuple[dict, pd.DataFrame]:
        """Run the full engine and keep each model in its own directory."""

        def capture(
            *,
            window: int,
            model: Any,
            feature_names: list[str],
            train_end: pd.Timestamp,
        ) -> None:
            self.assertNotIn(window, models)
            self.assertEqual(train_end, DATES[TRAIN + WINDOW * window - 1])
            self.assertEqual(feature_names, ["momentum20", "reversal20"])
            models[window] = model
            meta = {
                "horizon": 1,
                "data_end": str(train_end.date()),
                "universe": self.cfg["multifactor"]["universe"],
                "industry_neutral": False,
                "factor_specs": ml_model_store._factor_spec_list(self.cfg),
            }
            ml_model_store.save_model_artifact(
                model, feature_names, meta, str(root / str(window))
            )

        path = root / "nav.parquet"
        with contextlib.ExitStack() as stack:
            for name, value in {
                "get_index_constituents": list(prices),
                "describe_index_constituents": {},
                "get_batch_daily": prices,
            }.items():
                stack.enter_context(
                    mock.patch.object(walk_forward, name, return_value=value)
                )
            result = walk_forward.run_walk_forward(
                self.cfg,
                train_days=TRAIN,
                test_days=WINDOW,
                step_days=WINDOW,
                horizon=1,
                attribution=True,
                persist_nav=path,
                collect_exit_events=True,
                collect_exit_pnls=True,
                reinvest_stop_loss=reinvest_stop_loss,
                reinvest_take_profit=reinvest_take_profit,
                read_only=True,
                verbose=False,
                model_callback=capture,
            )
        return result, pd.read_parquet(path)

    def signal(
        self,
        day: int,
        window: int,
        previous: list[str],
        *,
        positions: dict | None = None,
    ) -> dict:
        """Replay a saved model with all future quotes present in the input."""
        self.cfg["multifactor"]["ml_serving"]["models_dir"] = str(
            self.root / str(window)
        )
        return daily_portfolio.run_daily_portfolio(
            self.cfg,
            prev_holdings=previous,
            positions=positions,
            price_dfs=self.prices,
            as_of=DAYS[day],
            read_only=True,
            verbose=False,
        )
