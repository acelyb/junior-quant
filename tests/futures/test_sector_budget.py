"""Check the sector cap using hand calculations and a common multiplier."""

import random
import unittest

from jq_framework.backtest import futures_walk_forward as engine

# The engine ignores differences of 1e-12 in absolute exposure at each cap.
_TOL = 2e-12


class SectorBudgetTest(unittest.TestCase):
    """Reconcile signed targets before account-level risk controls."""

    def test_second_pass_and_within_sector_split(self) -> None:
        """A freed budget can push a second sector over the limit."""
        # Inverse volatilities by sector are 16, 7, 3, 3 and 2. After RB is
        # capped, CU receives 7/15 of the remaining 75%, exceeding 25%.
        directions = {
            "RB": -1,
            "CU": 1,
            "AU": 1,
            "TA": -1,
            "M": 1,
            "AG": -1,
            "MA": 1,
            "I": 0,
        }
        vols = {
            "RB": 1 / 16,
            "CU": 1 / 7,
            "AU": 0.5,
            "TA": 1.0,
            "M": 0.5,
            "AG": 1.0,
            "MA": 0.5,
        }
        weights = engine._vol_parity_capped_weights(directions, vols, 1.6)
        # The final 0.8 splits 3:3:2. Each mixed sector keeps its 2:1 ratio.
        expected = {
            "RB": -0.4,
            "CU": 0.4,
            "AU": 0.2,
            "AG": -0.1,
            "TA": -0.1,
            "MA": 0.2,
            "M": 0.2,
        }
        self.assertEqual(list(weights), list(expected))
        for symbol, target in expected.items():
            self.assertAlmostEqual(weights[symbol], target, delta=_TOL)

    def test_infeasible_cap_preserves_exposure(self) -> None:
        """Two sectors cannot absorb a full budget at a 25% cap."""
        # Start at 80:20. The first transfer leaves 25:75. The second
        # releases 50%, which goes back to both positions in a 4:1 ratio.
        weights = engine._vol_parity_capped_weights(
            {"RB": -1, "CU": 1}, {"RB": 0.1, "CU": 0.4}, 1.0
        )
        self.assertAlmostEqual(weights["RB"], -0.65, delta=_TOL)
        self.assertAlmostEqual(weights["CU"], 0.35, delta=_TOL)

    def test_unknowns_share_one_sector(self) -> None:
        """Unmapped symbols share one cap even with opposite directions."""
        directions = {"X": 1, "CU": -1, "AU": 1, "M": -1, "Z": -1}
        # Missing X and sub-floor Z both use the configured 10% floor.
        weights = engine._vol_parity_capped_weights(
            directions, {"Z": 0.01, "AU": 0.2}, 1.0, min_vol=0.1
        )
        expected = {
            "X": 0.125,
            "Z": -0.125,
            "CU": -0.25,
            "AU": 0.25,
            "M": -0.25,
        }
        self.assertEqual(set(weights), set(expected))
        for symbol, target in expected.items():
            self.assertAlmostEqual(weights[symbol], target, delta=_TOL)

    def test_zero_budget_retains_active_keys(self) -> None:
        """A zero budget leaves every active symbol at zero."""
        weights = engine._vol_parity_capped_weights(
            {"M": 1, "CU": 0, "I": -1}, {}, 0.0
        )
        self.assertEqual(weights, {"M": 0.0, "I": 0.0})

    def test_zero_cap_leaves_no_recipient(self) -> None:
        """A direct zero limit removes all positions before the fallback."""
        weights = engine._vol_parity_capped_weights(
            {"RB": -1, "CU": 1}, {}, 1.0, cap=0.0
        )
        self.assertEqual(weights, {"RB": 0.0, "CU": 0.0})

    def test_invalid_recipient_is_not_silently_skipped(self) -> None:
        """A recipient with zero inverse volatility has no defined split."""
        # Direct callers bypass the daily loop's finite-volatility filter.
        directions = {"RB": 1, "CU": 1, "AU": 1, "M": 1, "SC": 1}
        vols = {"M": 0.3, "SC": float("inf")}
        with self.assertRaises(ZeroDivisionError):
            engine._vol_parity_capped_weights(directions, vols, 1.0)

    def test_feasible_caps_against_independent_solution(self) -> None:
        """Solve for one scale by bisection, without reassigning any weights."""
        rng = random.Random(81931)
        groups = (("RB", "I"), ("CU", "AL"), ("AU", "AG"), ("TA",), ("M",))
        symbols = [symbol for group in groups for symbol in group]
        for case in range(80):
            budget = rng.choice([0.5, 1.0, 1.5])
            limit = budget * rng.choice([0.2, 0.25, 0.4])
            directions = {symbol: rng.choice([-1, 1]) for symbol in symbols}
            vols = {symbol: rng.uniform(0.05, 1.0) for symbol in symbols}
            masses = [sum(1 / vols[s] for s in group) for group in groups]
            # With a common scale, each sector gets the smaller of its
            # proportional allocation and its cap. Total exposure is monotone.
            low, high = 0.0, budget
            for _ in range(60):
                scale = (low + high) / 2
                if sum(min(limit, scale * mass) for mass in masses) < budget:
                    low = scale
                else:
                    high = scale
            weights = engine._vol_parity_capped_weights(
                directions, vols, budget, cap=limit / budget
            )
            self.assertEqual(set(weights), set(symbols))
            for group, mass in zip(groups, masses, strict=True):
                allocation = min(limit, high * mass)
                for symbol in group:
                    expected = (
                        directions[symbol] * allocation / (mass * vols[symbol])
                    )
                    with self.subTest(case=case, symbol=symbol):
                        self.assertAlmostEqual(
                            weights[symbol], expected, delta=_TOL
                        )
