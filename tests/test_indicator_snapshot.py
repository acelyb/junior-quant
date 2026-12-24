"""Exercise read-only disclosure timelines with a synthetic database."""

from contextlib import closing
import hashlib
from pathlib import Path
import sqlite3
import tempfile
import unittest

import pandas as pd

from jq_framework.data.fetchers import reviewed
from jq_framework.signals import ml_model_store


class DisclosureTest(unittest.TestCase):
    """Check version binding independently of factor implementations."""

    def setUp(self) -> None:
        """Create two disclosures followed by an explicit stop."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "sample.sqlite"
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "CREATE TABLE indicator_timeline(symbol, available, "
                "period, doc_id, roe, rev_yoy, indicator_available)"
            )
            db.executemany(
                "INSERT INTO indicator_timeline VALUES "
                "('A', ?, '2024-03-31', ?, ?, ?, ?)",
                [
                    ("2024-04-15", "first", 1, 5, 1),
                    ("2024-04-25", "new", 2, None, 1),
                    ("2024-04-30", None, 2, 5, 0),
                ],
            )
        self.digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.pin = dict(
            path=str(self.path), sha256=self.digest, through="2024-04-30"
        )
        self.cfg = {"multifactor": {"indicator_snapshot": self.pin}}

    def test_timeline(self) -> None:
        """A partial correction and a stop preserve missing fields."""
        rows = reviewed._read(self.path, self.digest, ["A"])["A"]
        self.assertEqual(rows.roe.iloc[:2].tolist(), [1, 2])
        self.assertTrue(pd.isna(rows.rev_yoy.iloc[1]))
        self.assertTrue(rows[["roe", "rev_yoy"]].iloc[2].isna().all())
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            reviewed._read(self.path, "0" * 64, ["A"])

    def test_boundaries(self) -> None:
        """Reject writes, missing timestamps and dates after coverage."""
        reviewed.check_request(self.cfg, True, "2024-04-30")
        reviewed.check_request({"multifactor": {}}, False)
        for read_only, day in [
            (False, "2024-04-15"),
            (True, "2024-05-01"),
            (True, "NaT"),
        ]:
            with self.subTest(day=day), self.assertRaises(ValueError):
                reviewed.check_request(self.cfg, read_only, day)

    def test_model_identity(self) -> None:
        """Only the cutoff and digest bind a model to its snapshot."""
        spec = {"module": "example", "class": "Factor"}

        def contract() -> list[str]:
            return ml_model_store._canonical(
                [dict(spec, indicator_snapshot=reviewed.contract(self.cfg))]
            )

        before = contract()
        self.pin["path"] = "moved.sqlite"
        self.assertEqual(before, contract())
        self.pin["through"] = "2024-04-29"
        self.assertNotEqual(before, contract())
        self.assertNotEqual(before, ml_model_store._canonical([spec]))
