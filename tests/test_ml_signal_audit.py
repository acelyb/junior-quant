import unittest

from scripts.audit_ml_signal_contract import _default_as_of


class MlSignalAuditDateTest(unittest.TestCase):
    def test_default_date_has_a_following_execution(self):
        selections = {
            "2024-09-20 00:00:00": {},
            "2024-09-30 00:00:00": {},
        }
        daily = [
            {"date": "2024-09-23 00:00:00", "phase": "intraday"},
            {"date": "2024-10-01 00:00:00", "phase": "intraday"},
        ]
        self.assertEqual(_default_as_of(selections, daily), "2024-09-30 00:00:00")

    def test_falls_back_to_last_selection_without_execution(self):
        selections = {"2024-09-30 00:00:00": {}}
        self.assertEqual(_default_as_of(selections, []), "2024-09-30 00:00:00")


if __name__ == "__main__":
    unittest.main()
