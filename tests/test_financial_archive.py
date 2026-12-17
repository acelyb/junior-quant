import json
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from jq_framework.data.fetchers import financial_archive as ar, fetcher_fundamental as fund


def report(period, notice, growth):
    return dict(SECURITY_CODE='300110', REPORT_DATE=period, NOTICE_DATE=notice,
                ROEJQ=5.08, TOTALOPERATEREVETZ=growth, PARENTNETPROFITTZ=None)


def response(*rows, count=None):
    raw = json.dumps(dict(result=dict(pages=1, count=len(rows) if count is None else count,
                                      data=rows))).encode()
    return Mock(content=raw)


class FinancialArchiveTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.old = report('2021-09-30', '2021-10-26', 304.53)
        self.changed = dict(self.old, TOTALOPERATEREVETZ=16.63)
        self.observed = datetime.fromisoformat('2022-04-29T15:00:00.001+08:00')

    def test_duplicate_payload_shares_bytes_and_archive_tampering_fails(self):
        client = Mock()
        client.get.return_value = response(self.old)
        path, _, _ = ar.capture(self.root, '300110', client)
        ar.capture(self.root, '300110', client)
        obj, = (self.root / 'objects').iterdir()
        self.assertEqual(ar.read_capture(path)[1], [self.old])
        obj.write_bytes(b'broken')
        with self.assertRaisesRegex(ValueError, 'digest'):
            ar.read_capture(path)

    def test_shorter_refresh_and_correction_do_not_replace_original(self):
        baseline = pd.DataFrame({'date': pd.to_datetime(['2021-10-26']),
                                 'report_date': pd.to_datetime(['2021-09-30']),
                                 'roe': [5.08], 'rev_yoy': [304.53], 'netprofit_yoy': [2.]})
        new = report('2022-03-31', '2022-04-29', 8.)
        previous = report('2021-12-31', '2022-04-29', 6.)
        result = ar.append_periods(baseline, [new, self.changed, previous], self.observed)
        self.assertEqual(result.rev_yoy.tolist(), [304.53, 6., 8.])
        self.assertEqual(result.date.dt.strftime('%F').tolist(), ['2021-10-26', '2022-04-30', '2022-04-30'])
        self.assertEqual(result.source_notice.iloc[-1], pd.Timestamp('2022-04-29'))
        pd.testing.assert_frame_equal(ar.append_periods(result, [self.changed], self.observed), result)
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            ar.append_periods(baseline, [new, dict(new, ROEJQ=7.)], self.observed)

    def test_refresh_keeps_baseline_and_raw_response_but_bad_pages_do_not_change_cache(self):
        path = self.root / 'fin_indicator_em_300110.parquet'
        old = pd.DataFrame([self.old]).rename(columns=ar.FIELDS).drop(columns='SECURITY_CODE')
        for col in ['date', 'report_date']:
            old[col] = pd.to_datetime(old[col])
        old.to_parquet(path)
        before = path.read_bytes()
        cfg = {'cache_dir': str(self.root), 'fin_cache_days': -1}
        with patch.object(fund, '_load_config', return_value=cfg), patch('requests.Session') as session, \
                patch.object(fund._snapshot, 'freeze_barrier'):
            get = session.return_value.__enter__.return_value.get
            get.return_value = response(self.changed, report('2021-12-31', '2022-03-31', 8.))
            fin = fund.get_financial_indicator('300110')
            self.assertEqual(fin.rev_yoy.tolist(), [304.53, 8.])
            history = self.root / 'financial_history'
            saved, = (history / 'baseline' / '300110').iterdir()
            self.assertEqual(ar.verified(saved), before)
            receipt, = (history / 'receipts' / '300110').iterdir()
            self.assertEqual(ar.read_capture(receipt)[1][0], self.changed)
            current = path.read_bytes()
            inode = path.stat().st_ino
            get.return_value = response(self.changed)
            fund.get_financial_indicator('300110')
            self.assertEqual(path.stat().st_ino, inode)
            self.assertEqual(path.read_bytes(), current)
            get.return_value = response(self.changed, count=2)
            with self.assertRaisesRegex(fund.DataFetchError, 'row count'):
                fund.get_financial_indicator('300110')
            self.assertEqual(path.read_bytes(), current)
            get.reset_mock()
            fund.get_financial_indicator('300110', read_only=True)
            get.assert_not_called()
