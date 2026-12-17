import hashlib
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

from jq_framework.data.fetchers import constituent_notices as notices


class ConstituentNoticeTest(unittest.TestCase):
    def test_timing_of_joint_review_and_after_close_change(self):
        self.assertEqual(notices._implementation("决定于2019年12月16日调整沪深300等指数"),
                         (date(2019, 12, 16), "on_date"))
        self.assertEqual(notices._implementation("自2022年2月11日收市后起"),
                         (date(2022, 2, 11), "after_close"))
        self.assertEqual(notices._implementation("2021年4月9日通知不再实施"),
                         (None, None))

    def test_search_paginates_and_deduplicates_across_titles(self):
        client = MagicMock()
        def page(url, params, timeout):
            response = MagicMock()
            batch = [{"id": 2, "headline": "调整样本"}]
            if params["pageNum"] == 2:
                batch = [{"id": 3, "headline": "不实施调整样本的通知"}]
            total = 101 if params["searchInput"] == "中证1000" else 1
            response.json.return_value = {"total": total, "data": batch}
            return response
        client.get.side_effect = page
        self.assertEqual([r["id"] for r in notices.search_notices("csi1000", client)], [2, 3])
        self.assertEqual(client.get.call_count, 3)

    def test_archives_partial_and_metadata_only_runs_without_losing_evidence(self):
        client = MagicMock()
        rows = [{"id": 42, "itemDate": "2019-12-02", "headline": "调整样本"}]
        detail = {"title": "调整样本", "content": "于2019年12月16日调整",
                  "enclosureList": [{"fileUrl": "https://example.test/review.pdf"}]}
        client.get.return_value.json.return_value = {"data": detail}
        client.get.return_value.url = "https://example.test/notice?id=42"
        attachment = client.get.return_value.__enter__.return_value
        with tempfile.TemporaryDirectory() as td, patch.object(notices, "search_notices", return_value=rows):
            attachment.iter_content.return_value = iter([b"%PDF-archive"])
            records, full = notices.download_notices("csi1000", td, session=client)
            self.assertEqual(records[0]["files"][0]["sha256"], hashlib.sha256(b"%PDF-archive").hexdigest())
            original = full.read_bytes()
            attachment.iter_content.return_value = iter([b"<!doctype html>"])
            partial, manifest = notices.download_notices("csi1000", td, session=client)
            self.assertIn("error", partial[0]["files"][0])
            _, meta = notices.download_notices("csi1000", td, session=client, metadata_only=True)
            self.assertEqual(len({full, manifest, meta}), 3)
            self.assertEqual(full.read_bytes(), original)
            self.assertEqual(len(list(Path(td).rglob("*.pdf"))), 1)
