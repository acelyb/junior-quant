"""Check staged documentation against the public repository rules."""

import contextlib
import io
from pathlib import Path
import unittest
from unittest import mock

from scripts import guard_public


class PublicDocsTest(unittest.TestCase):
    """Check that path approval never skips staged content review."""

    def _check(self, path: str, text: str = "") -> int:
        with (
            mock.patch.object(guard_public, "_staged_files", return_value=[path]),
            mock.patch.object(
                guard_public, "_staged_diff_name_only", return_value=text
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            return guard_public.main()

    def test_document_index_matches_reviewed_pages(self) -> None:
        """Every approved page exists and is reachable from the index."""
        root = Path(__file__).resolve().parents[1]
        index = (root / "docs/README.md").read_text(encoding="utf-8")
        for path in guard_public.PUBLIC_DOCS:
            with self.subTest(path=path):
                body = (root / path).read_text(encoding="utf-8")
                self.assertEqual(self._check(path, body), 0)
                if path != "docs/README.md":
                    self.assertIn(f"({Path(path).name}", index)

    def test_rejects_unreviewed_paths(self) -> None:
        """Reject unknown documents, nested files and non-English names."""
        for path in ("docs/notes.md", "docs/tmp/data.md", "示例.md"):
            with self.subTest(path=path):
                self.assertEqual(self._check(path), 1)

    def test_reviews_approved_content(self) -> None:
        """An approved path still requires a content check."""
        self.assertEqual(self._check("docs/data.md", "年化" + "12%"), 1)
