"""Check staged documentation against the public repository rules."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import yaml

from scripts import guard_public
from tests import doc_links


class PublicDocsTest(unittest.TestCase):
    """Check that path approval never skips staged content review."""

    def _check(self, path: str, text: str = "") -> int:
        with (
            mock.patch.object(
                guard_public, "_staged_files", return_value=[path]
            ),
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

    def test_review_base(self) -> None:
        """Use the PR base only when supplied and check rename targets."""
        with mock.patch.object(guard_public.subprocess, "run") as run:
            run.return_value.stdout = b"docs/notes.txt\0"
            for base in (None, "abc123"):
                with self.subTest(base=base):
                    with contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(guard_public.main(base), 1)
                    args = run.call_args.args[0]
                    self.assertIn("--cached", args)
                    self.assertIn("--no-renames", args)
                    self.assertEqual("abc123" in args, base is not None)

    def test_example_settings(self) -> None:
        """Check the guide against the shipped example configuration."""
        root = Path(__file__).resolve().parents[1]
        example = root / "configs/example.yaml"
        config = yaml.safe_load(example.read_text(encoding="utf-8"))
        page = root / "docs/configuration.md"
        self.assertEqual(doc_links.check_config_table(page, config), [])

    def test_stale_settings(self) -> None:
        """Catch renamed keys, changed values and an empty table."""
        with tempfile.TemporaryDirectory() as folder:
            page = Path(folder) / "guide.md"
            page.touch()
            self.assertTrue(doc_links.check_config_table(page, {}))
            page.write_text(
                "| `data.limit` | `1` |\n| `data.old` | `2` |\n",
                encoding="utf-8",
            )
            errors = doc_links.check_config_table(page, {"data": {"limit": 3}})
            self.assertEqual(len(errors), 2)
            self.assertIn("data.limit", errors[0])
            self.assertIn("data.old", errors[1])

    def test_document_links(self) -> None:
        """Check the actual index, relative paths and heading fragments."""
        root = Path(__file__).resolve().parents[1]
        errors, _ = doc_links.check_links(root)
        self.assertEqual(errors, [])
        self.assertEqual(doc_links.check_skills(root), [])

    def test_renamed_page_and_missing_anchors(self) -> None:
        """Ignore code blocks but catch stale links and omitted pages."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            docs = root / "docs"
            docs.mkdir()
            (docs / "README.md").write_text(
                "# Guide\n[old](old.md) [bad](#gone)\n"
                "```bash\n# gone\n[example](ignored.md)\n```\n",
                encoding="utf-8",
            )
            (docs / "new.md").touch()
            errors, _ = doc_links.check_links(root)
            self.assertEqual(len(errors), 3)
            self.assertIn("old.md", errors[0])
            self.assertIn("#gone", errors[1])
            self.assertIn("new.md", errors[2])
