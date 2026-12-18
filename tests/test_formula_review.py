from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from archive_core import atomic_write
from formula_review import delimiter_issue, scan_archive


class FormulaReviewTests(unittest.TestCase):
    def test_audit_reports_blank_images_and_markup_with_revision_locations(self):
        asset = "a" * 64 + ".gif"
        revision = "KDS/KDS314020/revisions/2026-02-23-5915.md"
        with TemporaryDirectory() as directory:
            archive = Path(directory)
            (archive / "assets").mkdir()
            Image.new("RGB", (4, 2), "white").save(archive / "assets" / asset)
            atomic_write(archive / revision, (
                "# Document\n\n$`x)`$\n\n"
                f'<img src="../../../assets/{asset}" alt="KCSC image">\n\n'
                "<table><tr><td><code>x</code></td></tr></table>\n"
            ))
            report = scan_archive(archive)
        self.assertEqual(report["scanned_editions"], 1)
        self.assertEqual([(row["kind"], row["line"], row["file"]) for row in report["issues"]], [
            ("unpaired_visible_delimiter", 3, revision),
            ("blank_image", 5, revision),
            ("table_code", 7, revision),
        ])

    def test_proper_intervals_and_list_markers_do_not_become_issues(self):
        self.assertIsNone(delimiter_issue(r"\left[0, 1\right)"))
        self.assertIsNone(delimiter_issue(r"[0, 1)"))
        self.assertIsNone(delimiter_issue("1)"))
        self.assertEqual(delimiter_issue(r"\left(x+y"), "unpaired_left_right")
