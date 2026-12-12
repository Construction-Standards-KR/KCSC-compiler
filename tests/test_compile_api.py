from datetime import date
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compile_api import api_blocks
from normalize import as_markdown, parse_blocks
from source_model import Revision


class ApiCompilerTests(unittest.TestCase):
    def blocks(self, groups):
        rev = Revision("KDS 14 31 10", 1, date(2025, 1, 1), "Test")
        return rev, api_blocks({"api": {"no": 1, "codeType": "KDS", "code": "143110", "list": groups}}, rev)

    def test_appendix_scope_and_empty_table(self):
        appendix = "\ubd80\ub85d"
        label = "\ubd80 \ub85d"
        rev, (blocks, repairs, images, tables) = self.blocks([
            {"sort": 1, "level": 1, "label": appendix, "title": label, "contents": f"<p>{label}</p>"},
            {"sort": 2, "level": 2, "label": "A.1", "title": label, "contents": "<p>A.1 Principles</p>"},
            {"sort": 3, "level": 3, "label": "table", "title": label,
             "contents": "<p><table><tr><td></td></tr></table></p>"},
        ])
        self.assertEqual((images, tables), (0, 1))
        self.assertEqual(len(repairs), 1)
        markdown = as_markdown(rev, parse_blocks(blocks), "digest")
        self.assertIn(f"## {appendix}", markdown)
        self.assertIn("### A.1 Principles", markdown)
        self.assertIn("<table><tbody><tr><td></td></tr></tbody></table>", markdown)

    def test_conflicting_heading_is_not_silently_repaired(self):
        with self.assertRaisesRegex(ValueError, "conflicts"):
            self.blocks([{"sort": 1, "level": 1, "label": "1.", "title": "1. Scope", "contents": "<p>2. Other</p>"}])
