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
        self.assertEqual(len(repairs), 2)
        markdown = as_markdown(rev, parse_blocks(blocks), "digest")
        self.assertIn(f"## {appendix}", markdown)
        self.assertIn("### A.1 Principles", markdown)
        self.assertIn("<table><tbody><tr><td></td></tr></tbody></table>", markdown)

    def test_conflicting_heading_is_not_silently_repaired(self):
        with self.assertRaisesRegex(ValueError, "conflicts"):
            self.blocks([{"sort": 1, "level": 1, "label": "1.", "title": "1. Scope", "contents": "<p>2. Other</p>"}])

    def test_trailing_dot_and_metadata_html_do_not_change_printed_number(self):
        _, (blocks, _, _, _) = self.blocks([
            {"sort": 1, "level": 2, "label": "3.13", "title": "3.13 Work<span> </span>",
             "contents": "<p><span>3.13.</span> Work</p>"},
        ])
        self.assertTrue(parse_blocks(blocks)[0].is_title)
        self.assertEqual(parse_blocks(blocks)[0].text, "3.13. Work")

    def test_annex_heading_keeps_formula_and_adds_space_without_losing_markup(self):
        label = "\ubd80\ub85d"
        _, (blocks, _, images, _) = self.blocks([
            {"sort": 1, "level": 1, "label": label, "title": label, "contents": f"<p>{label}</p>"},
            {"sort": 2, "level": 2, "label": "A.1", "title": "\ud6a8\uacfc <\uadf8\ub9bc>",
             "contents": '<p><span>A.1</span><img src="formula.gif">\ud6a8\uacfc</p>'},
        ])
        body = parse_blocks(blocks)[1]
        self.assertTrue(body.is_title)
        self.assertTrue(body.text.startswith('A.1 <img src="formula.gif"'))
        self.assertEqual(images, 1)

    def test_formula_with_source_script_and_no_image_is_rendered_as_text(self):
        rev, (blocks, _, images, tables) = self.blocks([
            {"sort": 1, "level": 1, "label": "1.", "title": "1. Scope", "contents": "<p>1. Scope</p>"},
            {"sort": 2, "level": 2, "label": "\ubcf8\ubb38", "title": "1. Scope",
             "contents": '<p><img data-script="a over b"> (1.1-1)</p>'},
        ])
        self.assertEqual((images, tables), (0, 0))
        self.assertIn("a over b (1.1-1)", as_markdown(rev, parse_blocks(blocks), "digest"))

    def test_no_heading_from_number_only_when_text_differs(self):
        with self.assertRaisesRegex(ValueError, "conflicts"):
            self.blocks([{"sort": 1, "level": 2, "label": "1.1", "title": "1.1 Heading",
                          "contents": "<p>1.1 Unrelated explanation.</p>"}])

    def test_a_section_reference_is_not_a_title(self):
        citation = "1.1\uc5d0 \ub530\ub978\ub2e4."
        with self.assertRaisesRegex(ValueError, "conflicts"):
            self.blocks([{"sort": 1, "level": 2, "label": "1.1", "title": citation, "contents": f"<p>{citation}</p>"}])

    def test_citation_and_formula_remain_under_previous_section_item(self):
        citation = "1.1(1)\u2460\uc758 \uae30\uc900\uc744 \ub530\ub978\ub2e4."
        bodies = "\ubcf8\ubb38"
        groups = [
            {"sort": 1, "level": 2, "label": "1.1", "title": "1.1 Earlier", "contents": "<p>1.1 Earlier</p>"},
            {"sort": 2, "level": 2, "label": "1.2", "title": "1.2 Current", "contents": "<p>1.2 Current</p>"},
            {"sort": 3, "level": 3, "label": "(1)", "title": "1.2 Current", "contents": "<p>(1) Applies.</p>"},
            {"sort": 4, "level": 2, "label": "1.1", "title": citation.replace("1.1", "1.1 "),
             "contents": f'<p>{citation} <img src="formula-a.gif"></p>'},
            {"sort": 5, "level": 3, "label": bodies, "title": citation,
             "contents": '<p><img src="formula-b.gif"> (1.2-1)</p>'},
            {"sort": 6, "level": 2, "label": "1.3", "title": "1.3 Next", "contents": "<p>1.3 Next</p>"},
        ]
        for previous in (groups[2], groups[2] | {"label": bodies, "level": 4, "contents": "<p>Applies.</p>"}):
            with self.subTest(previous=previous["label"]):
                _, (blocks, repairs, images, _) = self.blocks([*groups[:2], previous, *groups[3:]])
                actual = parse_blocks(blocks)
                self.assertEqual([(b.depth, b.is_title) for b in actual[3:]], [(4, False), (4, False), (2, True)])
                self.assertIn(citation, actual[3].text)
                self.assertEqual(images, 2)
                repair = next(entry for entry in repairs if entry["sort"] == 4)
                self.assertEqual((repair["section"], repair["last_sort"], repair["after_depth"]), ("1.2", 5, 4))

        clipped = citation + " <\uadf8\ub9bc>"
        with_formula = groups[3] | {"title": clipped,
                                    "contents": f'<p>{citation} <img src="data:image/gif;base64,QQ=="> rest.</p>'}
        continuation = groups[4] | {"title": clipped}
        _, (blocks, _, images, _) = self.blocks([*groups[:3], with_formula, continuation, groups[-1]])
        self.assertIn("rest.", parse_blocks(blocks)[3].text)
        self.assertEqual(images, 2)

        for invalid in (groups[:-1], groups[1:], [*groups[:2], groups[2] | {"title": "1.1 Earlier"}, *groups[3:]],
                        [*groups[:4], groups[4] | {"label": "(2)"}, groups[5]],
                        [*groups[:3], with_formula | {"title": clipped.replace("1.1", "1.2")}, continuation, groups[-1]],
                        [*groups[:-1], groups[-1] | {"contents": "<p>1.3 Other</p>"}]):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "API sort 4: printed heading conflicts"):
                    self.blocks(invalid)

    def test_particle_following_a_numbered_formula_is_not_a_citation(self):
        heading = "\uc5d0 \ub300\ud55c \uacc4\uc218"
        _, (blocks, _, images, _) = self.blocks([
            {"sort": 1, "level": 2, "label": "4.5.2.2", "title": heading + " <\uadf8\ub9bc>",
             "contents": f'<p>4.5.2.2 <img src="data:image/gif;base64,QQ==">{heading}</p>'},
        ])
        self.assertTrue(parse_blocks(blocks)[0].is_title)
        self.assertEqual(images, 1)

    def test_named_reference_heading_requires_a_corroborating_body(self):
        title = "1.1 \ucc38\uc870"
        head = {"sort": 1, "level": 2, "label": "1.1", "title": title, "contents": f"<p>{title}</p>"}
        body = {"sort": 2, "level": 3, "label": "\ubcf8\ubb38", "title": title, "contents": "<p>See the standard.</p>"}
        _, (blocks, _, _, _) = self.blocks([head, body])
        self.assertEqual([row.is_title for row in parse_blocks(blocks)], [True, False])
        with self.assertRaisesRegex(ValueError, "conflicts"):
            self.blocks([head])

    def test_clipped_image_heading_requires_adjacent_heading_and_direct_item(self):
        suffix = "and Modulus <\uadf8\ub9bc>"
        parent = {"sort": 2, "level": 2, "label": "3.2", "title": suffix,
                  "contents": '<p>3.2 Stress <img src="data:image/gif;base64,QQ=="> and Modulus</p>'}
        before = {"sort": 1, "level": 2, "label": "3.1", "title": "3.1 Intro", "contents": "<p>3.1 Intro</p>"}
        child = {"sort": 3, "level": 3, "label": "(1)", "title": suffix, "contents": "<p>(1) Apply.</p>"}
        _, (blocks, repairs, images, _) = self.blocks([before, parent, child])
        self.assertTrue(parse_blocks(blocks)[1].is_title)
        self.assertEqual(images, 1)
        self.assertTrue(any("clipped formula title" in row["evidence"] for row in repairs))
        with self.assertRaisesRegex(ValueError, "conflicts"):
            self.blocks([before, parent, child | {"title": "Different section"}])

    def test_circled_form_number_and_page_size_keep_scope_inside_appendix(self):
        appendix = "\ubd80\ub85d"
        for form in ("[\ubcc4\uc9c0 \uc81c23-\u2461\ud638 \uc11c\uc2dd]",
                     "[\ubcc4\uc9c0 \uc81c27\ud638 \uc11c\uc2dd : B4\ud6a1]"):
            with self.subTest(form=form):
                _, (blocks, _, _, _) = self.blocks([
                    {"sort": 1, "level": 1, "label": appendix, "title": appendix, "contents": f"<p>{appendix}</p>"},
                    {"sort": 2, "level": 2, "label": "\ubcf8\ubb38", "title": form, "contents": f"<p>{form}</p>"},
                    {"sort": 3, "level": 3, "label": "1.", "title": form, "contents": "<p>1. Overview</p>"},
                ])
                self.assertEqual([row.is_title for row in parse_blocks(blocks)], [True, True, True])

    def test_wrapped_export_heading_needs_identical_title_words(self):
        _, (blocks, _, _, _) = self.blocks([
            {"sort": 1, "level": 2, "label": "1.1", "title": "1.1 Materials",
             "contents": "<p>&lt;==1.1 =Materials==&gt;</p>"},
        ])
        self.assertEqual(parse_blocks(blocks)[0].text, "1.1 Materials")

    def test_loose_text_between_table_and_paragraph_is_preserved(self):
        _, (blocks, _, images, tables) = self.blocks([
            {"sort": 1, "level": 1, "label": "1.", "title": "1. Scope", "contents": "<p>1. Scope</p>"},
            {"sort": 2, "level": 2, "label": "table", "title": "1. Scope",
             "contents": "<div><span>Caption</span></div><table><tr><td>Cell</td></tr></table>Footnote<p>Next</p>"},
        ])
        out = parse_blocks(blocks)
        self.assertEqual([block.tag for block in out], ["p", "p", "table", "p", "p"])
        self.assertEqual([out[i].text for i in (1, 3, 4)], ["Caption", "Footnote", "Next"])
        self.assertEqual((images, tables), (0, 1))

    def test_orphaned_cell_is_not_silently_reclassified_as_prose(self):
        with self.assertRaisesRegex(ValueError, "table row or cell"):
            self.blocks([{"sort": 1, "level": 1, "label": "1.", "title": "1. Scope",
                          "contents": "<p>1. Scope</p><td>Orphaned cell</td>"}])

    def test_same_sort_is_only_reordered_for_proven_parent_and_child(self):
        parent = {"sort": 1, "level": 1, "label": "1.", "title": "1. Scope", "contents": "<p>1. Scope</p>"}
        child = {"sort": 1, "level": 2, "label": "(1)", "title": "1. Scope", "contents": "<p>(1) Content.</p>"}
        _, (blocks, _, _, _) = self.blocks([child, parent])
        self.assertEqual([row["id"] for row in blocks], ["api:1", "api:1:2"])
        self.assertEqual([row.is_title for row in parse_blocks(blocks)], [True, False])
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.blocks([child | {"title": "2. Different"}, parent])

    def test_depth_zero_requires_a_numbered_following_child(self):
        parent = {"sort": 1, "level": 0, "label": "\ubcf8\ubb38", "title": "1 Scope", "contents": "<p>1 Scope</p>"}
        child = {"sort": 2, "level": 2, "label": "1.1", "title": "1.1 Intro", "contents": "<p>1.1 Intro</p>"}
        _, (blocks, _, _, _) = self.blocks([parent, child])
        self.assertEqual([(row.depth, row.is_title) for row in parse_blocks(blocks)], [(1, True), (2, True)])
        with self.assertRaisesRegex(ValueError, "depth"):
            self.blocks([parent, child | {"label": "2.1", "title": "2.1 Intro", "contents": "<p>2.1 Intro</p>"}])

    def test_only_exact_nbsp_pair_after_table_is_removed(self):
        head = {"sort": 1, "level": 1, "label": "1.", "title": "1. Scope", "contents": "<p>1. Scope</p>"}
        table = {"sort": 2, "level": 2, "label": "table", "title": "1. Scope",
                 "contents": "<table><tr><td>Cell</td></tr></table>"}
        body = {"level": 2, "label": "\ubcf8\ubb38", "title": "1. Scope"}
        _, (blocks, _, _, tables) = self.blocks([
            head, table, body | {"sort": 3, "contents": "nb"}, body | {"sort": 4, "contents": "p;"},
            body | {"sort": 5, "contents": "Visible footnote."},
        ])
        self.assertEqual([row["id"] for row in blocks], ["api:1", "api:2", "api:5"])
        self.assertEqual(tables, 1)
        with self.assertRaisesRegex(ValueError, r"API sort 3-6 \(1\. Scope\): fragmented.*intact source required"):
            self.blocks([head, table, *(body | {"sort": i, "contents": text}
                                        for i, text in enumerate(("One", "Two", "Three", "Four"), 3))])
