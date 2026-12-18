import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from archive_core import atomic_write, json_text, sha
from formula_ocr import discover
from formula_render import (
    formula_path, image_markdown_path, load_transcription, render_archive, render_image_groups, render_markdown,
)
from media_archive import latest_document


class FormulaRenderingTests(unittest.TestCase):
    equation = "a" * 64 + ".gif"
    missing = "b" * 64 + ".gif"
    key = "2026-02-23-5915"

    def image(self, filename):
        return f'<img src="../../../assets/{filename}" alt="KCSC image">'

    def edition(self, archive, source):
        book = archive / "KDS" / "KDS314020"
        revision = book / "revisions" / f"{self.key}.md"
        atomic_write(revision, source)
        atomic_write(book / "latest.md", latest_document(source))
        atomic_write(book / "index.json", json_text({
            "schema": 1, "code": "KDS 31 40 20", "latest_key": self.key, "revisions": [{
                "key": self.key, "markdown_sha256": sha(source),
                "latest_markdown_sha256": sha(latest_document(source)),
                "media": [self.equation, self.missing], "derived_sha256": {"catalogue": "original"},
            }],
        }))
        return book, revision

    def test_numbered_and_inline_math_use_latex_and_missing_values_use_images(self):
        image = self.image(self.equation)
        missing = self.image(self.missing)
        latex = r"\frac{a_i}{b} < 7"
        inline = "$" + chr(96) + latex + chr(96) + "$"
        lines = [
            f"{image} (4.2-1)", "", f"{missing} (4.2-2)", "", "A paragraph.",
            f"Use {image} in this calculation.", "",
            f"<table><tr><td>{image}</td><td>{missing}</td></tr></table>", "",
            "Then see the illustration.", "", image, "", "\uadf8\ub9bc 4.2-1",
        ]
        markdown = "\n".join(lines)
        rendered = render_markdown(markdown, {self.equation: ("latex", latex)}.get)
        self.assertIn("$$\n" + latex + r" \tag{4.2-1}" + "\n$$", rendered)
        self.assertIn(f"Use {inline} in this calculation.", rendered)
        self.assertIn(f"<td>\n\n{inline}\n\n</td><td>{missing}</td>", rendered)
        self.assertIn(f"{missing} (4.2-2)", rendered)
        self.assertIn(f"{image}\n\n\uadf8\ub9bc 4.2-1", rendered)

    def test_archive_updates_hashes_reuses_the_original_and_restores_image_on_cache_removal(self):
        source = f"{self.image(self.equation)} (4.2-1)\n\n{self.image(self.missing)} (4.2-2)\n"
        with TemporaryDirectory() as folder:
            archive = Path(folder)
            book, revision = self.edition(archive, source)
            cache = formula_path(archive, self.equation)
            atomic_write(cache, json_text({"schema": 1, "kind": "latex", "value": r"\frac{a}{b}"}))

            self.assertEqual(render_archive(archive), {"rendered_editions": 1, "rendered_files": 4})
            displayed = revision.read_text()
            latest = (book / "latest.md").read_text()
            index = json.loads((book / "index.json").read_text())["revisions"][0]
            self.assertEqual(index["markdown_sha256"], sha(displayed))
            self.assertEqual(index["latest_markdown_sha256"], sha(latest))
            self.assertEqual(index["image_markdown_sha256"], sha(source))
            self.assertEqual(index["derived_sha256"], {"catalogue": "original"})
            self.assertEqual(image_markdown_path(revision).read_text(), source)
            self.assertEqual(list(discover(archive, set())), [self.equation, self.missing])
            self.assertEqual(render_archive(archive)["rendered_editions"], 0)

            atomic_write(cache, json_text({"schema": 1, "kind": "latex", "value": "x^2"}))
            self.assertEqual(render_archive(archive)["rendered_editions"], 1)
            self.assertIn("x^2", revision.read_text())
            cache.unlink()
            self.assertEqual(render_archive(archive)["rendered_editions"], 1)
            self.assertEqual(revision.read_text(), source)
            self.assertEqual((book / "latest.md").read_text(), latest_document(source))

    def test_numbered_equation_layout_table_is_promoted_without_changing_data_tables(self):
        image = self.image(self.equation)
        table = f"<table>\n<tbody><tr><td>\n{image}</td>\n<td>(4.9.3.3-1)</td></tr></tbody>\n</table>"
        captioned = table.replace("<table>", "<table><caption>Results</caption>")
        nested = f"<table><tr><td>\n{table}\n</td></tr></table>"
        markdown = "\n\n".join((table, captioned, nested, table.replace(self.equation, self.missing)))
        value = r"\frac{a_i}{b}"
        rendered = render_markdown(markdown, {self.equation: ("latex", value)}.get)
        self.assertTrue(rendered.startswith("$$\n" + value + r" \tag{4.9.3.3-1}" + "\n$$\n\n"))
        updated = table.replace(f"<td>\n{image}</td>", f"<td>\n\n$`{value}`$\n\n</td>")
        self.assertIn(updated.replace("<table>", "<table><caption>Results</caption>"), rendered)
        self.assertIn(nested.replace(table, updated), rendered)
        self.assertTrue(rendered.endswith(table.replace(self.equation, self.missing)))

    def test_figure_caption_keeps_figure_but_allows_table_and_prose_to_use_cached_transcription(self):
        image = self.image(self.equation)
        table = f"<table><tr><td>{image}</td></tr></table>"
        paragraph = f"본문의 {image} 기호."
        caption = "그림 4.2-1"
        records = {self.equation: ("latex", "x")}

        markdown = "\n\n".join((image, caption, table))
        rendered = render_markdown(markdown, records.get)
        self.assertEqual(rendered, "\n\n".join((image, caption, "<table><tr><td>\n\n$`x`$\n\n</td></tr></table>")))

        markdown = "\n\n".join((image, caption, paragraph))
        rendered = render_markdown(markdown, records.get)
        self.assertEqual(rendered, "\n\n".join((image, caption, "본문의 $`x`$ 기호.")))

        markdown = f"{image}\n\n{caption} {image}의 길이"
        self.assertEqual(render_markdown(markdown, records.get), f"{image}\n\n{caption} $`x`$의 길이")

        markdown = f"{image} (4.2-1)\n\n{caption}\n\n{image} (4.2-2)"
        rendered = render_markdown(markdown, records.get)
        self.assertIn(f"{image} (4.2-1)", rendered)
        self.assertIn(r"x \tag{4.2-2}", rendered)

    def test_invalid_or_uncertain_records_stay_as_images(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "formula.json"
            examples = (("uncertain", "x=1"), ("latex", r"\href{https://example.test}{x}"),
                        ("latex", "x $$"), ("latex", r"\frac{a}{b"), ("latex", ""))
            for kind, value in examples:
                with self.subTest(value=value):
                    atomic_write(path, json_text({"schema": 1, "kind": kind, "value": value}))
                    self.assertIsNone(load_transcription(path))

    def test_plain_text_in_definition_and_table_is_escaped_and_published(self):
        image = self.image(self.equation)
        markdown = f"### 1.4 용어의 정의\n\n{image}는 설명입니다.\n\n<table><tr><td>{image}</td></tr></table>"
        with TemporaryDirectory() as folder:
            archive = Path(folder)
            _, revision = self.edition(archive, markdown)
            atomic_write(formula_path(archive, self.equation),
                         json_text({"schema": 1, "kind": "text", "value": "A_[값] < B"}))
            self.assertEqual(render_archive(archive)["rendered_editions"], 1)
            displayed = revision.read_text()
            self.assertIn(r"A\_\[값\] &lt; B는 설명입니다.", displayed)
            self.assertIn("<td>A_[값] &lt; B</td>", displayed)
            self.assertEqual(image_markdown_path(revision).read_text(), markdown)

    def test_table_math_preserves_caption_spans_text_and_images(self):
        image = self.image(self.equation)
        other = self.image(self.missing)
        source = (f'<table><caption>표 1: {image}</caption><tr><th rowspan="2">구분</th>'
                  f'<td>A_[1] &amp; 길이 {image}<br>{other}</td></tr>'
                  '<tr><td>10</td></tr></table>')
        value = r"\frac{x}{y}<2"
        rendered = render_markdown(source, {self.equation: ("latex", value)}.get)
        self.assertIn(f"<caption>\n\n표 1: $`{value}`$\n\n</caption>", rendered)
        self.assertIn('<th rowspan="2">구분</th>', rendered)
        self.assertIn(f"<td>\n\nA&#95;&#91;1&#93; &amp; 길이 $`{value}`$<br>{other}\n\n</td>", rendered)
        self.assertIn("<tr><td>10</td></tr>", rendered)

    def test_table_math_works_on_both_sides_of_a_nested_table(self):
        image = self.image(self.equation)
        nested = "<table><tr><td>원본 셀</td></tr></table>"
        source = f"<table><tr><td>앞 {image}{nested}뒤 {image}</td></tr></table>"
        rendered = render_markdown(source, {self.equation: ("latex", "x")}.get)
        self.assertEqual(rendered, f"<table><tr><td>\n\n앞 $`x`$\n\n{nested}\n\n뒤 $`x`$\n\n</td></tr></table>")

    def test_shared_blank_image_override_is_limited_to_its_edition(self):
        source = f"<table><tr><td>b{self.image(self.equation)}</td></tr></table>"
        digest = self.equation.split(".")[0]
        with TemporaryDirectory() as folder:
            archive = Path(folder)
            _, revision = self.edition(archive, source)
            sidecar = archive / "formulas" / "overrides.json"
            atomic_write(sidecar, json_text({"schema": 1, "editions": {
                "KDS314020/" + self.key: {digest: {"kind": "omit"}},
                "KDS341000/" + self.key: {digest: {"kind": "latex", "value": r"\beta"}},
            }}))
            self.assertEqual(render_archive(archive)["rendered_editions"], 1)
            self.assertEqual(revision.read_text(), "<table><tr><td>b</td></tr></table>")
            self.assertEqual(image_markdown_path(revision).read_text(), source)
            self.assertEqual(render_archive(archive)["rendered_editions"], 0)

    def test_image_group_replaces_complete_runs_and_keeps_table_boundaries(self):
        image = self.image(self.equation)
        original = f"<table><tr><td> {image} {image} </td><td> {image} </td></tr></table>"
        replacements = {(self.equation, self.equation): ("<img alt=\"two arrows\">", "")}
        updated = render_image_groups(original, replacements, f"KDS314020/{self.key}")
        self.assertEqual(updated, f'<table><tr><td> <img alt="two arrows"> </td><td> {image} </td></tr></table>')
        with self.assertRaisesRegex(ValueError, "exactly once"):
            render_image_groups(original + "\n\n" + original, replacements, f"KDS314020/{self.key}")

    def test_note_after_image_group_requires_standalone_markup(self):
        image = self.image(self.equation)
        replacements = {(self.equation,): (image, "원본 표기 20° ≥ θ")}
        edition = f"KDS314020/{self.key}"
        original = f"{image}\n\n그림 1.1-1"
        self.assertEqual(render_image_groups(original, replacements, edition),
                         f"{image}\n\n원본 표기 20° ≥ θ\n\n그림 1.1-1")
        with self.assertRaisesRegex(ValueError, "standalone"):
            render_image_groups(f"<td>{image}</td>", replacements, edition)


if __name__ == "__main__":
    unittest.main()
