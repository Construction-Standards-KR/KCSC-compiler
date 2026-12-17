from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from formula_ocr import OcrError, backfill, discover, formula_path, source_formula_changes, validated_results


class FormulaOcrTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.archive = Path(temp.name)
        (self.archive / "assets").mkdir()
        self.revisions = self.archive / "KDS" / "KDS314020" / "revisions"
        self.revisions.mkdir(parents=True)

    def asset(self, width):
        data = BytesIO()
        Image.new("L", (width, 17), "white").save(data, format="GIF")
        image = data.getvalue()
        filename = f"{sha256(image).hexdigest()}.gif"
        (self.archive / "assets" / filename).write_bytes(image)
        return filename

    def img(self, filename):
        return f'<img src="../../../assets/{filename}" alt="KCSC image">'

    def edition(self, key, *lines):
        (self.revisions / f"{key}.md").write_text("\n\n".join(lines), encoding="utf-8")

    def test_reuse_across_revisions_and_include_inline_images_but_exclude_figures(self):
        formula, figure, inline, revised = (self.asset(width) for width in range(40, 44))
        self.edition("2026-01-01-1", f"{self.img(formula)} (4.2-1)",
                     f"{self.img(formula)} (4.2-2)", f"{self.img(figure)} (4.2-3)",
                     "\uadf8\ub9bc 4.2-3", f"Text with {self.img(inline)}")
        with patch("formula_ocr.transcribe", side_effect=[
            ("test-model", {"eq01": ("latex", "a = b"), "eq02": ("latex", "x")}),
            ("test-model", {"eq01": ("latex", "c = d")}),
        ]) as gemini:
            first = backfill(self.archive, "test-key", 12)
            self.assertEqual(first["submitted"], 2)
            self.assertEqual(gemini.call_count, 1)
            self.edition("2026-02-01-2", f"{self.img(formula)} (5.1-1)", f"{self.img(revised)} (4.2-1)")
            second = backfill(self.archive, "test-key", 12)
            self.assertEqual((second["submitted"], second["cached"]), (1, 2))
            self.assertEqual(gemini.call_count, 2)
            self.assertNotEqual(gemini.call_args_list[0].args[0], gemini.call_args_list[1].args[0])
            third = backfill(self.archive, "test-key", 12)
            self.assertEqual((third["submitted"], third["cached"]), (0, 3))
            self.assertEqual(gemini.call_count, 2)
        self.assertFalse(formula_path(self.archive, figure).exists())
        self.assertTrue(formula_path(self.archive, inline).is_file())
        data = json.loads(formula_path(self.archive, formula).read_text())
        self.assertEqual((data["kind"], data["value"], data["reviewed"]), ("latex", "a = b", False))

    def test_rejected_image_is_recorded_without_a_transcription(self):
        image = self.asset(42)
        self.edition("2026-01-01-1", f"{self.img(image)} (4.2-1)")
        rows = [{"id": "eq01", "kind": "image", "value": "label from the drawing"}]
        records = validated_results(rows, {"eq01"})
        with patch("formula_ocr.transcribe", return_value=("test-model", records)) as gemini:
            self.assertEqual(backfill(self.archive, "key", 12)["image"], 1)
            self.assertEqual(backfill(self.archive, "key", 12)["cached"], 1)
            gemini.assert_called_once()
        self.assertEqual(json.loads(formula_path(self.archive, image).read_text())["value"], "")

    def test_discovers_images_in_prose_tables_standalone_equations_and_captions(self):
        definition, nested, inline, table, figure, standalone, caption = (
            self.asset(width) for width in range(40, 47)
        )
        self.edition("2026-01-01-1", "### 1.4 용어의 정의", f"{self.img(definition)} : Term",
                     "#### 1.4.1 용어 설명", f"Definition with {self.img(nested)}.",
                     "### 1.5 참고자료", f"Body with {self.img(inline)}.", self.img(standalone), "식 설명",
                     self.img(figure), f"그림 1.5-1 {self.img(caption)}의 길이",
                     "<table>", f'<tr><td colspan="2">{self.img(table)}</td></tr>', "</table>",
                     "### 1.6 기호의 정의", self.img(figure), "그림 1.6-1")
        self.assertEqual(list(discover(self.archive, set())), [definition, nested, inline, standalone, caption, table])

    def test_source_formula_is_used_without_ocr_and_reviewed_record_is_preserved(self):
        filename = self.asset(40)
        self.edition("2026-01-01-1", f"{self.img(filename)} (4.2-1)")
        path, content = next(iter(source_formula_changes(self.archive, {filename: "a over b"}).items()))
        path.parent.mkdir()
        path.write_text(content)
        with patch("formula_ocr.transcribe") as gemini:
            self.assertEqual(backfill(self.archive, "key", 12)["cached"], 1)
            gemini.assert_not_called()
        self.assertEqual(json.loads(content)["kind"], "kcsc-script")
        path.write_text(json.dumps({"reviewed": True, "source": "gemini", "value": r"\frac{a}{b}"}))
        self.assertEqual(source_formula_changes(self.archive, {filename: "a over b"}), {})

    def test_api_error_keeps_completed_records_for_next_run(self):
        first, second = self.asset(40), self.asset(41)
        self.edition("2026-01-01-1", f"{self.img(first)} (4.2-1)", f"{self.img(second)} (4.2-2)")
        with patch("formula_ocr.BATCH_SIZE", 1), patch(
            "formula_ocr.transcribe",
            side_effect=[("test-model", {"eq01": ("latex", "a")}), OcrError("Gemini returned HTTP 429")],
        ):
            report = backfill(self.archive, "key", 12)
        self.assertEqual((report["latex"], report["error"]), (1, "Gemini returned HTTP 429"))
        self.assertTrue(formula_path(self.archive, first).exists())
        self.assertFalse(formula_path(self.archive, second).exists())

    def test_incomplete_response_splits_batch_and_keeps_image_if_singleton_fails(self):
        first, second = self.asset(40), self.asset(41)
        self.edition("2026-01-01-1", f"{self.img(first)} (4.2-1)", f"{self.img(second)} (4.2-2)")
        incomplete = {"modelVersion": "test-model", "candidates": [{"finishReason": "MAX_TOKENS"}]}
        complete = {"modelVersion": "test-model", "candidates": [{
            "finishReason": "STOP", "content": {"parts": [{
                "text": json.dumps([{"id": "eq01", "kind": "latex", "value": "a"}]),
            }]},
        }]}
        responses = [BytesIO(json.dumps(data).encode()) for data in (incomplete, complete, incomplete)]
        with patch("formula_ocr.urlopen", side_effect=responses) as request:
            report = backfill(self.archive, "key", 12)
            self.assertEqual((report["submitted"], report["latex"], report["uncertain"], report["requests"]),
                             (2, 1, 1, 3))
            self.assertEqual(backfill(self.archive, "key", 12)["cached"], 2)
            self.assertEqual(request.call_count, 3)
        self.assertEqual(json.loads(formula_path(self.archive, first).read_text())["value"], "a")
        fallback = json.loads(formula_path(self.archive, second).read_text())
        self.assertEqual((fallback["kind"], fallback["value"]), ("uncertain", ""))
        self.assertIn("MAX_TOKENS", fallback["ocr_error"])

    def test_rejects_missing_and_duplicate_results(self):
        row = {"id": "eq01", "kind": "latex", "value": "a"}
        for response in ([row], [row, row]):
            with self.subTest(response=response), self.assertRaises(OcrError):
                validated_results(response, {"eq01", "eq02"})


if __name__ == "__main__":
    unittest.main()
