from datetime import date
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from archive_core import atomic_write, json_text, plan_derived_outputs, sha, verified_archive
from bareun_keywords import noun_terms, term_batches
from compile_api import compile_one, refresh_one
from derived import Source, build_keywords
from source_model import KEYWORD_EXTRACTOR, Revision


class KeywordTests(unittest.TestCase):
    def test_keep_compound_noun_but_lift_no_derivational_verb(self):
        terms = noun_terms([
            ("\ucca0\uadfc", "NNG"), ("\ucf58\ud06c\ub9ac\ud2b8", "NNG"), ("\uc758", "JKG"),
            ("\uc815\ucc29\uae38\uc774", "NNG"), ("\ub97c", "JKO"),
            ("\uac80\ud1a0", "NNG"), ("\ud558", "XSV"), ("\uace0", "EC"),
            ("\ud6a8", "NNG"), ("BIM", "SL"), ("MPa", "SL"),
        ])
        self.assertEqual(list(terms), ["\ucca0\uadfc\ucf58\ud06c\ub9ac\ud2b8", "\uc815\ucc29\uae38\uc774", "\ud6a8", "BIM"])

    def test_keep_title_order_without_media_or_duplicate_terms(self):
        rev = Revision("KDS 14 31 10", 1, date(2025, 1, 1), "Test")
        rows = [Source("KDS143110_0401", "4.1 BIM Frame", '<img src="x"> Frame Beam', "body", 0)]
        with patch("derived.extract_keyword_lists", return_value=[["BIM", "Frame"], ["frame", "Beam"]]) as extract, \
                patch("derived.engine_metadata", return_value={"name": "test"}):
            result = build_keywords(rev, rows)
        extract.assert_called_once_with(["BIM Frame", "Frame Beam"])
        self.assertEqual(result["sections"][0]["keywords"], ["BIM", "Frame", "Beam"])
        self.assertEqual(result["extractor"], KEYWORD_EXTRACTOR)

    def test_batched_texts_preserve_slots_and_drop_standard_ids(self):
        self.assertEqual(list(term_batches(["KDS 14 31 10", "", "Beam"])), [[(2, "Beam")]])

    def test_refresh_changes_only_keywords_and_their_index_hash(self):
        rev = Revision("KDS 14 31 10", 1, date(2025, 1, 1), "Test")
        snapshot = {"revision": rev.metadata(), "listing": {}, "api": {
            "no": 1, "codeType": "KDS", "code": "143110", "list": [
                {"sort": 1, "level": 1, "label": "1.", "title": "1. Beam", "contents": "<p>1. Beam</p>"},
                {"sort": 2, "level": 2, "label": "body", "title": "1. Beam",
                 "contents": "<p>(1) Beam stability.</p>"},
            ],
        }}
        with TemporaryDirectory() as root, patch("derived.engine_metadata", return_value={"name": "test"}), \
                patch("derived.extract_keyword_lists", side_effect=lambda texts: [["Beam"] for _ in texts]):
            output = Path(root) / "archive"
            work = Path(root) / "work"
            changes, target, _ = compile_one(snapshot, output, work)
            plan_derived_outputs(changes, [target], output)
            folder = target[1]
            index = folder / "index.json"
            changes[index] = changes[index].replace(KEYWORD_EXTRACTOR, "legacy")
            for path, data in changes.items():
                atomic_write(path, data)
            modified = dict(snapshot, api={**snapshot["api"], "no": 2})
            with self.assertRaisesRegex(ValueError, "payload changed"):
                refresh_one(modified, rev, folder, work / "changed")
            updates = refresh_one(snapshot, rev, folder, work / "refresh")
            keyword_path = folder / "revisions" / f"{rev.key}.keywords.json"
            self.assertEqual(set(updates), {index, keyword_path})
            for path, data in updates.items():
                atomic_write(path, data)
            entries = verified_archive(folder, [rev])
            self.assertEqual(entries[0]["derived_sha256"]["keywords"], sha(updates[keyword_path]))
            self.assertEqual(entries[0]["keywords_extractor"], KEYWORD_EXTRACTOR)
