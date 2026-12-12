"""Offline KCSC compiler: authenticated API snapshots in, versioned Markdown out."""

import argparse
from collections import Counter
from html.parser import HTMLParser
import json
from pathlib import Path
import re

from bs4 import BeautifulSoup, Comment, NavigableString

from archive_core import (
    archive_derived_text, atomic_write, build_revision, json_text, plan_derived_outputs, plan_document,
    revision_sources, sha, stage_revision_media, verified_archive,
)
from content_markup import extract_item_marker, normalize_extracted_text
from derived import build_keywords
from normalize import extract_ruleunits, parse_blocks, prepare
from source_model import KEYWORD_EXTRACTOR, Revision


SECTION_LABEL = re.compile(r"(?:\d+(?:\.\d+)*\.?|[A-Z]\.(?:\d+(?:\.\d+)*\.?)?)")
APPENDIX_LABEL = re.compile(r"^\(?\ubd80\ub85d(?:\s*[A-Z0-9]+)?(?:[.)\s]|$)")
PRINTED_LABEL = re.compile(r"^(?:[A-Z]\.(?:\d+(?:\.\d+)*)?|\d+(?:\.\d+)*)(?![.\d])")
SNAPSHOT_FILE = re.compile(r"K(?:DS|CS)\d{6}-\d{4}-\d{2}-\d{2}-\d+\.json")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class MediaCount(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = Counter()

    def handle_starttag(self, tag, attrs):
        if tag in {"img", "table"}:
            self.tags[tag] += 1


def block_parts(html):
    # A fragment without a doctype can enter quirks mode and leave tables inside a paragraph.
    document = BeautifulSoup("<!doctype html><html><body>" + html + "</body></html>", "html5lib")
    body = document.body
    if body.select_one("canvas, svg"):
        raise ValueError("API body contains an unsupported graphic format")
    elements = [node for node in body.select("p, table, img")
                if node.find_parent(("p", "table")) is None]
    root_text = [text for text in body.find_all(string=True)
                 if not isinstance(text, Comment) and normalize_extracted_text(text)
                 and not text.find_parent(("p", "table", "style", "script"))]
    for fragment in root_text:
        # Text outside a block is not safe to discard or move to a guessed position.
        if str(fragment).strip():
            raise ValueError("API body contains text outside supported paragraph/table blocks")
    return elements


def same_heading(left, right):
    return re.sub(r"\s+", "", left) == re.sub(r"\s+", "", right)


def api_blocks(snapshot, revision):
    document = snapshot["api"]
    compact = revision.code.replace(" ", "")
    if (document["no"], document["codeType"], str(document["code"])) != (revision.source_id, compact[:3], compact[3:]):
        raise ValueError("The snapshot body and revision identify different books or editions")
    groups = document["list"]
    sorts = [g.get("sort") for g in groups]
    if not sorts or any(not isinstance(n, int) or n <= 0 for n in sorts) or len(set(sorts)) != len(sorts):
        raise ValueError("API block order is missing or duplicated")
    blocks, repairs = [], []
    image_count, table_count = 0, 0
    appendix_depth = None
    for group in sorted(groups, key=lambda g: g["sort"]):
        raw = group.get("contents")
        if not isinstance(raw, str):
            raise ValueError("API block contents are not HTML")
        level, order = group["level"], group["sort"]
        if not isinstance(level, int) or not 1 <= level <= 64:
            raise ValueError("API block depth is outside the supported range")
        label = normalize_extracted_text(group.get("label"))
        title = normalize_extracted_text(group.get("title"))
        elements = block_parts(raw)
        expected = MediaCount()
        expected.feed(raw)
        found = Counter(tag for node in elements for tag in ("img", "table")
                        for _ in range((node.name == tag) + len(node.find_all(tag))))
        if found != expected.tags:
            raise ValueError(f"API sort {order}: HTML parser did not preserve every image and table")
        seen_title = False
        for part, node in enumerate(elements, start=1):
            text = normalize_extracted_text(node.get_text(" ", strip=True))
            appendix_start = APPENDIX_LABEL.match(label) and same_heading(text, title)
            printed = PRINTED_LABEL.match(text)
            appendix_section = (
                appendix_depth is not None and level > appendix_depth
                and APPENDIX_LABEL.match(re.sub(r"\s+", "", title))
                and SECTION_LABEL.fullmatch(label) and printed
                and printed[0].rstrip(".") == label.rstrip(".")
                and len(text) > printed.end()
            )
            is_title = node.name == "p" and not seen_title and bool(
                (SECTION_LABEL.fullmatch(label) and title and same_heading(text, title))
                or appendix_start or appendix_section
            )
            if is_title:
                seen_title = True
                heading = title
                if appendix_start:
                    appendix_depth = level
                    heading = re.sub(r"\ubd80\s+\ub85d", "\ubd80\ub85d", title, count=1)
                elif appendix_section:
                    heading = text[:printed.end()] + " " + text[printed.end():].lstrip(". ")
                elif appendix_depth is not None and level <= appendix_depth:
                    appendix_depth = None
                if heading != text and len(node.contents) == 1 and isinstance(node.contents[0], NavigableString):
                    node.string.replace_with(heading)
                    repairs.append({"sort": order, "before": text, "after": heading, "evidence": "API label and title"})
            marker = extract_item_marker(label) if part == 1 and not is_title else ""
            image_count += (node.name == "img") + len(node.select("img"))
            table_count += (node.name == "table") + len(node.select("table"))
            blocks.append({"id": f"api:{order}", "part": part, "depth": str(level),
                           "title": str(is_title).lower(), "tag": node.name,
                           "html": str(node), "markers": [marker] if marker else []})
        if SECTION_LABEL.fullmatch(label) and not seen_title and elements:
            raise ValueError(f"API sort {order}: printed heading conflicts with title/label metadata")
    return blocks, repairs, image_count, table_count


def compile_one(snapshot, output, work):
    rev = Revision.from_metadata(snapshot["revision"])
    compact = rev.code.replace(" ", "")
    folder = output / compact[:3] / compact
    published = verified_archive(folder, [rev], allow_missing_metadata=True)
    if any(entry["key"] == rev.key for entry in published):
        return None
    previous = max((entry for entry in published if entry["key"] < rev.key), key=lambda e: e["key"], default=None)
    location = work / compact / rev.key
    blocks, repairs, image_count, table_count = api_blocks(snapshot, rev)
    entry, markdown = build_revision(rev, previous, {}, location, blocks, archive_media=True)
    atomic_write(location / "api_repairs.json", json_text(repairs))
    image_refs = re.findall(r'<img src="\.\./\.\./\.\./assets/([a-f0-9]{64}\.[a-z]+)"', markdown)
    if (len(image_refs), len(re.findall(r"<table(?:\s|>)", markdown))) != (image_count, table_count):
        raise ValueError("Emitted Markdown and API body disagree on image or table count")
    entry.update(
        acquisition="KCSC OpenAPI CodeViewer",
        api_body_sha256=sha(json_text(snapshot["api"])),
        api_updated_at=snapshot["listing"].get("api_updated_at"),
        media_occurrences=image_count, table_count=table_count,
    )
    changes = plan_document(folder, [rev], lambda r, p: (entry, markdown), allow_missing_metadata=True)
    stage_revision_media(changes, entry, location, output)
    return changes, (rev, folder, location), entry


def load_batch(spool, output, work, *, refresh_keywords=False):
    if spool.is_relative_to(output) or output.is_relative_to(spool) or work.is_relative_to(output):
        raise ValueError("Raw API snapshots and compiler work must be outside published data")
    manifest = read(spool / "batch.json")
    if manifest["schema"] != 1 or manifest.get("refresh_keywords", False) != refresh_keywords:
        raise ValueError("Unexpected API batch schema or publication mode")
    return manifest


def batch_snapshots(manifest, spool):
    seen_books = set()
    for filename in manifest["snapshots"]:
        if not SNAPSHOT_FILE.fullmatch(filename):
            raise ValueError("Unsafe snapshot filename")
        snapshot = read(spool / filename)
        rev = Revision.from_metadata(snapshot["revision"])
        compact = rev.code.replace(" ", "")
        if filename != f"{compact}-{rev.key}.json" or snapshot["schema"] != 1:
            raise ValueError("Snapshot manifest identity mismatch")
        if compact in seen_books:
            raise ValueError("API batch contains more than one current edition of a book")
        seen_books.add(compact)
        yield snapshot, rev, compact


def publish_files(changes):
    changed = 0
    for path, content in sorted(changes.items(), key=lambda item: item[0].name == "index.json"):
        old = path.read_bytes() if path.exists() else None
        new = content if isinstance(content, bytes) else content.encode("utf-8")
        if old != new and (isinstance(content, bytes) or old is None or path.read_text(encoding="utf-8") != content):
            atomic_write(path, content)
            changed += 1
    return changed


def compile_batch(spool, output, work):
    manifest = load_batch(spool, output, work)
    index_path = output / "_inventory" / "api_tracking.json"
    tracking = read(index_path) if index_path.exists() else {"schema": 1, "books": {}}
    changes, pending, compiled, failures = {}, [], [], []
    tracking["books"].update(manifest["failures"])
    for snapshot, rev, compact in batch_snapshots(manifest, spool):
        known = set()
        idx = output / compact[:3] / compact / "index.json"
        if idx.exists():
            known.update(entry["source_id"] for entry in read(idx)["revisions"])
        record = {
            "listing": snapshot["listing"],
            "history": snapshot["history"],
            "past_bodies_not_collected": [row for row in snapshot["history"]
                                         if row["source_id"] not in known | {rev.source_id}],
        }
        try:
            result = compile_one(snapshot, output, work)
            if result:
                book_changes, target, entry = result
                changes.update(book_changes)
                pending.append(target)
                compiled.append({"code": compact, "revision": rev.key, "images": entry["media_occurrences"],
                                 "tables": entry["table_count"], "ruleunits": entry["ruleunit_count"]})
            tracking["books"][compact] = record | {"status": "archived"}
        except (ValueError, TypeError, KeyError) as exc:
            tracking["books"][compact] = record | {"status": "compiler_review", "reason": str(exc)}
            failures.append({"code": compact, "revision": rev.key, "reason": str(exc)})
    stats = plan_derived_outputs(changes, pending, output)
    changes[output / "_inventory" / "books.json"] = json_text(read(spool / "books.json"))
    changes[index_path] = json_text(tracking)
    report = {"compiled": compiled, "failures": failures, "derived": stats, "changed_files": publish_files(changes),
              "tracking": dict(Counter(entry["status"] for entry in tracking["books"].values()))}
    atomic_write(work / "last_run.json", json_text(report))
    return report


def refresh_one(snapshot, rev, folder, location):
    entries = verified_archive(folder, [rev], allow_missing_metadata=True)
    entry = next((row for row in entries if row["key"] == rev.key), None)
    if entry is None or not entry.get("api_body_sha256"):
        raise ValueError("No verified archived edition matches the snapshot")
    if entry.get("keywords_extractor") == KEYWORD_EXTRACTOR:
        return {}
    if sha(json_text(snapshot["api"])) != entry["api_body_sha256"]:
        raise ValueError("API payload changed since publication; kept the previous keyword file")
    blocks, _, _, _ = api_blocks(snapshot, rev)
    if sha(json_text({"source": rev.metadata(), "blocks": blocks})) != entry["source_sha256"]:
        raise ValueError("Parsed source differs from the published edition")
    location.mkdir(parents=True, exist_ok=True)
    audit = []
    extract_ruleunits(rev, prepare(parse_blocks(blocks), {}, audit), location, audit, [])
    sources = revision_sources(location)
    revisions = folder / "revisions"
    original = json.loads(archive_derived_text(revisions, entry, "catalogue"))
    expected = [(row["code"], row["body_state"]) for row in original["targets"] if row["kind"] == "section"]
    if expected != [(source.code, source.body_state) for source in sources]:
        raise ValueError("Section identities differ from the published catalogue")
    data = json_text(build_keywords(rev, sources))
    index_path = folder / "index.json"
    index = read(index_path)
    update = next(row for row in index["revisions"] if row["key"] == rev.key)
    update["derived_sha256"]["keywords"] = sha(data)
    update["keywords_extractor"] = KEYWORD_EXTRACTOR
    return {revisions / f"{rev.key}.keywords.json": data, index_path: json_text(index)}


def refresh_batch(spool, output, work):
    manifest = load_batch(spool, output, work, refresh_keywords=True)
    state = output / "_inventory" / "keyword_refresh.json"
    audit = read(state) if state.exists() else {"schema": 1, "books": {}}
    refreshed, failures, changes = [], {}, {}
    for code, failure in manifest["failures"].items():
        failures[code] = {"status": failure["status"], "source_id": failure["listing"]["source_id"],
                          "reason": failure["reason"]}
    for snapshot, rev, compact in batch_snapshots(manifest, spool):
        try:
            updates = refresh_one(snapshot, rev, output / compact[:3] / compact, work / compact / rev.key)
            if updates:
                changes.update(updates)
                refreshed.append(compact)
            audit["books"][compact] = {"status": "refreshed", "source_id": rev.source_id}
        except (ValueError, KeyError, TypeError) as exc:
            failures[compact] = {"status": "review", "source_id": rev.source_id, "reason": str(exc)}
    audit["books"].update(failures)
    changes[state] = json_text(audit)
    return {"refreshed": refreshed, "failures": failures, "changed_files": publish_files(changes)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spool", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--refresh-keywords", action="store_true")
    args = parser.parse_args()
    runner = refresh_batch if args.refresh_keywords else compile_batch
    report = runner(args.spool.resolve(), args.output.resolve(), args.work.resolve())
    print(json_text(report), end="")


if __name__ == "__main__":
    main()
