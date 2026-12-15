"""Offline generation and verification of versioned archive files."""

from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import sys
from uuid import uuid4

import pandas as pd

HERE = Path(__file__).resolve().parent
if not (HERE / "ruleunit_lib").is_dir():
    sys.path.insert(0, str(HERE.parent))

from derived import TargetCatalogue, build_keywords, build_references, build_sources, make_catalogue
from source_model import parse_date
from media_archive import latest_document, verified_media
from normalize import as_markdown, extract_ruleunits, parse_blocks, prepare


DERIVED_FILES = ("catalogue", "keywords", "references")


def json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def sha(text):
    return sha256(text.encode("utf-8")).hexdigest()


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        if isinstance(content, bytes):
            temp.write_bytes(content)
        else:
            temp.write_text(content, encoding="utf-8", newline="\n")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def publish_files(changes):
    changed = 0
    for path, content in sorted(changes.items(), key=lambda item: item[0].name == "index.json"):
        old = path.read_bytes() if path.exists() else None
        new = content if isinstance(content, bytes) else content.encode("utf-8")
        if old != new and (isinstance(content, bytes) or old is None or path.read_text(encoding="utf-8") != content):
            atomic_write(path, content)
            changed += 1
    return changed


def verified_archive(directory, revisions, *, allow_missing_metadata=False):
    index_path = directory / "index.json"
    if not index_path.exists():
        if directory.exists() and any(directory.rglob("*.md")):
            raise ValueError(f"Markdown files exist without a revision index: {directory.name}")
        return []
    entries = json.loads(index_path.read_text(encoding="utf-8"))["revisions"]
    available = {revision.key: revision for revision in revisions}
    if not entries or len({entry["key"] for entry in entries}) != len(entries):
        raise ValueError(f"Empty or duplicate archive entries in {directory.name}")
    for entry in entries:
        key = entry["key"]
        if key not in available and not allow_missing_metadata:
            raise ValueError(f"Published revision is missing from current KCSC metadata: {key}")
        stable = available[key].metadata() if key in available else {}
        if any(entry[k] != stable[k] for k in stable):
            raise ValueError(f"Published metadata changed at source for {directory.name} {key}; review before updating")
        path = directory / "revisions" / f"{key}.md"
        if sha(path.read_text(encoding="utf-8")) != entry["markdown_sha256"]:
            raise ValueError(f"Archived Markdown hash mismatch: {path.name}")
        image_digest = entry.get("image_markdown_sha256")
        if image_digest and sha(path.with_suffix(".source.md").read_text(encoding="utf-8")) != image_digest:
            raise ValueError(f"Original image Markdown checksum mismatch: {path.name}")
        if "derived_sha256" in entry:
            for kind in DERIVED_FILES:
                archive_derived_text(directory / "revisions", entry, kind)
    latest = max(entries, key=lambda e: e["key"])
    latest_hash = latest.get("latest_markdown_sha256", latest["markdown_sha256"])
    if sha((directory / "latest.md").read_text(encoding="utf-8")) != latest_hash:
        raise ValueError(f"Latest Markdown hash mismatch: {directory.name}")
    return entries


def plan_document(directory, revisions, build, *, allow_missing_metadata=False):
    if not revisions:
        raise ValueError("No revision found at or after the configured baseline")
    published = verified_archive(directory, revisions, allow_missing_metadata=allow_missing_metadata)
    old_latest = max(published, key=lambda e: e["key"], default=None)
    entries = {entry["key"]: entry for entry in published}
    changes = {}
    previous = None
    for revision in revisions:
        if revision.key not in entries:
            entry, markdown = build(revision, previous)
            entries[revision.key] = entry
            changes[directory / "revisions" / f"{revision.key}.md"] = markdown
        previous = entries[revision.key]
    if changes:
        ordered = sorted(entries.values(), key=lambda entry: entry["key"])
        latest = ordered[-1]
        if old_latest is None or old_latest["key"] != latest["key"]:
            changes[directory / "latest.md"] = latest_document(changes[directory / "revisions" / f"{latest['key']}.md"])
        changes[directory / "index.json"] = json_text(
            {"schema": 1, "code": latest["code"], "latest_key": latest["key"], "revisions": ordered}
        )
    return changes


def build_revision(revision, previous, rules, work, raw_blocks, *, media=None):
    work.mkdir(parents=True, exist_ok=True)
    raw_text = json_text({"source": revision.metadata(), "blocks": raw_blocks})
    atomic_write(work / "source.json", raw_text)
    audit = []
    try:
        blocks = prepare(parse_blocks(raw_blocks), rules, audit)
        codes = extract_ruleunits(revision, blocks, work, audit, rules.get("required_codes", []))
        if previous:
            old_count = previous["ruleunit_count"]
            if len(codes) * 5 < old_count * 4:
                minimum = rules.get("reviewed_minimum_ruleunits")
                audit.append({"kind": "large_count_drop", "before": old_count, "after": len(codes),
                              "reviewed_minimum_ruleunits": minimum})
                if not isinstance(minimum, int) or minimum <= 0 or len(codes) < minimum:
                    raise ValueError(f"Ruleunit count fell by more than 20%: {old_count} -> {len(codes)}")
        raw_hash = sha(raw_text)
        markdown = as_markdown(revision, blocks, raw_hash, media)
        if len(markdown.encode("utf-8")) > 20_000_000:
            raise ValueError("Markdown exceeds the archive's size limit")
        atomic_write(work / "preview.md", markdown)
        entry = revision.metadata() | {"key": revision.key, "source_sha256": raw_hash,
                                       "markdown_sha256": sha(markdown), "ruleunit_count": len(codes)}
        if media:
            entry.update(media=sorted(media.files), latest_markdown_sha256=sha(latest_document(markdown)))
        return entry, markdown
    except Exception as exc:
        audit.append({"kind": "blocked", "error": str(exc)})
        raise
    finally:
        atomic_write(work / "audit.json", json_text(audit))


def archive_derived_text(revisions, entry, kind):
    path = revisions / f"{entry['key']}.{kind}.json"
    text = path.read_text(encoding="utf-8")
    if sha(text) != entry["derived_sha256"][kind]:
        raise ValueError(f"Archived {kind} hash mismatch: {path.name}")
    return text


def _archived_catalogue(revisions, entry, expected):
    catalogue = json.loads(archive_derived_text(revisions, entry, "catalogue"))
    if catalogue["schema"] != 1 or catalogue["revision"] != expected:
        raise ValueError(f"Archived reference catalogue scope mismatch: {expected['book']} {expected['key']}")
    return catalogue


def catalogue_records(output):
    for index in sorted(output.glob("*/*/index.json")):
        book = index.parent.name
        if index.parent.parent.name not in ("KDS", "KCS") or book[:3] != index.parent.parent.name:
            continue
        data = json.loads(index.read_text(encoding="utf-8"))
        for entry in data["revisions"]:
            key = entry["key"]
            if key != f"{parse_date(entry['revision_date'])}-{int(entry['source_id'])}":
                raise ValueError(f"Invalid archived revision key: {book}")
            if "derived_sha256" not in entry:
                continue
            expected = {
                "book": book, "key": key, "revision_date": entry["revision_date"], "source_id": entry["source_id"]
            }
            yield expected, partial(_archived_catalogue, index.parent / "revisions", entry, expected)


def published_catalogues(output):
    for _, read_catalogue in catalogue_records(output):
        yield read_catalogue()


def revision_sources(location):
    return build_sources(pd.read_parquet(location / "ruleunits.parquet"),
                         pd.read_parquet(location / "optional_sections.parquet"),
                         json.loads((location / "section_order.json").read_text(encoding="utf-8")))


def plan_derived_outputs(changes, pending, output):
    if not pending:
        return {"sections": 0, "references": 0, "unresolved": 0}
    nodes = {}
    for revision, directory, location in pending:
        sources = revision_sources(location)
        book = revision.code.replace(" ", "")
        nodes[(book, revision.key)] = (revision, directory, location, sources, make_catalogue(revision, sources))
    resolver = TargetCatalogue((entry[-1] for entry in nodes.values()), archived=catalogue_records(output))
    indexes = {}
    summary = {"sections": 0, "references": 0, "unresolved": 0}
    for revision, directory, location, sources, catalogue in nodes.values():
        links = build_references(revision, sources, resolver)
        keywords = build_keywords(revision, sources)
        documents = dict(catalogue=catalogue, keywords=keywords, references=links)
        sums = {}
        for kind, content in documents.items():
            text = json_text(content)
            atomic_write(location / f"{kind}.json", text)
            changes[directory / "revisions" / f"{revision.key}.{kind}.json"] = text
            sums[kind] = sha(text)
        index_path = directory / "index.json"
        if index_path not in indexes:
            indexes[index_path] = json.loads(changes[index_path])
        entry = next(row for row in indexes[index_path]["revisions"] if row["key"] == revision.key)
        entry["derived_sha256"] = sums
        entry["keywords_extractor"] = keywords["extractor"]
        summary["sections"] += len(keywords["sections"])
        summary["references"] += len(links["edges"])
        summary["unresolved"] += len(links["unresolved"])
    for path, data in indexes.items():
        changes[path] = json_text(data)
    return summary


def stage_revision_media(changes, entry, location, output):
    for filename in entry.get("media", []):
        target = output / "assets" / filename
        if target.exists():
            verified_media(target, filename)
        elif target not in changes:
            changes[target] = verified_media(location / "assets" / filename, filename)
