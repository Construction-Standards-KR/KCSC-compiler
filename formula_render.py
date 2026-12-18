"""Materialize stored image transcriptions in archived Markdown."""

from collections import Counter
from html import escape, unescape
import json
import re

from archive_core import json_text, publish_files, sha
from citation_parser import OBJECT, OBJECT_CAPTION, object_number
from media_archive import NAME, REVISION_ASSET_PREFIX, latest_document, verified_media
from normalize import md_escape


BOOK_CODE = re.compile(r"K(?:DS|CS)\d{6}")
REVISION_KEY = re.compile(r"\d{4}-\d{2}-\d{2}-\d+")
ARCHIVED_IMAGE = rf'<img src="{re.escape(REVISION_ASSET_PREFIX)}(?P<file>{NAME.pattern})"[^>]*>'
SOURCE_IMAGE = re.compile(ARCHIVED_IMAGE, re.I)
IMAGE_GROUP = re.compile(rf"(?:{ARCHIVED_IMAGE}[ \t]*)+", re.I)
NUMBERED_IMAGE = re.compile(rf"{ARCHIVED_IMAGE}\s*\((?P<number>{OBJECT})\)", re.I)
NUMBERED_EQUATION_TABLE = re.compile(
    rf"^<table>\s*(?P<body><tbody>\s*)?<tr>\s*<td>\s*{ARCHIVED_IMAGE}\s*</td>"
    rf"\s*<td>\s*\((?P<number>{OBJECT})\)\s*</td>\s*</tr>\s*(?(body)</tbody>\s*)</table>[^\S\n]*$",
    re.I | re.M,
)
IMAGE_LINE = re.compile(r"(?:<img\b[^>]*>\s*)+", re.I)
IMAGE_OR_TABLE = re.compile(rf"(?P<table></?table\b[^>]*>)|{ARCHIVED_IMAGE}", re.I)
NON_MATH_COMMAND = re.compile(r"\\(?:tag|label|ref|eqref|require|href|url|includegraphics|"
                              r"html\w*|class|cssId|style|def|gdef|edef|xdef|newcommand|renewcommand)\b")
TABLE_MATH_TAG = "<code data-kcsc-latex>"
TABLE_MATH = re.compile(r"<code data-kcsc-latex>([^<>]+)</code>")
TABLE_BOUNDARY = re.compile(r"(</?(?:table|thead|tbody|tfoot|tr|td|th|caption)\b[^>]*>)", re.I)
CELL_PARTS = re.compile(r"<code data-kcsc-latex>[^<>]+</code>|<img\b[^>]*>|<br\s*/?>", re.I)
CELL_PUNCTUATION = str.maketrans({char: f"&#{ord(char)};" for char in "\\`*_[]#|~$!+=.-"})
BARE_LINE_BREAK = re.compile(r"\\\\(?:\s|\[|$)")


def formula_path(archive, filename):
    return archive / "formulas" / f"{filename.split('.', 1)[0]}.json"


def image_markdown_path(path):
    return path.with_suffix(".source.md")


def figure_number(line):
    caption = OBJECT_CAPTION.match(line.strip())
    if caption is not None and caption[1] == "그림":
        return object_number(caption[2])
    return None


def figure_contexts(lines):
    nonblank = [(index, line.strip()) for index, line in enumerate(lines) if line.strip()]
    captions = {position: number for position, (_, line) in enumerate(nonblank) if (number := figure_number(line))}
    # The caption can itself contain an inline symbol image.
    protected = set()
    for position, (index, line) in enumerate(nonblank):
        before, after = captions.get(position - 1), captions.get(position + 1)
        if before or after:
            numbered = NUMBERED_IMAGE.fullmatch(line)
            if IMAGE_LINE.fullmatch(line) or (numbered and object_number(numbered["number"]) in (before, after)):
                protected.add(index)
    return protected


def table_nesting(depth, tag):
    return max(0, depth - 1) if tag.startswith("</") else depth + 1


def transcription(record):
    kind = record.get("kind")
    source = record.get("value")
    if (kind not in ("latex", "text") or not isinstance(source, str) or len(source) > 8000
            or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", source)):
        return None
    value = " ".join(line.strip() for line in source.splitlines()).strip()
    if not value:
        return None
    if kind == "text":
        return kind, value
    if any(ch in value for ch in ("$", "\x60")) or NON_MATH_COMMAND.search(value) or re.search(r"(?<!\\)%", value):
        return None
    depth = 0
    for token in re.findall(r"\\[{}\\]|[{}]", value):
        if token == "{":
            depth += 1
        elif token == "}":
            depth -= 1
            if depth < 0:
                return None
    return (kind, value) if depth == 0 else None


def load_transcription(path):
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None
    if not isinstance(record, dict) or record.get("schema") != 1:
        return None
    return transcription(record)


def inline_math(value):
    return f"$`{value}`$"


def cell_text(text):
    collapsed = re.sub(r"[ \t\r\n\f]+", " ", text)
    return escape(unescape(collapsed), quote=False).translate(CELL_PUNCTUATION)


def table_math_content(body):
    if TABLE_MATH_TAG not in body:
        return body
    parts = []
    cursor = 0
    for token in CELL_PARTS.finditer(body):
        text = body[cursor:token.start()]
        if "<" in text or ">" in text:
            return body
        parts.append(cell_text(text))
        formula = TABLE_MATH.fullmatch(token[0])
        if formula:
            value = unescape(formula[1])
            if BARE_LINE_BREAK.search(value) and r"\begin{" not in value:
                value = r"\begin{gathered}" + value + r"\end{gathered}"
            parts.append(inline_math(value))
        else:
            parts.append(token[0])
        cursor = token.end()
    text = body[cursor:]
    if "<" in text or ">" in text:
        return body
    parts.append(cell_text(text))
    content = "".join(parts).strip(" ")
    # A blank line starts a Markdown paragraph inside the HTML cell.
    return f"\n\n{content}\n\n"


def render_markdown(markdown, transcription_for):
    if not any(transcription_for(match["file"]) for match in IMAGE_OR_TABLE.finditer(markdown) if match["file"]):
        return markdown
    lines = markdown.splitlines(keepends=True)
    figures = figure_contexts(lines)
    equation_tables = {match.start(): match for match in NUMBERED_EQUATION_TABLE.finditer(markdown)}
    table_depth = 0
    rendered = []

    def inline(match):
        nonlocal table_depth
        tag = match["table"]
        if tag:
            table_depth = table_nesting(table_depth, tag)
            return tag
        if keep_image:
            return match[0]
        transcription = transcription_for(match["file"])
        if not transcription:
            return match[0]
        kind, value = transcription
        if kind == "text":
            if table_depth:
                return escape(value, quote=False)
            escaped = md_escape(value).replace("$", "&#36;")
            return re.sub(r"^(\d*)([+.)-])(?=\s)", r"\1\\\2", escaped)
        if table_depth:
            return f"{TABLE_MATH_TAG}{escape(value, quote=False)}</code>"
        # GitHub's inline math with code delimiters preserves TeX underscores and backslashes.
        return inline_math(value)

    offset = 0
    skip_until = 0
    for index, line in enumerate(lines):
        line_start = offset
        offset += len(line)
        if line_start < skip_until:
            continue
        # A shared asset may still be used as a figure in this particular document.
        keep_image = index in figures
        table = equation_tables.get(line_start) if table_depth == 0 else None
        numbered = None
        if not keep_image and table_depth == 0:
            numbered = table or NUMBERED_IMAGE.fullmatch(line.strip())
        if numbered:
            transcription = transcription_for(numbered["file"])
            if transcription and transcription[0] == "latex":
                rendered.append(f"$$\n{transcription[1]} \\tag{{{numbered['number']}}}\n$$")
                if table:
                    skip_until = table.end()
                    if markdown[skip_until:skip_until + 1] == "\n":
                        rendered.append("\n")
                elif line.endswith("\n"):
                    rendered.append("\n")
                continue
        rendered.append(IMAGE_OR_TABLE.sub(inline, line))
    result = "".join(rendered)
    if TABLE_MATH_TAG in result:
        parts = TABLE_BOUNDARY.split(result)
        parts[::2] = map(table_math_content, parts[::2])
        result = "".join(parts).replace(TABLE_MATH_TAG, "<code>")
    return result


def validate_edition_key(edition):
    book, key = edition.split("/")
    if not BOOK_CODE.fullmatch(book) or not REVISION_KEY.fullmatch(key):
        raise ValueError(f"Invalid formula override edition: {edition}")


def load_edition_overrides(archive):
    path = archive / "formulas" / "overrides.json"
    if not path.is_file():
        return {}, {}
    document = json.loads(path.read_text(encoding="utf-8"))
    if document["schema"] != 1:
        raise ValueError(f"Unknown formula override schema: {path}")
    editions = {}
    for edition, records in document["editions"].items():
        validate_edition_key(edition)
        overrides = {}
        for digest, record in records.items():
            result = ("omit", "") if record.get("kind") == "omit" else transcription(record)
            count = record.get("expected_occurrences", 1)
            if not re.fullmatch(r"[0-9a-f]{64}", digest) or not result or type(count) is not int or count < 1:
                raise ValueError(f"Invalid formula override in {edition}: {digest}")
            overrides[digest] = (result, count)
        editions[edition] = overrides
    image_editions = {}
    for edition, groups in document.get("image_groups", {}).items():
        validate_edition_key(edition)
        replacements = {}
        for group in groups:
            images = tuple(group["originals"])
            asset = group["asset"]
            width = group["width"]
            alt = group["alt"]
            note = group.get("note", "")
            if (not images or images in replacements or not all(NAME.fullmatch(image) for image in images)
                    or type(width) is not int or width < 1 or not isinstance(alt, str) or not alt.strip()
                    or not isinstance(note, str) or "\n" in note):
                raise ValueError(f"Invalid image group override in {edition}")
            verified_media(archive / "assets" / asset, asset)
            image = f'<img src="{REVISION_ASSET_PREFIX}{asset}" width="{width}" alt="{escape(alt, quote=True)}">'
            replacements[images] = (image, note)
        image_editions[edition] = replacements
    return editions, image_editions


def render_image_groups(source, replacements, edition):
    if not replacements:
        return source
    seen = Counter()

    def replace(match):
        originals = tuple(image["file"] for image in SOURCE_IMAGE.finditer(match[0]))
        correction = replacements.get(originals)
        if not correction:
            return match[0]
        seen[originals] += 1
        image, note = correction
        if note:
            start = source.rfind("\n", 0, match.start()) + 1
            end = source.find("\n", match.end())
            tail = source[match.end():end if end != -1 else len(source)]
            if source[start:match.start()].strip() or tail.strip():
                raise ValueError(f"An image note requires a standalone image group in {edition}")
            image += "\n\n" + md_escape(note).replace("$", "&#36;")
        trailing = match[0][len(match[0].rstrip(" \t")):]
        return image + trailing

    result = IMAGE_GROUP.sub(replace, source)
    if any(seen[group] != 1 for group in replacements):
        raise ValueError(f"Image group override must match exactly once in {edition}")
    return result


def render_book(index_path, records, edition_overrides, image_overrides):
    directory = index_path.parent
    data = json.loads(index_path.read_text(encoding="utf-8"))
    changes = {}
    editions = 0
    for entry in data["revisions"]:
        key = entry["key"]
        if not REVISION_KEY.fullmatch(key):
            raise ValueError(f"Invalid archived revision key: {directory.name}")
        edition = f"{directory.name}/{key}"
        overrides = edition_overrides.get(edition, {})
        image_groups = image_overrides.get(edition, {})

        def transcription_for(filename):
            digest = filename.split(".", 1)[0]
            if digest in overrides:
                return overrides[digest][0]
            return records.get(digest)

        path = directory / "revisions" / f"{key}.md"
        source_path = image_markdown_path(path)
        source_digest = entry.get("image_markdown_sha256")
        has_source = source_path.is_file()
        if (not overrides and not image_groups and not source_digest and not has_source and "media" in entry
                and not any(map(transcription_for, entry["media"]))):
            continue
        current = path.read_text(encoding="utf-8")
        if source_digest or has_source:
            source = source_path.read_text(encoding="utf-8")
            # An interrupted first render can leave a backup before the index is updated.
            if sha(source) != (source_digest or entry["markdown_sha256"]):
                raise ValueError(f"Original image Markdown checksum mismatch: {path.name}")
        else:
            source = current

        display_source = render_image_groups(source, image_groups, edition)
        if overrides:
            assets = Counter(match["file"].split(".", 1)[0]
                             for match in IMAGE_OR_TABLE.finditer(display_source) if match["file"])
            if any(assets[digest] != count for digest, (_, count) in overrides.items()):
                raise ValueError(f"Formula override occurrence count mismatch in {directory.name}/{key}")
            omitted = {digest for digest, ((kind, _), _) in overrides.items() if kind == "omit"}
            if omitted:
                display_source = IMAGE_OR_TABLE.sub(
                    lambda match: "" if match["file"] and match["file"].split(".", 1)[0] in omitted else match[0],
                    display_source,
                )

        rendered = render_markdown(display_source, transcription_for)
        rendered_digest = sha(rendered)
        if sha(current) != entry["markdown_sha256"] and (not has_source or current != rendered):
            raise ValueError(f"Archived Markdown checksum mismatch: {path.name}")
        if rendered_digest == entry["markdown_sha256"]:
            continue

        if not source_digest:
            entry["image_markdown_sha256"] = sha(source)
            if not has_source:
                changes[source_path] = source
        changes[path] = rendered
        if key == data["latest_key"]:
            latest = directory / "latest.md"
            latest_body = latest_document(rendered)
            actual_latest = latest.read_text(encoding="utf-8")
            expected_latest = entry.get("latest_markdown_sha256", entry["markdown_sha256"])
            if sha(actual_latest) != expected_latest and (not has_source or actual_latest != latest_body):
                raise ValueError(f"Latest Markdown checksum mismatch: {directory.name}")
            changes[latest] = latest_body
            entry["latest_markdown_sha256"] = sha(latest_body)
        entry["markdown_sha256"] = rendered_digest
        editions += 1
    if changes:
        changes[index_path] = json_text(data)
    return changes, editions


def render_archive(archive, books=()):
    records = {path.stem: result for path in (archive / "formulas").glob("*.json")
               if (result := load_transcription(path))}

    edition_overrides, image_overrides = load_edition_overrides(archive)
    changes = {}
    editions = 0
    for prefix in ("KDS", "KCS"):
        for index in sorted((archive / prefix).glob("*/index.json")):
            book = index.parent.name
            if not BOOK_CODE.fullmatch(book) or (books and book not in books):
                continue
            book_changes, count = render_book(index, records, edition_overrides, image_overrides)
            changes.update(book_changes)
            editions += count
    return {"rendered_editions": editions, "rendered_files": publish_files(changes)}
