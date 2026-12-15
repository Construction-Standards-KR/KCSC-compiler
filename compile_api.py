"""Offline KCSC compiler: authenticated API snapshots in, versioned Markdown out."""

import argparse
from collections import Counter
from copy import copy
from html.parser import HTMLParser
from itertools import groupby
import json
from pathlib import Path
import re

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

from archive_core import (
    archive_derived_text, atomic_write, build_revision, json_text, plan_derived_outputs, plan_document,
    revision_sources, sha, stage_revision_media, verified_archive,
)
from content_markup import extract_item_marker, normalize_extracted_text
from derived import build_keywords
from formula_ocr import source_formula_changes
from media_archive import MediaArchive
from normalize import extract_ruleunits, parse_blocks, prepare
from ruleunit_lib.code_utils import starts_with_section_reference
from source_model import KEYWORD_EXTRACTOR, Revision


SECTION_LABEL = re.compile(r"(?:\d+(?:\.\d+)*\.?|[A-Z]\.(?:\d+(?:\.\d+)*\.?)?)")
APPENDIX_LABEL = re.compile(r"^\(?\ubd80\ub85d(?:\s*[A-Z0-9]+)?(?:[.)\s]|$)")
PRINTED_LABEL = re.compile(
    r"^\s*(?P<number>[A-Z]\.(?:\d+(?:\.\d+)*)?|\d+(?:\.\d+)*)(?:\.)?(?![.\d])"
)
TITLE_HTML = re.compile(r"</?(?:p|span|b|font|strong|em|sub|sup|img|br)\b", re.I)
TITLE_PLACEHOLDER = re.compile(r"<\s*(?:\uadf8\ub9bc|\uc2dd|\ud45c)\s*>")
DISPLAY_WRAPPER = re.compile(r"^<={1,5}\s*(.*?)\s*=+>$")
FORM_TITLE = re.compile(
    r"^[\[(]?\s*(?:\ubcc4\uc9c0|\ubcc4\ud45c)\s*(?:\uc81c\s*)?"
    r"\d+(?:[-\u2010-\u2015][\d\u2460-\u2473\u2776-\u2793]+)*"
    r"(?:\s*\ud638)?(?:\s*\uc11c\uc2dd)?"
    r"(?:\s*:\s*[AB]\d+\s*[\ud6a1\uc885])?\s*[\])]?$"
)
BODY_LABEL = "\ubcf8\ubb38"
SHORT_SECTION_TITLES = {"\ucc38\uc870", "\ucc38\uace0", "\uc758\uc758"}
TABLE_START = re.compile(r"<table\b", re.I)
TABLE_GRID = re.compile(r"<(tr|td|th)(?=[\s>])", re.I)
SHORT_BODY = re.compile(r"[A-Za-z\uac00-\ud7a3]{1,8}")
DETAILED_CITATION = re.compile(r"^\s*\(\d+\)\s*[\u2460-\u2473]\s*\uc758(?=\s)")
SNAPSHOT_FILE = re.compile(r"K(?:DS|CS)\d{6}-\d{4}-\d{2}-\d{2}-\d+\.json")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class MediaCount(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = Counter()
        self.grid = Counter()

    def handle_starttag(self, tag, attrs):
        if tag in {"img", "table"}:
            self.tags[tag] += 1
        if tag in {"tr", "td", "th"}:
            self.grid[tag] += 1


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
    if not root_text:
        return elements
    return wrap_free_text(document)


def wrap_free_text(document):
    """Keep out-of-paragraph text in HTML5 DOM order without moving table cells."""
    elements, buffered = [], []
    containers = {"body", "div", "section", "article", "header", "footer"}
    inline_tags = {"a", "b", "br", "em", "font", "i", "s", "small", "span", "strong", "sub", "sup", "u"}

    def flush():
        if any(normalize_extracted_text(node if isinstance(node, NavigableString) else node.get_text())
               for node in buffered):
            paragraph = document.new_tag("p")
            for node in buffered:
                paragraph.append(copy(node))
            elements.append(paragraph)
        buffered.clear()

    def walk(node):
        if isinstance(node, Comment):
            return
        if isinstance(node, NavigableString):
            buffered.append(node)
        elif node.name in {"script", "style"}:
            return
        elif node.name in {"p", "table", "img"}:
            flush()
            elements.append(node)
        elif node.name in containers:
            flush()
            for child in node.children:
                walk(child)
            flush()
        elif node.name in inline_tags and not node.find(("p", "table", "img")):
            buffered.append(node)
        elif not node.get_text(strip=True) and not node.find(("img", "table")):
            return
        else:
            raise ValueError(f"Cannot safely wrap text inside HTML element: {node.name}")

    walk(document.body)
    before = document.body.get_text()
    after = "".join(node.get_text() for node in elements)
    if not same_heading(before, after):
        raise ValueError("Wrapping API text changed the visible text")
    return elements


def same_heading(left, right):
    return re.sub(r"\s+", "", left) == re.sub(r"\s+", "", right)


def heading_parts(text):
    match = PRINTED_LABEL.match(text)
    return (match["number"].rstrip("."), text[match.end():].strip()) if match else ("", text.strip())


def plain_title(value):
    value = TITLE_PLACEHOLDER.sub("", normalize_extracted_text(value))
    if TITLE_HTML.search(value):
        value = BeautifulSoup(value, "html.parser").get_text(" ")
    return normalize_extracted_text(value)


def normalized_heading(label, title, text, *, leading_formula=False):
    """Only accept heading words attested by both the API and the printed paragraph."""
    if not SECTION_LABEL.fullmatch(label):
        return None
    text = normalize_extracted_text(text)
    wrapped = DISPLAY_WRAPPER.fullmatch(text)
    printed = wrapped[1] if wrapped else text
    number, words = heading_parts(printed)
    title_number, title_words = heading_parts(plain_title(title))
    if wrapped:
        words = words.lstrip("= ")
    if (not words or (starts_with_section_reference(printed) and not leading_formula)
            or number != label.rstrip(".") or (title_number and title_number != number)
            or not same_heading(words, title_words)):
        return None
    if wrapped:
        token = PRINTED_LABEL.match(printed)
        return f"{printed[:token.end()].strip()} {words}", "matching section inside display wrapper"
    return printed, "matching printed section number and visible title"


def begins_with_numbered_image(node, label):
    prefix = []
    for item in node.descendants:
        if isinstance(item, Tag) and item.name == "img":
            number, words = heading_parts(normalize_extracted_text("".join(prefix)))
            return number == label.rstrip(".") and not words and item.get("src", "").startswith("data:image/")
        if isinstance(item, NavigableString) and not isinstance(item, Comment):
            prefix.append(str(item))
    return False


def sibling_follows(previous, current):
    if not previous:
        return False
    first, second = previous.split("."), current.split(".")
    return (first[:-1] == second[:-1] and len(first) == len(second)
            and first[-1].isdigit() and second[-1].isdigit() and int(second[-1]) == int(first[-1]) + 1)


def corroborated_short_title(label, title, text, level, following):
    number, words = heading_parts(text)
    if not (following and SECTION_LABEL.fullmatch(label) and number == label.rstrip(".")):
        return False
    marker = normalize_extracted_text(following.get("label"))
    return (
        re.sub(r"\s+", "", words) in SHORT_SECTION_TITLES
        and same_heading(text, plain_title(title))
        and following.get("level") == level + 1
        and (marker == BODY_LABEL or bool(extract_item_marker(marker)))
        and same_heading(plain_title(following.get("title")), plain_title(title))
    )


def truncated_formula_title(node, label, title, prior, level, following):
    """A clipped image title needs the adjacent section and direct item's metadata."""
    if node.name != "p" or not following or not SECTION_LABEL.fullmatch(label):
        return False
    text = normalize_extracted_text(node.get_text())
    number, words = heading_parts(text)
    title_number, suffix = heading_parts(plain_title(title))
    return (
        number == label.rstrip(".") and not title_number and len(text) <= 140
        and len(re.sub(r"\s+", "", suffix)) >= 4
        and re.sub(r"\s+", "", words).endswith(re.sub(r"\s+", "", suffix))
        and any(img.get("src", "").startswith("data:image/") for img in node.select("img"))
        and TITLE_PLACEHOLDER.search(title) is not None
        and not extract_item_marker(words) and not starts_with_section_reference(text)
        and sibling_follows(prior, number)
        and following.get("level") == level + 1 and extract_item_marker(following.get("label"))
        and same_heading(normalize_extracted_text(following.get("title")), title)
    )


def join_heading_separator(node):
    """Add one space after an attested section number without replacing inline media."""
    text = node.get_text()
    match = PRINTED_LABEL.match(text)
    if match is None or match.end() == len(text) or text[match.end()].isspace():
        return
    offset = match.end()
    for part in node.find_all(string=True):
        if isinstance(part, Comment):
            continue
        if offset <= len(part):
            part.replace_with(part[:offset] + " " + part[offset:])
            return
        offset -= len(part)


def ordered_groups(groups):
    sorts = [group.get("sort") for group in groups]
    if not sorts or any(type(sort) is not int or sort <= 0 for sort in sorts):
        raise ValueError("API block order is missing or invalid")
    ordered = sorted(groups, key=lambda group: group["sort"])
    if len(set(sorts)) == len(sorts):
        return [(f"api:{group['sort']}", group) for group in ordered], []
    # Ties are only repairable if a uniquely attested heading owns the tied child block.
    squashed = []
    repairs = []
    for order, items in groupby(ordered, key=lambda group: group["sort"]):
        tied = list(items)
        if len(tied) == 1:
            squashed.append((f"api:{order}", tied[0]))
            continue
        headings = [group for group in tied if SECTION_LABEL.fullmatch(normalize_extracted_text(group.get("label")))]
        if len(tied) == 2 and len(headings) == 1:
            parent = headings[0]
            child = next(group for group in tied if group is not parent)
            marker = normalize_extracted_text(child.get("label"))
            nodes = block_parts(parent["contents"])
            if (type(parent.get("level")) is int and child.get("level") == parent["level"] + 1
                    and (marker == BODY_LABEL or extract_item_marker(marker))
                    and same_heading(plain_title(parent["title"]), plain_title(child["title"]))
                    and len(nodes) == 1 and nodes[0].name == "p"
                    and normalized_heading(parent["label"].strip(), parent["title"], nodes[0].get_text())):
                squashed.extend(((f"api:{order}", parent), (f"api:{order}:2", child)))
                repairs.append({"sort": order, "evidence": "resolved shared sort by heading and direct child"})
                continue
        raise ValueError(f"API sort {order}: block order is ambiguous")
    return squashed, repairs


def table_interstitials(groups):
    """Drop only audited broken NBSP pairs; do not guess how loose words join."""
    remaining, repairs = [], []
    i = 0
    table_scope = None
    while i < len(groups):
        block_id, group = groups[i]
        raw = group.get("contents")
        scope = group.get("level"), normalize_extracted_text(group.get("title"))
        if table_scope == scope and group.get("label") == BODY_LABEL and i + 1 < len(groups):
            successor = groups[i + 1][1]
            same_scope = successor.get("level") == scope[0] and normalize_extracted_text(successor.get("title")) == scope[1]
            if (same_scope and successor.get("label") == BODY_LABEL and successor["sort"] == group["sort"] + 1
                    and normalize_extracted_text(raw) == "nb"
                    and normalize_extracted_text(successor.get("contents")) == "p;"):
                repairs.append({"sort": group["sort"], "before": ["nb", "p;"],
                                "evidence": "discarded split nonbreaking-space artifact immediately after a table"})
                i += 2
                continue
            end = i
            while end < len(groups):
                following = groups[end][1]
                if not (following.get("label") == BODY_LABEL and following.get("level") == scope[0]
                        and normalize_extracted_text(following.get("title")) == scope[1]
                        and following["sort"] == group["sort"] + end - i
                        and SHORT_BODY.fullmatch(normalize_extracted_text(following.get("contents")))):
                    break
                end += 1
            if end - i >= 3:
                last_sort = groups[end - 1][1]["sort"]
                raise ValueError(f"API sort {group['sort']}-{last_sort} ({scope[1]}): "
                                 "fragmented text after a table; intact source required")
        table_scope = scope if isinstance(raw, str) and TABLE_START.search(raw) else None
        remaining.append((block_id, group))
        i += 1
    return remaining, repairs


def recover_initial_depth(group, following, elements):
    """Recognize the root chapter only when the next numbered child corroborates it."""
    if not following or group.get("sort") != 1 or group.get("level") != 0 or group.get("label") != BODY_LABEL:
        return None
    if len(elements) != 1 or elements[0].name != "p" or elements[0].select_one("img"):
        return None
    text = normalize_extracted_text(elements[0].get_text())
    number, words = heading_parts(text)
    next_label = normalize_extracted_text(following.get("label"))
    if (number.isascii() and number.isdigit() and words and same_heading(text, plain_title(group["title"]))
            and following.get("level") == 2 and re.fullmatch(re.escape(number) + r"\.\d+\.?", next_label)):
        return number
    return None


def citation_title_matches(title, text, node):
    if same_heading(text, plain_title(title)):
        return True
    expected = TITLE_PLACEHOLDER.sub("<image>", title)
    if not expected.endswith("<image>"):
        return False
    prefix = []
    for item in node.descendants:
        if isinstance(item, Tag) and item.name == "img":
            if not item.get("src", "").startswith("data:image/"):
                return False
            prefix.append("<image>")
            if same_heading("".join(prefix), expected):
                return True
        elif isinstance(item, NavigableString) and not isinstance(item, Comment):
            prefix.append(str(item))
    return False


def citation_body_span(groups, position, level, title, label, elements, prior, confirmed):
    """Repair an earlier clause cited as a heading only inside attested sibling bounds."""
    if not (position and prior and label != prior and (level, label) in confirmed
            and len(elements) == 1 and elements[0].name == "p"):
        return None
    text = normalize_extracted_text(elements[0].get_text(" ", strip=True))
    number, words = heading_parts(text)
    if not (number == label and DETAILED_CITATION.match(words) and starts_with_section_reference(text)
            and citation_title_matches(title, text, elements[0])):
        return None

    previous = groups[position - 1][1]
    previous_level = previous.get("level")
    previous_label = normalize_extracted_text(previous.get("label"))
    if not (type(previous_level) is int and level < previous_level <= 64
            and heading_parts(plain_title(previous.get("title")))[0] == prior):
        return None
    if previous_label == BODY_LABEL:
        depth = previous_level
    elif extract_item_marker(previous_label):
        depth = previous_level + 1
    else:
        return None
    if depth > 64:
        return None

    for end in range(position + 1, len(groups)):
        candidate = groups[end][1]
        next_label = normalize_extracted_text(candidate.get("label"))
        next_title = normalize_extracted_text(candidate.get("title"))
        if (candidate.get("level") == level + 1 and next_label == BODY_LABEL
                and same_heading(next_title, title)):
            continue
        if candidate.get("level") != level or not sibling_follows(prior, next_label.rstrip(".")):
            break
        nodes = block_parts(candidate["contents"])
        if (nodes and nodes[0].name == "p"
                and normalized_heading(next_label, next_title, nodes[0].get_text())):
            return depth, end
        break
    return None


def api_blocks(snapshot, revision):
    document = snapshot["api"]
    compact = revision.code.replace(" ", "")
    if (document["no"], document["codeType"], str(document["code"])) != (revision.source_id, compact[:3], compact[3:]):
        raise ValueError("The snapshot body and revision identify different books or editions")
    groups, repairs = ordered_groups(document["list"])
    groups, repairs_after_tables = table_interstitials(groups)
    repairs.extend(repairs_after_tables)
    blocks = []
    image_count, table_count = 0, 0
    appendix_depth = None
    form = None
    prior_headings = {}
    confirmed_headings = set()
    continuation_depths = {}
    for position, (block_id, group) in enumerate(groups):
        raw = group.get("contents")
        if not isinstance(raw, str):
            raise ValueError("API block contents are not HTML")
        level, order = group["level"], group["sort"]
        label = normalize_extracted_text(group.get("label"))
        title = normalize_extracted_text(group.get("title"))
        elements = block_parts(raw)
        following = groups[position + 1][1] if position + 1 < len(groups) else None
        if type(level) is not int or not 1 <= level <= 64:
            recovered = recover_initial_depth(group, following, elements) if position == 0 else None
            if recovered is None:
                raise ValueError(f"API sort {order}: block depth is outside the supported range")
            level, label = 1, recovered
            repairs.append({"sort": order, "evidence": "numbered root confirmed by the following direct child"})
        if position in continuation_depths:
            level = continuation_depths.pop(position)
        elif SECTION_LABEL.fullmatch(label) and appendix_depth is None:
            prior = prior_headings.get(level)
            span = citation_body_span(groups, position, level, title, label.rstrip("."), elements,
                                      prior, confirmed_headings)
            if span is not None:
                depth, end = span
                continuation_depths.update(dict.fromkeys(range(position + 1, end), depth))
                repairs.append({"sort": order, "last_sort": groups[end - 1][1]["sort"], "section": prior,
                                "before_depth": level, "after_depth": depth,
                                "evidence": "citation and continuation kept in body between verified sibling sections"})
                level, label = depth, BODY_LABEL
        if form is not None and level <= form[0]:
            form = None
        expected = MediaCount()
        expected.feed(raw)
        found = Counter(tag for node in elements for tag in ("img", "table")
                        for _ in range((node.name == tag) + len(node.find_all(tag))))
        if found != expected.tags:
            raise ValueError(f"API sort {order}: HTML parser did not preserve every image and table")
        if expected.grid != Counter(cell.name for node in elements for cell in node.select("tr, td, th")):
            raise ValueError(f"API sort {order}: HTML parser changed table row or cell counts")
        seen_title = False
        for part, node in enumerate(elements, start=1):
            text = normalize_extracted_text(node.get_text(" ", strip=True))
            appendix_start = APPENDIX_LABEL.match(label) and same_heading(text, title)
            printed, words = heading_parts(text)
            form_start = appendix_depth is not None and level > appendix_depth and FORM_TITLE.fullmatch(text) and same_heading(text, title)
            contextual_label = (appendix_depth is not None and level > appendix_depth
                                and (APPENDIX_LABEL.match(re.sub(r"\s+", "", title))
                                     or (form is not None and same_heading(title, form[1]))))
            appendix_section = (
                contextual_label and SECTION_LABEL.fullmatch(label) and printed == label.rstrip(".")
                and words and not starts_with_section_reference(text)
            )
            leading_formula = node.name == "p" and bool(TITLE_PLACEHOLDER.search(title)) and begins_with_numbered_image(node, label)
            corroboration = normalized_heading(label, title, node.get_text(), leading_formula=leading_formula) if node.name == "p" else None
            exact = (
                SECTION_LABEL.fullmatch(label) and printed == label.rstrip(".")
                and title and same_heading(text, title) and (not starts_with_section_reference(text) or leading_formula)
            )
            clipped_title = (
                not seen_title and not (exact or corroboration)
                and truncated_formula_title(node, label, title, prior_headings.get(level), level, following)
            )
            short_title = node.name == "p" and corroborated_short_title(label, title, text, level, following)
            is_title = node.name == "p" and not seen_title and bool(
                exact or corroboration or appendix_start or form_start or appendix_section or clipped_title or short_title
            )
            if is_title:
                seen_title = True
                prior_headings = {depth: value for depth, value in prior_headings.items() if depth < level}
                if printed and SECTION_LABEL.fullmatch(label):
                    prior_headings[level] = label.rstrip(".")
                    if appendix_depth is None:
                        confirmed_headings.add((level, label.rstrip(".")))
                heading, evidence = text, "API label and title"
                if appendix_start:
                    appendix_depth = level
                    form = None
                    heading = re.sub(r"\ubd80\s+\ub85d", "\ubd80\ub85d", title, count=1)
                elif form_start:
                    form = (level, title)
                elif corroboration:
                    heading, evidence = corroboration
                elif exact and printed == label.rstrip("."):
                    heading = title
                elif appendix_section:
                    evidence = "section number inside an explicitly identified appendix or form"
                elif clipped_title:
                    evidence = "clipped formula title confirmed by adjacent section and direct item"
                elif short_title:
                    evidence = "short section title confirmed by direct body block"
                if not appendix_start and appendix_depth is not None and level <= appendix_depth:
                    appendix_depth = None
                    form = None
                before = normalize_extracted_text(node.get_text())
                if (heading != before and len(node.contents) == 1 and isinstance(node.contents[0], NavigableString)
                        and (exact or appendix_start or evidence == "matching section inside display wrapper")):
                    node.string.replace_with(heading)
                if SECTION_LABEL.fullmatch(label):
                    join_heading_separator(node)
                after = normalize_extracted_text(node.get_text())
                if after != before or (not exact and not appendix_start and not form_start):
                    repairs.append({"sort": order, "before": before, "after": after, "evidence": evidence})
            marker = extract_item_marker(label) if part == 1 and not is_title else ""
            images = [node] if node.name == "img" else node.select("img")
            image_count += sum(bool(image.get("src")) or not image.get("data-script") for image in images)
            table_count += (node.name == "table") + len(node.select("table"))
            blocks.append({"id": block_id, "part": part, "depth": str(level),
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
    media = MediaArchive(location / "assets")
    entry, markdown = build_revision(rev, previous, {}, location, blocks, media=media)
    atomic_write(location / "api_repairs.json", json_text(repairs))
    image_refs = re.findall(r'<img src="\.\./\.\./\.\./assets/([a-f0-9]{64}\.[a-z]+)"', markdown)
    if (len(image_refs), len(re.findall(r"<table(?:\s|>)", markdown))) != (image_count, table_count):
        raise ValueError("Emitted Markdown and API body disagree on image or table count")
    grid = Counter(cell.lower() for block in blocks if block["tag"] == "table" for cell in TABLE_GRID.findall(block["html"]))
    if grid != Counter(cell.lower() for cell in TABLE_GRID.findall(markdown)):
        raise ValueError("Emitted Markdown changed table row or cell counts")
    entry.update(
        acquisition="KCSC OpenAPI CodeViewer",
        api_body_sha256=sha(json_text(snapshot["api"])),
        api_updated_at=snapshot["listing"].get("api_updated_at"),
        media_occurrences=image_count, table_count=table_count,
    )
    if repairs:
        entry["normalization"] = dict(Counter(repair["evidence"] for repair in repairs))
    changes = plan_document(folder, [rev], lambda r, p: (entry, markdown), allow_missing_metadata=True)
    stage_revision_media(changes, entry, location, output)
    changes.update(source_formula_changes(output, media.formulas))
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
