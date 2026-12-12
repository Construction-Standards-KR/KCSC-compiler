"""Reviewed repairs, Markdown projection, and checks against ruleunit extraction."""

from dataclasses import dataclass, replace
from html import escape
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from bs4 import BeautifulSoup, NavigableString
import pandas as pd

from ruleunit_lib.code_utils import notebook_code, starts_with_section_reference
from ruleunit_lib.extraction import SECTION_CODE_COLUMN, mark_section_occurrences, standard_code
from ruleunit_lib.optional_ruleunits import collect_optional_ruleunits
from ruleunit_lib.preprocessing import (
    drop_blank_rows, drop_lines, fill_blank, normalize_alpha_headings,
    seperate_document, split_appendix_sections, trim_repeated_navigation_toc,
)
from content_markup import extract_item_marker, normalize_extracted_text, prefix_item_marker, table_parse


APPENDIX = re.compile(r"^(?:\(\s*)?\ubd80\ub85d(?:\s*[A-Z0-9]+)?(?:\s*\)|\s|$)")
NUMBER = r"(?:[A-Z]\.)?[0-9]+(?:\.[0-9]+)*"
JOINED = re.compile(rf"^({NUMBER})\.?(?=[\uac00-\ud7a3])")
HEADING = re.compile(rf"^({NUMBER})\.?[ \t]+(\S.*)$")
TABLE_TAGS = {"table", "thead", "tbody", "tfoot", "tr", "th", "td", "caption", "br"}


@dataclass(frozen=True)
class Block:
    id: str | None
    part: int
    depth: int
    is_title: bool
    tag: str
    text: str
    html: str


def inline(node):
    if isinstance(node, NavigableString):
        return str(node)
    if node.name in {"svg", "canvas", "script", "style", "input"}:
        return ""
    if node.name == "a" and node.get("data-doccode"):
        return "<" + node["data-doccode"].strip() + ">"
    if node.name == "img":
        if node.get("src"):
            return str(node)
        return "<" + node["data-script"] + ">" if node.get("data-script") else str(node)
    if node.name == "key" and node.get("data-doccode"):
        values = [node["data-doccode"], node.get("data-docpart", "")]
        return "<key " + " ".join(value for value in values if value) + ">"
    if node.name == "br":
        return "\n"
    return "".join(inline(child) for child in node.children)


def parse_blocks(raw):
    blocks = []
    for item in raw:
        depth = int(item["depth"])
        if not 1 <= depth <= 64 or item["title"] not in {"true", "false"}:
            raise ValueError(f"Invalid viewer metadata near {item['id']!r}")
        node = BeautifulSoup(item["html"], "html.parser").find()
        if node is None:
            raise ValueError(f"Missing element near {item['id']!r}")
        tag = item["tag"]
        if tag == "table":
            content = table_parse(node)
        else:
            content = normalize_extracted_text(inline(node))
            marker = next((m for raw_marker in item["markers"] if (m := extract_item_marker(raw_marker))), "")
            if marker and tag == "p":
                content = prefix_item_marker(content, marker)
        if content or tag in {"table", "unsupported"}:
            blocks.append(Block(item["id"], item["part"], depth, item["title"] == "true",
                                tag, content, item["html"]))
    if not blocks or not any(b.is_title and b.text and b.tag == "p" for b in blocks):
        raise ValueError("Captured blocks have no usable headings")
    return blocks


def apply_repairs(blocks, rules, audit):
    fixed = blocks.copy()
    for rule in rules.get("repairs", []):
        matches = [i for i, b in enumerate(fixed)
                   if b.tag == "p" and b.depth == rule["depth"] and b.text == rule["before"]
                   and ("block_id" not in rule or rule["block_id"] == b.id)
                   and ("before_is_title" not in rule or rule["before_is_title"] == b.is_title)]
        if len(matches) != rule.get("expected_matches", 1):
            raise ValueError(f"Repair anchor matched {len(matches)} blocks: {rule['before']!r}")
        for i in matches:
            b = fixed[i]
            changed = replace(b, text=rule["after"], is_title=rule.get("after_is_title", b.is_title))
            fixed[i] = changed
            audit.append({"kind": "reviewed_repair", "block_id": b.id, "depth": b.depth,
                          "part": b.part, "before": b.text, "after": changed.text,
                          "title_before": b.is_title, "title_after": changed.is_title,
                          "reason": rules["reason"]})
    return fixed


def as_depth_frame(blocks):
    names = [f"Depth {i}" for i in range(1, max(b.depth for b in blocks) + 1)]
    return pd.DataFrame([{names[b.depth - 1]: b.text} for b in blocks], columns=names)


def last_heading_shape(block):
    match = HEADING.fullmatch(block.text) or JOINED.match(block.text)
    if match is None or starts_with_section_reference(block.text):
        return None
    return match[1].split(".")


def review_candidates(blocks):
    candidates = []
    previous_title = {}
    for b in blocks:
        kind = None
        numbers = last_heading_shape(b)
        previous = previous_title.get(b.depth)
        if b.tag == "unsupported":
            kind = "unsupported_viewer_element"
        elif b.is_title and b.part == 1 and JOINED.match(b.text):
            kind = "joined_heading"
        elif (not b.is_title and numbers and previous and len(numbers) > 1
              and numbers[:-1] == previous[:-1]
              and numbers[-1].isdigit() and previous[-1].isdigit()
              and int(numbers[-1]) == int(previous[-1]) + 1
              and len(b.text) <= 55 and not re.search(r"[.!?;:]$", b.text)):
            kind = "possible_unflagged_sibling"
        if kind:
            candidates.append({"kind": kind, "block_id": b.id, "part": b.part,
                               "depth": b.depth, "text": b.text[:140]})
        if b.is_title and b.part == 1:
            previous_title = {d: value for d, value in previous_title.items() if d < b.depth}
            if numbers:
                previous_title[b.depth] = numbers
    return candidates


def prepare(blocks, rules, audit):
    fixed = apply_repairs(blocks, rules, audit)
    kept_rows = len(trim_repeated_navigation_toc(as_depth_frame(fixed)))
    if kept_rows < len(fixed):
        audit.append({"kind": "navigation_suffix_removed", "rows": len(fixed) - kept_rows})
        fixed = fixed[:kept_rows]
    accepted = {(e["kind"], e["block_id"], e["text"]): e["reason"]
                for e in rules.get("accepted_warnings", [])}
    blocking = []
    for warning in review_candidates(fixed):
        key = (warning["kind"], warning["block_id"], warning["text"])
        if key in accepted:
            warning["accepted_reason"] = accepted[key]
        else:
            blocking.append(warning)
        audit.append(warning)
    if blocking:
        raise ValueError(f"{len(blocking)} unreviewed source structure warning(s)")
    return fixed


def extract_ruleunits(revision, blocks, work, audit, required_codes):
    repairs = []
    frames = []
    extracted = []
    section_order = []
    with TemporaryDirectory(dir=work) as scratch:
        directory = Path(scratch)
        seperate_document(revision.code, drop_blank_rows(as_depth_frame(blocks)), directory)
        main = directory / f"{revision.code}.parquet"
        appendix = directory / f"(\ubd80\ub85d){main.name}"
        frames.append((revision.code, normalize_alpha_headings(pd.read_parquet(main))))
        if appendix.exists():
            for number, df in split_appendix_sections(pd.read_parquet(appendix)):
                label = f"(\ubd80\ub85d{number or ''}){revision.code}"
                frames.append((label, df))
        for label, frame in frames:
            marked = mark_section_occurrences(frame, label)
            section_order.extend(notebook_code(f"{label}_{value}")
                                 for value in marked[SECTION_CODE_COLUMN].dropna().unique())
            filled = fill_blank(frame, repair_missing_headings=False, heading_repair_log=repairs,
                                source_file=label + ".parquet")
            extracted.append(standard_code(drop_lines(filled, source_file=label + ".parquet"), label))
        ruleunits = pd.concat(extracted, ignore_index=True)
        optional = collect_optional_ruleunits(directory, ruleunits, repair_missing_headings=False)
    canonical = ruleunits["code"].dropna().map(notebook_code)
    prefix = revision.code.replace(" ", "") + "_"
    if not any(c.startswith(prefix) and len(c) > len(prefix) for c in canonical):
        raise ValueError("Existing ruleunit pipeline found no usable section codes")
    if not all(c.startswith(prefix) and len(c) > len(prefix) for c in canonical):
        raise ValueError("Ruleunit pipeline emitted an empty or foreign code")
    duplicates = canonical[canonical.duplicated()].tolist()
    if duplicates:
        raise ValueError(f"Duplicate canonical codes after extraction: {duplicates[:8]}")
    missing = set(required_codes) - set(canonical)
    if missing:
        raise ValueError(f"Reviewed codes still missing: {sorted(missing)}")
    ruleunits.to_parquet(work / "ruleunits.parquet", index=False)
    optional.to_parquet(work / "optional_sections.parquet", index=False)
    (work / "section_order.json").write_text(json.dumps(list(dict.fromkeys(section_order))), encoding="utf-8")
    audit.append({"kind": "ruleunit_check", "rows": len(ruleunits), "codes": len(canonical),
                  "uncoded_rows": int(ruleunits["code"].isna().sum()), "partitions": [label for label, _ in frames]})
    return sorted(canonical)


def md_escape(text):
    escaped = re.sub(r"([\\\x60*_[\]#|])", r"\\\1", escape(text, quote=False))
    return re.sub(r"~{2,}", lambda match: r"\~" * len(match[0]), escaped)


def image_note(node):
    formula = node.get("data-script")
    if formula:
        return "[formula: " + formula + "]"
    alt = node.get("alt", "").strip()
    return "[image" + (": " + alt if alt else "") + "]"


def safe_table(node, media=None):
    if isinstance(node, NavigableString):
        return escape(str(node), quote=False)
    if node.name == "img":
        return media.render(node) if media is not None else escape(image_note(node), quote=False)
    if node.name in {"script", "style", "svg", "canvas"}:
        return ""
    body = "".join(safe_table(child, media) for child in node.children)
    if node.name not in TABLE_TAGS:
        return body
    if node.name == "br":
        return "<br>"
    span = "".join(f' {attr}="{node[attr]}"' for attr in ("colspan", "rowspan")
                   if node.name in {"td", "th"} and re.fullmatch(r"[1-9][0-9]{0,2}", str(node.get(attr, ""))))
    return f"<{node.name}{span}>{body}</{node.name}>"


def as_markdown(revision, blocks, raw_hash, media=None):
    metadata = revision.metadata() | {"captured_blocks_sha256": raw_hash}
    frontmatter = "\n".join(f"{key}: {json.dumps(value, ensure_ascii=False)}" for key, value in metadata.items())
    paragraphs = ["---\n" + frontmatter + "\n---", f"# {revision.code} {md_escape(revision.name)}"]
    for block in blocks:
        if block.tag == "table":
            paragraphs.append(safe_table(BeautifulSoup(block.html, "html.parser").table, media))
            continue
        fragments = re.split(r"(<img\b[^>]*>)", block.text, flags=re.IGNORECASE)
        text = "".join(
            (media.render(node) if media is not None else md_escape(image_note(node)))
            if i % 2 and (node := BeautifulSoup(part, "html.parser").img) else md_escape(part)
            for i, part in enumerate(fragments)
        )
        if block.is_title and block.part == 1:
            heading = "#" * (2 if APPENDIX.match(block.text) else min(6, block.depth + 1))
            paragraphs.append(f"{heading} {text.replace(chr(10), ' ')}")
        else:
            text = re.sub(r"(?m)^(\s*[0-9]+)([.)])(?=\s)", r"\1\\\2", text)
            text = re.sub(r"(?m)^(\s*)([-+])(?=\s)", r"\1\\\2", text)
            paragraphs.append(text)
    return "\n".join(line.rstrip() for line in "\n\n".join(paragraphs).splitlines()).rstrip() + "\n"
