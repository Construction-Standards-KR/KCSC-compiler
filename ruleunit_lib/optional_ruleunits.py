"""Opt-in creation of heading-only and explicitly empty RuleUnits."""

import re
from datetime import date
from pathlib import Path

import nbformat
import pandas as pd
from nbformat.v4 import new_code_cell, new_notebook

from .constants import LIST_ITEM_MARKER_PATTERN, MAPPING_DICT, REVERSE_MAPPING
from .notebook_gen import standard_code_parser, strip_appendix_label
from .code_utils import ALPHA_HEADING_PATTERN, appendix_heading_parts, notebook_code, starts_with_section_reference
from .extraction import SECTION_CODE_COLUMN, _deduplicate_codes, mark_section_occurrences
from .preprocessing import (
    _depth_number,
    _find_appendix_alpha_section_end,
    _item_marker_kind,
    _normalize_heading_spacing,
    drop_blank_rows,
    split_appendix_sections,
    trim_repeated_navigation_toc,
    repair_missing_heading_separators,
)


NO_CONTENT = re.compile(r"(?:\(\s*)?내용\s*없음(?:\s*\))?\.?$")
SOURCE_NAME = re.compile(r"^(?P<appendix>\(부록\d*\))?(?P<standard>(?:KDS|KCS)\d{6})$")
DISPLAY_CODE = re.compile(r"^(?:KDS|KCS)\d{6}_(?:A[A-Z])?(?:\d{2}Z*)*(?:_\d+Z*)*$")
ROW_COLUMNS = ["code", "notebook_code", "description", "content", "title", "optional_kind", "source_file", "source_row"]
LOG_COLUMNS = ["code", "notebook_code", "optional_kind", "status", "reason", "path"]
LEADING_ITEM = re.compile(rf"^\s*(?P<marker>{LIST_ITEM_MARKER_PATTERN})\s*")
ITEM_LEVELS = {kind: level for level, kind in enumerate(
    ("paren_num", "circled_num", "korean_dot", "paren_korean", "circled_korean")
)}


def _heading(value, depth, appendix):
    """Accept structural heading cells, not numeric references in body text."""
    lines = _normalize_heading_spacing(value).strip().splitlines()
    if not lines or starts_with_section_reference(lines[0]):
        return None
    match = re.match(r"^(?P<number>\d+(?:\.\d+)*)\.?\s+(?P<title>.+)$", lines[0])
    if match:
        parts = tuple(int(token) for token in match.group("number").split("."))
        if depth != len(parts):
            return None
    elif appendix:
        match = re.match(ALPHA_HEADING_PATTERN.pattern + r"(?P<title>.+)$", lines[0])
        if not match:
            return None
        parts = tuple(map(int, appendix_heading_parts(match.group("letter"), match.group("tail") or "")))
        if depth not in {max(1, len(parts) - 1), len(parts), len(parts) + 1}:
            return None
    else:
        return None
    title = match.group("title").strip()
    empty_marker = NO_CONTENT.search(title)
    if empty_marker:
        title = title[:empty_marker.start()].rstrip(" :：-()") or match.group("title").strip()
    return parts, lines[0].strip(), title, lines[1:], bool(empty_marker)


def _source_sections(path, *, repair_missing_headings=True, heading_repair_log=None):
    name = re.sub(r"\s+", "", path.stem)
    match = SOURCE_NAME.fullmatch(name)
    if not match:
        return
    frame = drop_blank_rows(pd.read_parquet(path))
    appendix = match.group("appendix") or ""
    if not appendix:
        frame, repairs = repair_missing_heading_separators(frame, enabled=repair_missing_headings, source_file=path.name)
        if heading_repair_log is not None:
            heading_repair_log.extend(repairs.to_dict("records"))
        yield name, trim_repeated_navigation_toc(frame)
        return
    # Cached pages can append the navigation TOC after an alphabetic appendix.
    # Trim it before cleaning so its shallow columns cannot hide the real headings.
    for position, (_, row) in enumerate(frame.iterrows()):
        root_column = next((
            column for column in frame
            if _depth_number(column) is not None
            and isinstance(row[column], str)
            and re.match(r"^[A-Z]\.\s", row[column].strip())
        ), None)
        if root_column is not None:
            end = _find_appendix_alpha_section_end(frame, position + 1, _depth_number(root_column))
            frame = frame.iloc[:end].reset_index(drop=True)
            break
    for number, section in split_appendix_sections(frame):
        prefix = f"(부록{number})" if number is not None else appendix
        section, repairs = repair_missing_heading_separators(section, enabled=repair_missing_headings, source_file=path.name)
        if heading_repair_log is not None:
            heading_repair_log.extend(repairs.to_dict("records"))
        yield prefix + match.group("standard"), section


def collect_optional_ruleunits(
    source_dir, existing_rows, *, target_codes=None,
    include_heading_only=True, include_no_content=True,
    repair_missing_headings=True, heading_repair_log=None,
):
    """Read pre-cleaning temp files without changing the normal pipeline.

    Headings without direct body text and explicit '내용 없음' items are eligible.
    Numbered empty items retain their own suffix and original content markers.
    Existing concrete codes are always excluded.
    An empty target_codes sequence selects all eligible headings.
    """
    source_dir = Path(source_dir)
    if not source_dir.is_dir():
        raise FileNotFoundError(source_dir)
    if "code" not in existing_rows.columns:
        raise ValueError("existing_rows requires a code column")
    existing = {notebook_code(code) for code in existing_rows["code"].dropna()}
    targets = {notebook_code(code) for code in target_codes} if target_codes else None
    candidates = {}

    for path in sorted(source_dir.glob("*.parquet")):
        for document, frame in _source_sections(path, repair_missing_headings=repair_missing_headings, heading_repair_log=heading_repair_log):
            frame = mark_section_occurrences(frame, document)
            is_appendix = document.startswith("(")
            depth_columns = sorted(
                [column for column in frame if _depth_number(column) is not None],
                key=_depth_number,
            )
            context = {}
            active = None
            inside_item = False
            section = None
            item_context = {}
            item_events = []
            current_item = None
            for position, (_, row) in enumerate(frame.iterrows(), start=1):
                bodies = []
                for column in depth_columns:
                    value = row[column]
                    if not isinstance(value, str) or not value.strip():
                        continue
                    heading = _heading(value, _depth_number(column), is_appendix)
                    if heading is None:
                        bodies.append(value.strip())
                        continue
                    parts, label, title, embedded, explicitly_empty = heading
                    context = {key: text for key, text in context.items() if len(key) < len(parts) and parts[:len(key)] == key}
                    context[parts] = label
                    raw_code = document + "_" + "".join(f"{part:02d}" for part in parts)
                    section_code = row.get(SECTION_CODE_COLUMN)
                    if isinstance(section_code, str) and section_code.replace("Z", "") == "".join(f"{part:02d}" for part in parts):
                        raw_code = document + "_" + section_code
                    if section != raw_code:
                        inside_item = False
                        item_context = {}
                        current_item = None
                        section = raw_code
                    display = notebook_code(raw_code)
                    active = candidates.setdefault(display, {
                        "code": raw_code, "notebook_code": display,
                        "description": "\n".join(context.values()), "content": "",
                        "title": title, "source_file": str(path), "source_row": position,
                        "has_body": False, "explicitly_empty": False,
                    })
                    if explicitly_empty:
                        active["explicitly_empty"] = True
                        active["content"] = "내용 없음"
                    bodies.extend(embedded)
                if active is None:
                    continue
                for body in bodies:
                    kind = _item_marker_kind(body)
                    if kind is not None:
                        inside_item = True
                        marker = LEADING_ITEM.match(body)
                        mapped = REVERSE_MAPPING.get(marker.group("marker")) if marker else None
                        level = ITEM_LEVELS[kind]
                        item_context = {key: value for key, value in item_context.items() if key < level}
                        current_item = None
                        if mapped:
                            ancestors = [item_context[key] for key in sorted(item_context)]
                            suffix = [item_events[index]["marker_code"] for index in ancestors] + [mapped]
                            current_item = len(item_events)
                            item_events.append({
                                **active, "code": section + "_" + "_".join(suffix),
                                "source_row": position, "marker_code": mapped,
                                "parts": [body], "ancestors": ancestors,
                            })
                            item_context[level] = current_item
                    elif inside_item:
                        if current_item is not None:
                            item_events[current_item]["parts"].append(body)
                        continue
                    elif NO_CONTENT.fullmatch(body):
                        active["explicitly_empty"] = True
                        active["content"] = body
                    else:
                        active["has_body"] = True

            # Count every physical item, including nonempty ones, so optional
            # repeats use the same Z suffixes as normal extraction.
            for _, item in _deduplicate_codes(pd.DataFrame(item_events)).iterrows():
                own_content = "\n".join(item["parts"])
                if not NO_CONTENT.fullmatch(LEADING_ITEM.sub("", own_content, count=1).strip()):
                    continue
                display = notebook_code(item["code"])
                ancestor_text = ["\n".join(item_events[index]["parts"]) for index in item["ancestors"]]
                candidates.setdefault(display, {
                    **item.to_dict(), "notebook_code": display,
                    "content": "\n".join(ancestor_text + [own_content]),
                    "has_body": False, "explicitly_empty": True,
                })

    rows = []
    for display, candidate in candidates.items():
        if display in existing or (targets is not None and display not in targets) or candidate["has_body"]:
            continue
        kind = "no_content" if candidate["explicitly_empty"] else "heading_only"
        if (kind == "no_content" and not include_no_content) or (kind == "heading_only" and not include_heading_only):
            continue
        if DISPLAY_CODE.fullmatch(display):
            rows.append({**{key: candidate[key] for key in ROW_COLUMNS if key != "optional_kind"}, "optional_kind": kind})
    return pd.DataFrame(rows, columns=ROW_COLUMNS).sort_values("notebook_code").reset_index(drop=True)


def generate_optional_ruleunit_notebooks(rows, standards, output_dir, *, enabled=False, titles=None):
    """Default to preview; explicit enabled=True creates missing notebooks only."""
    output_dir = Path(output_dir)
    titles = titles or {}
    required = {"standard", "name", "date"}
    if enabled and not required.issubset(standards.columns):
        raise ValueError(f"standards requires columns: {sorted(required)}")
    log = []
    for _, row in rows.iterrows():
        raw, display, kind = str(row["code"]), notebook_code(row["code"]), row["optional_kind"]
        entry = {"code": raw, "notebook_code": display, "optional_kind": kind,
                 "status": "preview", "reason": "", "path": str(output_dir / (display + ".ipynb"))}
        if not DISPLAY_CODE.fullmatch(display) or kind not in {"heading_only", "no_content"}:
            entry.update(status="skipped", reason="invalid_optional_row")
        elif Path(entry["path"]).exists():
            entry.update(status="skipped", reason="already_exists")
        elif enabled:
            stripped = strip_appendix_label(raw)
            standard_token, _, section = stripped.partition("_")
            formatted = standard_token[:-6] + " " + " ".join(standard_token[-6:][i:i + 2] for i in range(0, 6, 2))
            metadata_rows = standards.loc[standards["standard"].astype(str).str.strip().eq(formatted)]
            if metadata_rows.empty or pd.isna(pd.to_datetime(metadata_rows.iloc[0]["date"], errors="coerce")):
                entry.update(status="skipped", reason="standard_metadata_missing")
            else:
                appendix = raw[:raw.find(")") + 1] if raw.startswith("(") else False
                ref_code, standard_title = standard_code_parser(section.split("_"), MAPPING_DICT, formatted, appendix, standards)
                title = titles.get(raw, titles.get(display, row["title"]))
                description = "\n".join([str(standard_title), str(row["description"])])
                source = "\n".join([
                    "import tomok", "", f"class {display}(tomok.RuleUnit):",
                    "    priority = 1", "    acc_able = True", "    author = '국가건설기준센터'",
                    f"    ref_code = {ref_code!r}",
                    f"    ref_date = {str(pd.to_datetime(metadata_rows.iloc[0]['date']).date())!r}",
                    f"    doc_date = {str(date.today())!r}", f"    title = {str(title)!r}",
                    f"    description = {description!r}", f"    content = {str(row['content'])!r}",
                ])
                compile(source, display, "exec")
                notebook = new_notebook(cells=[
                    new_code_cell("!git clone https://github.com/KU-HIAI/tomok.git"),
                    new_code_cell("cd tomok"), new_code_cell(source),
                    new_code_cell(f"ruleunit = {display}()\nruleunit.verify()"),
                ], metadata={"optional_ruleunit": {"kind": kind, "source_file": str(row["source_file"]), "source_row": int(row["source_row"])}})
                output_dir.mkdir(parents=True, exist_ok=True)
                try:
                    with Path(entry["path"]).open("x", encoding="utf-8") as handle:
                        nbformat.write(notebook, handle)
                    entry["status"] = "generated"
                except FileExistsError:
                    entry.update(status="skipped", reason="already_exists")
        log.append(entry)
    return pd.DataFrame(log, columns=LOG_COLUMNS)


def merge_optional_ruleunits(base_file, rows, *, enabled=False, output_name=None):
    """Append selected optional rows to a new parquet beside the input file.

    Preview is the default. Existing source rows and their column order are
    preserved; code aliases and repeated optional candidates are not added twice.
    Notebook generation status does not restrict this independent dataset export.
    """
    base_file = Path(base_file).resolve()
    base = pd.read_parquet(base_file)
    required = {"code", "description", "content"}
    if not required.issubset(base.columns):
        raise ValueError(f"Base parquet requires columns: {sorted(required)}")
    if not rows.empty and not (required | {"optional_kind"}).issubset(rows.columns):
        raise ValueError("Optional rows require code, description, content and optional_kind")

    if output_name is not None:
        name = str(output_name)
        if Path(name).name != name or not name.lower().endswith(".parquet"):
            raise ValueError("output_name must be a .parquet filename without directories")
        output_file = base_file.with_name(name)
        if output_file == base_file:
            raise ValueError("The merged parquet must not replace the original file")
        if output_file.exists():
            raise FileExistsError(output_file)
    else:
        output_file = base_file.with_name(base_file.stem + "_with_optional.parquet")
        number = 2
        while output_file.exists():
            output_file = base_file.with_name(base_file.stem + f"_with_optional_{number}.parquet")
            number += 1

    existing = {notebook_code(code) for code in base["code"].dropna()}
    selected = set()
    additions = []
    skipped_existing = 0
    skipped_duplicate = 0
    # Retain the source's appendix-code spelling when it uses filename-style tags.
    base_codes = base["code"].dropna().astype(str)
    display_appendices = (
        base_codes.str.match(r"^(?:KDS|KCS)\d{6}_A").any()
        and not base_codes.str.startswith("(부록").any()
    )
    for _, row in rows.iterrows():
        kind = row["optional_kind"]
        display = notebook_code(row["code"])
        if kind not in {"heading_only", "no_content"} or not DISPLAY_CODE.fullmatch(display):
            raise ValueError(f"Invalid optional row: {row['code']}")
        if display in existing:
            skipped_existing += 1
            continue
        if display in selected:
            skipped_duplicate += 1
            continue
        selected.add(display)
        added = {}
        for column in base.columns:
            if column == "code":
                added[column] = display if display_appendices else str(row["code"]).strip()
            elif str(column).endswith(" ref") or str(column).endswith(" numbers"):
                added[column] = []
            elif column in row.index:
                added[column] = row[column]
            else:
                added[column] = None
        additions.append(added)

    merged = pd.concat([base, pd.DataFrame(additions, columns=base.columns)], ignore_index=True) if additions else base.copy()
    info = {
        "base_file": str(base_file), "output_file": str(output_file),
        "original_rows": len(base), "selected_rows": len(rows),
        "added_rows": len(additions), "skipped_existing_codes": skipped_existing,
        "skipped_duplicate_candidates": skipped_duplicate,
        "merged_rows": len(merged), "saved": False,
    }
    if enabled:
        # Exclusive creation protects both the original and previously saved exports.
        with output_file.open("xb") as handle:
            try:
                merged.to_parquet(handle, index=False)
            except Exception:
                handle.close()
                output_file.unlink(missing_ok=True)
                raise
        info["saved"] = True
    return merged, info
