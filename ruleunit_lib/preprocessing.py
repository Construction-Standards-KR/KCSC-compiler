import pandas as pd
import numpy as np
import re
import os
import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from .constants import DESC_KEYWORDS, PARENTHESIZED_NUMERIC_SYMBOLS, REVERSE_MAPPING, CIRCLED_NUMERIC_SYMBOLS
from .code_utils import ALPHA_HEADING_PATTERN, starts_with_section_reference

def drop_blank_rows(df):
    df_clean = df.apply(
        lambda col: col.map(
            lambda value: np.nan if isinstance(value, str) and re.match(r'^\s*$', value) else value
        )
    )
    return df_clean.dropna(axis=0, how='all').reset_index(drop=True)


def trim_repeated_navigation_toc(df):
    """Drop an all-heading tail that repeats an earlier multi-chapter TOC.

    Real repeated sections with body text, isolated empty headings, and a wholly
    heading-only source are preserved. Only a corroborated navigation suffix is
    removed, before physical section occurrences receive Z marks.
    """
    working = df.reset_index(drop=True)
    depth_cols = sorted((col for col in df if _depth_number(col) is not None), key=_depth_number)

    def signature(value):
        if not isinstance(value, str) or len(value.strip().splitlines()) != 1:
            return None
        parts = _toc_heading_parts(value)
        return (parts, re.sub(r"\s+", "", value)) if parts else None

    signatures = []
    for _, row in working.iterrows():
        values = [row[col] for col in depth_cols if isinstance(row[col], str) and row[col].strip()]
        entries = [signature(value) for value in values]
        signatures.append(entries[-1] if entries and all(entries) else None)
    start = len(working)
    while start and signatures[start - 1] is not None:
        start -= 1
    if start == 0 or start == len(working):
        return working.copy()
    known = {
        entry for col in depth_cols for value in working.iloc[:start][col]
        for entry in [signature(value)] if entry is not None
    }
    for index in range(start, len(working)):
        entry = signatures[index]
        if len(entry[0]) != 1 or entry not in known:
            continue
        repeated = set(signatures[index:]) & known
        roots = {parts[0] for parts, _ in repeated if len(parts) == 1}
        if len(repeated) >= 3 and len(roots) >= 2:
            return working.iloc[:index].copy().reset_index(drop=True)
    return working.copy()

def _alpha_heading_to_numeric(value):
    if not isinstance(value, str):
        return value

    match = re.match(r"^(?P<letter>[A-Z])\.(?P<tail>(?:\d+\.)*\d+)?\.?\s+(?P<title>.+)$", value.strip())
    if not match:
        return value

    letter_index = ord(match.group("letter")) - ord("A") + 1
    tail = match.group("tail")
    title = match.group("title")
    number = str(letter_index) if not tail else f"{letter_index}.{tail}"
    separator = "." if not tail else ""
    return f"{number}{separator} {title}"

def normalize_alpha_headings(df):
    normalized = df.copy()
    depth_cols = [col for col in normalized.columns if str(col).startswith("Depth")]
    for col in depth_cols:
        normalized[col] = normalized[col].map(_normalize_heading_spacing)
        normalized[col] = normalized[col].map(_alpha_heading_to_numeric)
    return normalized


def _normalize_heading_spacing(value):
    """Normalize OCR whitespace before the terminal dot of a top-level heading."""
    if not isinstance(value, str):
        return value

    def normalize_line(line):
        stripped = line.strip()
        match = re.match(r"^(?P<number>\d+)\s+\.\s*(?P<title>\S.*)$", stripped)
        if match:
            return f"{match.group('number')}. {match.group('title')}"

        # KDS source tables sometimes omit the space only for standard top headings.
        match = re.match(
            r"^(?P<number>[1-4])\.(?P<title>일반사항|조사\s*및\s*계획|재료|설계)$",
            stripped,
        )
        if match:
            return f"{match.group('number')}. {match.group('title')}"
        return line

    return "\n".join(normalize_line(line) for line in value.splitlines())


HEADING_REPAIR_LOG_COLUMNS = [
    "source_file", "input_row", "depth", "section_number", "original", "normalized",
    "status", "reason", "previous_heading", "next_heading",
]


def repair_missing_heading_separators(df, *, enabled=True, source_file=""):
    """Repair glued numeric titles only with independent structural evidence.

    Both adjacent normal siblings, the active parent, the original depth, and
    following body text must agree. Repaired titles never validate each other.
    Original temp data stays untouched; rejected candidates are review records.
    """
    result = df.copy()
    depth_cols = sorted((col for col in df if _depth_number(col) is not None), key=_depth_number)
    candidate_pattern = re.compile(r"^(?P<number>\d+(?:\.\d+)+)\.(?P<title>[^\d.\s].*)$")
    normal_pattern = re.compile(r"^\d+(?:\.\d+)*\.?\s+(?P<title>\S.*)$")
    records = []

    def populated(row, column):
        return isinstance(row.get(column), str) and bool(row[column].strip())

    def title_is_safe(title):
        return bool(
            len(title) <= 60 and len(title.split()) <= 10
            and re.match(r"^[가-힣A-Za-z]", title)
            and not re.search(r"[<>\n\r.!?;。？！]|(?:한다|된다|있다|없다|하여야|해야|에\s*따라|의\s*규정|경우나)", title)
        )

    def normal_heading(position, column):
        row = df.iloc[position]
        value = row.get(column)
        if not isinstance(value, str) or len(value.strip().splitlines()) != 1:
            return None
        match = normal_pattern.fullmatch(value.strip())
        parts = _toc_heading_parts(value)
        if not match or not parts or len(parts) != _depth_number(column) or not title_is_safe(match.group("title")):
            return None
        return parts, value.strip()

    def neighbor(position, column, direction):
        depth = _depth_number(column)
        for other in range(position + direction, len(df) if direction > 0 else -1, direction):
            row = df.iloc[other]
            deeper = any(populated(row, col) for col in depth_cols if _depth_number(col) > depth)
            if deeper:
                continue
            if populated(row, column):
                return normal_heading(other, column)
            if any(populated(row, col) for col in depth_cols if _depth_number(col) < depth):
                return None
        return None

    def matching_parent(position, depth, expected):
        for other in range(position, -1, -1):
            row = df.iloc[other]
            for column in reversed(depth_cols):
                if _depth_number(column) >= depth or not populated(row, column):
                    continue
                heading = normal_heading(other, column)
                return bool(heading and _depth_number(column) == depth - 1 and heading[0] == expected)
        return False

    for position in range(len(df)):
        row = df.iloc[position]
        for column in depth_cols:
            original = row.get(column)
            if not isinstance(original, str) or len(original.strip().splitlines()) != 1:
                continue
            match = candidate_pattern.fullmatch(original.strip())
            if not match:
                continue
            parts = tuple(int(part) for part in match.group("number").split("."))
            depth = _depth_number(column)
            normalized = match.group("number") + " " + match.group("title")
            previous = neighbor(position, column, -1) if enabled else None
            following = neighbor(position, column, 1) if enabled else None
            record = {
                "source_file": str(source_file), "input_row": position + 1, "depth": depth,
                "section_number": match.group("number"), "original": original, "normalized": normalized,
                "status": "review" if enabled else "disabled", "reason": "disabled",
                "previous_heading": previous[1] if previous else "",
                "next_heading": following[1] if following else "",
            }
            if not enabled:
                pass
            elif len(parts) != depth:
                record["reason"] = "depth_mismatch"
            elif not title_is_safe(match.group("title")) or starts_with_section_reference(normalized):
                record["reason"] = "not_a_short_title"
            elif any(populated(row, col) for col in depth_cols if _depth_number(col) > depth):
                record["reason"] = "mixed_heading_and_body_row"
            elif not previous or not following:
                record["reason"] = "missing_normal_sibling"
            elif not (
                previous[0][:-1] == parts[:-1] == following[0][:-1]
                and previous[0][-1] + 1 == parts[-1] == following[0][-1] - 1
            ):
                record["reason"] = "nonconsecutive_siblings"
            elif not matching_parent(position, depth, parts[:-1]):
                record["reason"] = "missing_matching_parent"
            else:
                has_body = False
                for other in range(position + 1, len(df)):
                    next_row = df.iloc[other]
                    if any(populated(next_row, col) for col in depth_cols if _depth_number(col) <= depth):
                        break
                    if any(
                        populated(next_row, col) and _toc_heading_parts(next_row[col]) is None
                        for col in depth_cols if _depth_number(col) > depth
                    ):
                        has_body = True
                        break
                if has_body:
                    result.iat[position, result.columns.get_loc(column)] = normalized
                    record.update(status="corrected", reason="confirmed_parent_siblings_and_body")
                else:
                    record["reason"] = "missing_following_body"
            records.append(record)
    return result, pd.DataFrame(records, columns=HEADING_REPAIR_LOG_COLUMNS)


def save_heading_repair_log(records, directory, *, run_label="heading_repair"):
    """Write a new audit JSONL only when there are repair/review events."""
    if not records:
        return None
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_label):
        raise ValueError("run_label must contain only letters, digits, underscores or hyphens")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{run_label}_{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid4().hex[:8]}.jsonl"
    with path.open("x", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def _is_standard_top_heading_block(value):
    if not isinstance(value, str):
        return False
    lines = [line.strip() for line in value.splitlines() if line.strip()]
    if not lines:
        return False
    return all(
        re.match(
            r"^[1-4]\.?\s*(?:일반사항|조사\s*및\s*계획|재료|설계)$",
            line,
        )
        for line in lines
    )


def _is_table_numeric_fragment(value):
    """Identify numeric table cells that are formula values, not headings."""
    if not isinstance(value, str):
        return False
    normalized = value.strip()
    return bool(
        re.match(r"^\d+\.\d+\s{2,}\(", normalized)
        or re.match(r"^\d+\.\d+\s*<img\b", normalized)
    )


def is_mergeable(text):
    if starts_with_section_reference(text):
        return True
    if _is_table_numeric_fragment(text):
        return True
    if re.match(r"^\d+(?:\.\d+)*\.?\s", text):
        return False
    if re.match(r"^[A-Z]\.\s", text):
        return False
    if re.match(r"^[A-Z](?:\.\d+)+\.?\s", text):
        return False
    if re.match(r"^\d\.\s[가-힣]", text):
        return False
    if re.match(r"^(\d+(?:\.\d+)+)\.?\s*([A-Z]|[가-힣]|[a-z]|[ㄱ-ㅎ]|[1-9]|\(|\,)", text):
        return False
    if re.match(r"^[가-하]\.", text):
        return False
    if re.match(r"^\([가-하]\)", text):
        return False
    if re.match(r"^\(\d{1,2}\)", text):
        return False
    if re.match(
        rf"^[{re.escape(PARENTHESIZED_NUMERIC_SYMBOLS + CIRCLED_NUMERIC_SYMBOLS)}ⓛ㉠-㉻㈎-㈛]",
        text,
    ):
        return False
    return True


def _is_non_structural_caption(value):
    if not isinstance(value, str):
        return False
    normalized = re.sub(r"\s+", " ", value).strip()
    return bool(
        re.match(r"^별표\s*\d+\s+.+$", normalized)
        or re.match(r"^\((?:앞쪽|뒤쪽)\)(?:\s*<table.*)?$", normalized)
        or normalized.startswith("<table")
        or normalized.startswith("<img")
    )


def _is_toc_heading(text):
    if not isinstance(text, str):
        return False
    if _is_table_numeric_fragment(text) or starts_with_section_reference(text):
        return False
    return bool(
        re.match(r"^\d+(\.\d+){0,8}\.?\s", text)
        or ALPHA_HEADING_PATTERN.match(text)
    )


def _toc_heading_parts(text):
    if not isinstance(text, str):
        return None
    if _is_table_numeric_fragment(text) or starts_with_section_reference(text):
        return None

    normalized = re.sub(r"\s+", " ", text).strip()
    numeric_match = re.match(r"^(\d+(?:\.\d+){0,8})\.?\s", normalized)
    if numeric_match:
        return tuple(int(part) for part in numeric_match.group(1).split("."))

    alpha_match = ALPHA_HEADING_PATTERN.match(normalized)
    if alpha_match:
        letter_index = ord(alpha_match.group("letter")) - ord("A") + 1
        parts = [letter_index]
        tail = alpha_match.group("tail")
        if tail:
            parts.extend(int(part) for part in tail.split("."))
        return tuple(parts)

    return None


def _is_parent_heading_for_child(parent_text, child_text):
    parent_parts = _toc_heading_parts(parent_text)
    child_parts = _toc_heading_parts(child_text)
    if not parent_parts or not child_parts:
        return True
    return len(child_parts) > len(parent_parts) and child_parts[:len(parent_parts)] == parent_parts


def _has_conflicting_child_heading(row, current_depth_num, current_value, depth_cols):
    for col in depth_cols:
        depth_num = _depth_number(col)
        if depth_num is None or depth_num <= current_depth_num:
            continue
        value = row.get(col)
        if isinstance(value, str) and value.strip() and _toc_heading_parts(value):
            return not _is_parent_heading_for_child(current_value, value)
    return False


def _is_contextual_toc_heading_row(row):
    non_na = row.dropna()
    if non_na.empty:
        return False

    last_column = non_na.index[-1]
    last_value = row[last_column]
    if len(non_na) == 1 and _is_standard_top_heading_block(last_value):
        return True
    last_parts = _toc_heading_parts(last_value)
    if not last_parts:
        return False
    if _heading_has_embedded_content(last_value):
        return False

    parent_parts = None
    for column in non_na.index[:-1]:
        candidate_parts = _toc_heading_parts(row[column])
        if candidate_parts:
            parent_parts = candidate_parts

    if parent_parts is None:
        return True

    return len(last_parts) > len(parent_parts) and last_parts[:len(parent_parts)] == parent_parts


def _heading_has_embedded_content(value):
    if not isinstance(value, str):
        return False
    lines = [line.strip() for line in value.splitlines() if line.strip()]
    return len(lines) > 1 and _toc_heading_parts(lines[0]) is not None


def _depth_number(column):
    match = re.match(r"^Depth\s+(\d+)$", str(column))
    return int(match.group(1)) if match else None


def _split_embedded_circled_korean_text(text):
    if not isinstance(text, str):
        return "", []

    pattern = re.compile(r"(?m)^\s*([㉠-㉻㈎-㈛])\s*")
    matches = list(pattern.finditer(text))
    if not matches:
        return text, []

    prefix = text[:matches[0].start()].strip()
    items = []
    for idx, match in enumerate(matches):
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        item = text[match.start():end].strip()
        if item:
            items.append(item)
    return prefix, items


def _ensure_depth_column(df, target_depth):
    col = f"Depth {target_depth}"
    if col in df.columns:
        return df, col

    depth_cols = [c for c in df.columns if _depth_number(c) is not None]
    insert_at = len(df.columns)
    for idx, existing_col in enumerate(df.columns):
        existing_depth = _depth_number(existing_col)
        if existing_depth is not None and existing_depth > target_depth:
            insert_at = idx
            break
    if insert_at == len(df.columns) and depth_cols:
        insert_at = df.columns.get_loc(depth_cols[-1]) + 1

    df.insert(insert_at, col, np.nan)
    return df, col


def _item_marker_kind(value):
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    if re.match(r"^\(\d{1,2}\)", normalized):
        return "paren_num"
    if normalized and normalized[0] in PARENTHESIZED_NUMERIC_SYMBOLS:
        return "paren_num"
    if normalized and normalized[0] in CIRCLED_NUMERIC_SYMBOLS + "ⓛ":
        return "circled_num"
    if re.match(r"^[㉠-㉻㈎-㈛]", normalized):
        return "circled_korean"
    if re.match(r"^\([가-하]\)", normalized):
        return "paren_korean"
    if re.match(r"^[가-하]\.", normalized):
        return "korean_dot"
    return None


def _last_non_empty_cell(row, depth_cols):
    for col in reversed(depth_cols):
        value = row.get(col)
        if isinstance(value, str) and value.strip():
            return col, value
    return None, None


def _single_number_fragment(value):
    if not isinstance(value, str):
        return None

    normalized = re.sub(r"\s+", " ", value).strip()
    parts = _toc_heading_parts(normalized)
    if parts and len(parts) == 1:
        return parts[0]

    match = re.match(r"^(?P<number>\d+)[\-\uFF0D]", normalized)
    if match:
        return int(match.group("number"))

    return None


def _nearest_previous_top_heading_number(df, idx, depth_cols):
    for prev_idx in range(idx - 1, -1, -1):
        for col in depth_cols:
            value = df.iloc[prev_idx].get(col)
            parts = _toc_heading_parts(value)
            if parts and len(parts) == 1:
                return parts[0]
    return None


def _is_broken_table_numeric_row(df, idx, depth_cols, current_top_number):
    non_empty_cols = [
        col for col in depth_cols
        if isinstance(df.iloc[idx].get(col), str) and df.iloc[idx].get(col).strip()
    ]
    if len(non_empty_cols) != 1:
        return False

    source_col = non_empty_cols[0]
    source_depth = _depth_number(source_col)
    if source_depth is None or source_depth <= 1:
        return False

    number = _single_number_fragment(df.iloc[idx].get(source_col))
    if number is None or current_top_number is None:
        return False

    # Broken table items under section 10 can appear as "3.", "3-a", etc.
    # Only a real top-level transition such as 10 -> 11 should outdent.
    return number != current_top_number + 1


def _merge_broken_table_numeric_rows(df):
    if df.empty:
        return df

    merged = df.copy().reset_index(drop=True)
    depth_cols = sorted(
        [col for col in merged.columns if _depth_number(col) is not None],
        key=_depth_number,
    )
    drop_indices = []
    last_target_idx = None
    current_top_number = None

    for idx in range(len(merged)):
        if not _is_broken_table_numeric_row(merged, idx, depth_cols, current_top_number):
            non_empty_cols = [
                col for col in depth_cols
                if isinstance(merged.iloc[idx].get(col), str) and merged.iloc[idx].get(col).strip()
            ]
            depth1_value = merged.iloc[idx].get("Depth 1")
            depth1_parts = _toc_heading_parts(depth1_value)
            if depth1_parts and len(depth1_parts) == 1:
                current_top_number = depth1_parts[0]
            if non_empty_cols:
                last_target_idx = idx
            continue

        if last_target_idx is None:
            continue

        source_col, source_value = _last_non_empty_cell(merged.iloc[idx], depth_cols)
        target_col, target_value = _last_non_empty_cell(merged.iloc[last_target_idx], depth_cols)
        if source_col is None or target_col is None:
            continue

        merged.at[merged.index[last_target_idx], target_col] = f"{target_value}\n{source_value}"
        drop_indices.append(merged.index[idx])

    if drop_indices:
        merged = merged.drop(index=drop_indices).reset_index(drop=True)
    return merged


def _merge_non_structural_caption_rows(df):
    if df.empty:
        return df

    merged = df.copy().reset_index(drop=True)
    depth_cols = sorted(
        [col for col in merged.columns if _depth_number(col) is not None],
        key=_depth_number,
    )
    drop_indices = []

    for idx in range(len(merged)):
        non_empty_cols = [
            col for col in depth_cols
            if isinstance(merged.iloc[idx].get(col), str) and merged.iloc[idx].get(col).strip()
        ]
        if len(non_empty_cols) != 1:
            continue

        source_col = non_empty_cols[0]
        value = merged.iloc[idx].get(source_col)
        if not _is_non_structural_caption(value):
            continue

        for prev_idx in range(idx - 1, -1, -1):
            if merged.index[prev_idx] in drop_indices:
                continue
            prev_col, prev_value = _last_non_empty_cell(merged.iloc[prev_idx], depth_cols)
            if prev_col is None:
                continue
            merged.at[merged.index[prev_idx], prev_col] = f"{prev_value}\n{value}"
            drop_indices.append(merged.index[idx])
            break

    if drop_indices:
        merged = merged.drop(index=drop_indices).reset_index(drop=True)
    return merged


def _find_previous_marker_depth(df, start_idx, depth_cols, marker_kind):
    return _find_previous_marker_depth_after(df, start_idx, depth_cols, marker_kind, min_idx=0)


def _find_previous_marker_depth_after(df, start_idx, depth_cols, marker_kind, min_idx=0):
    for prev_idx in range(start_idx - 1, -1, -1):
        if prev_idx < min_idx:
            break
        for col in reversed(depth_cols):
            value = df.iloc[prev_idx].get(col)
            if _is_non_structural_caption(value):
                continue
            if _item_marker_kind(value) == marker_kind:
                return _depth_number(col)
    return None


def _find_nearest_toc_heading_context(df, start_idx, depth_cols):
    for prev_idx in range(start_idx - 1, -1, -1):
        for col in reversed(depth_cols):
            value = df.iloc[prev_idx].get(col)
            if _is_non_structural_caption(value):
                continue
            if _toc_heading_parts(value):
                return prev_idx, _depth_number(col)
    return None, None


def _find_nearest_toc_heading_depth(df, start_idx, depth_cols):
    _, depth = _find_nearest_toc_heading_context(df, start_idx, depth_cols)
    return depth


def _parent_marker_kind(marker_kind):
    parent_by_marker = {
        "paren_num": None,
        "circled_num": "paren_num",
        "korean_dot": "circled_num",
        "paren_korean": "korean_dot",
        "circled_korean": "paren_korean",
    }
    return parent_by_marker.get(marker_kind)


def _fallback_marker_depth(df, idx, depth_cols, marker_kind, heading_idx, heading_depth, allow_heading_fallback=False):
    same_depth = _find_previous_marker_depth_after(
        df, idx, depth_cols, marker_kind, min_idx=heading_idx + 1
    )
    if same_depth is not None:
        return same_depth
    if allow_heading_fallback and heading_depth is not None:
        return heading_depth + 1
    return None


def _target_depth_for_orphan_marker(df, idx, depth_cols, marker_kind):
    heading_idx, heading_depth = _find_nearest_toc_heading_context(df, idx, depth_cols)
    if heading_idx is None:
        heading_idx = -1

    if marker_kind == "paren_num":
        if heading_depth is not None:
            return heading_depth + 1
        return _find_previous_marker_depth(df, idx, depth_cols, "paren_num")

    parent_kind = _parent_marker_kind(marker_kind)
    if parent_kind:
        parent_depth = _find_previous_marker_depth_after(
            df, idx, depth_cols, parent_kind, min_idx=heading_idx + 1
        )
        if parent_depth is not None:
            return parent_depth + 1

    return _fallback_marker_depth(df, idx, depth_cols, marker_kind, heading_idx, heading_depth)


def _repair_orphaned_item_markers(df):
    if df.empty:
        return df

    repaired = df.copy().reset_index(drop=True)
    depth_cols = sorted(
        [col for col in repaired.columns if _depth_number(col) is not None],
        key=_depth_number,
    )

    for idx in range(len(repaired)):
        non_empty_cols = [
            col for col in depth_cols
            if isinstance(repaired.iloc[idx].get(col), str) and repaired.iloc[idx].get(col).strip()
        ]
        if len(non_empty_cols) != 1:
            continue

        source_col = non_empty_cols[0]
        source_depth = _depth_number(source_col)
        value = repaired.iloc[idx].get(source_col)
        marker_kind = _item_marker_kind(value)
        if marker_kind is None or source_depth is None:
            continue

        target_depth = _target_depth_for_orphan_marker(repaired, idx, depth_cols, marker_kind)
        if target_depth is None or target_depth == source_depth:
            continue

        repaired, target_col = _ensure_depth_column(repaired, target_depth)
        if target_col != source_col:
            repaired.at[repaired.index[idx], source_col] = np.nan
            repaired.at[repaired.index[idx], target_col] = value
            depth_cols = sorted(
                [col for col in repaired.columns if _depth_number(col) is not None],
                key=_depth_number,
            )

    return repaired


def _normalize_numeric_heading_depths(df):
    if df.empty:
        return df

    normalized = df.copy().reset_index(drop=True)
    depth_cols = sorted(
        [col for col in normalized.columns if _depth_number(col) is not None],
        key=_depth_number,
    )

    for idx in range(len(normalized)):
        for col in list(depth_cols):
            value = normalized.iloc[idx].get(col)
            parts = _toc_heading_parts(value)
            if not parts:
                continue

            target_depth = len(parts)
            source_depth = _depth_number(col)
            if source_depth == target_depth:
                continue

            normalized, target_col = _ensure_depth_column(normalized, target_depth)
            target_value = normalized.iloc[idx].get(target_col)
            if not _is_blank_value(target_value):
                continue

            normalized.at[normalized.index[idx], col] = np.nan
            normalized.at[normalized.index[idx], target_col] = value
            depth_cols = sorted(
                [depth_col for depth_col in normalized.columns if _depth_number(depth_col) is not None],
                key=_depth_number,
            )

    return normalized


def split_embedded_circled_korean_items(df):
    if df.empty:
        return df

    expanded_rows = []
    working = df.copy()
    depth_cols = sorted(
        [col for col in working.columns if _depth_number(col) is not None],
        key=_depth_number,
    )

    for _, row in working.iterrows():
        split_col = None
        split_depth = None
        prefix = ""
        items = []

        for col in reversed(depth_cols):
            candidate_prefix, candidate_items = _split_embedded_circled_korean_text(row.get(col))
            if candidate_items:
                split_col = col
                split_depth = _depth_number(col)
                prefix = candidate_prefix
                items = candidate_items
                break

        if split_col is None or split_depth is None:
            expanded_rows.append(row)
            continue

        target_depth = split_depth + 1 if prefix else split_depth
        working, target_col = _ensure_depth_column(working, target_depth)

        for item in items:
            new_row = row.copy()
            for col in depth_cols:
                depth = _depth_number(col)
                if depth is not None and depth > split_depth:
                    new_row[col] = np.nan

            if prefix:
                new_row[split_col] = prefix
                new_row[target_col] = item
            else:
                new_row[split_col] = item

            expanded_rows.append(new_row)

    result = pd.DataFrame(expanded_rows)
    ordered_columns = [col for col in working.columns if col in result.columns]
    ordered_columns.extend([col for col in result.columns if col not in ordered_columns])
    return result.reindex(columns=ordered_columns).reset_index(drop=True)

def _is_kds335505_quality_heading(row):
    title = row.get("Depth 3")
    parent = row.get("Depth 2")
    return (
        isinstance(title, str) and title.strip() == "3.3.1 품질성능시험"
        and isinstance(parent, str) and " ".join(parent.split()) == "3.3 품질 및 성능시험"
        and all(_is_blank_value(value) for col, value in row.items() if (_depth_number(col) or 0) > 3)
    )


def drop_lines(df, *, source_file=""):
    from .extraction import mark_section_occurrences

    depth_columns = [column for column in df if _depth_number(column) is not None]
    drop_indices = []
    is_kds335505 = re.sub(r"\s+", "", Path(source_file).stem) == "KDS335505"
    for idx in range(len(df)):
        row = df.iloc[idx][depth_columns]
        if is_kds335505 and _is_kds335505_quality_heading(row):
            continue
        if _is_contextual_toc_heading_row(row):
            drop_indices.append(df.index[idx])
    df = mark_section_occurrences(df)
    return df.drop(index=drop_indices).reset_index(drop=True)

def _is_blank_value(value):
    return pd.isna(value) or (isinstance(value, str) and not value.strip())


def _repair_missing_heading_parents(df):
    """Restore blank parent depths using previously seen numbered headings."""
    if df.empty:
        return df

    repaired = df.copy().reset_index(drop=True)
    depth_cols = sorted(
        [col for col in repaired.columns if _depth_number(col) is not None],
        key=_depth_number,
    )
    known_headings = {}

    for idx in range(len(repaired)):
        row_parts = []
        for col in depth_cols:
            value = repaired.iloc[idx].get(col)
            parts = _toc_heading_parts(value)
            if not parts:
                continue
            known_headings[parts] = value
            row_parts.append(parts)

        for parts in row_parts:
            for parent_depth in range(1, len(parts)):
                parent_col = f"Depth {parent_depth}"
                parent_value = known_headings.get(parts[:parent_depth])
                if parent_col not in repaired.columns or parent_value is None:
                    continue
                if _is_blank_value(repaired.at[repaired.index[idx], parent_col]):
                    repaired.at[repaired.index[idx], parent_col] = parent_value

    return repaired


def _repair_inline_table_numeric_fragments(df):
    """Attach shallow table values to the preceding item instead of treating them as headings."""
    if df.empty:
        return df

    repaired = df.copy().reset_index(drop=True)
    depth_cols = sorted(
        [col for col in repaired.columns if _depth_number(col) is not None],
        key=_depth_number,
    )

    for idx in range(1, len(repaired)):
        for source_col in depth_cols:
            source_value = repaired.iloc[idx].get(source_col)
            if not _is_table_numeric_fragment(source_value):
                continue

            source_depth = _depth_number(source_col)
            child_cols = [
                col for col in depth_cols
                if _depth_number(col) > source_depth
                and not _is_blank_value(repaired.iloc[idx].get(col))
            ]
            if not child_cols or _item_marker_kind(repaired.iloc[idx].get(child_cols[0])) is None:
                continue

            target_col, target_value = _last_non_empty_cell(repaired.iloc[idx - 1], depth_cols)
            if target_col is None or target_value is None:
                continue

            repaired.at[repaired.index[idx - 1], target_col] = f"{target_value}\n{source_value}"
            repaired.at[repaired.index[idx], source_col] = np.nan

    return repaired


def _repair_missing_marker_parents(df):
    """Carry the prior hierarchy to a marker row that lost its parent cells."""
    if df.empty:
        return df

    repaired = df.copy().reset_index(drop=True)
    depth_cols = sorted(
        [col for col in repaired.columns if _depth_number(col) is not None],
        key=_depth_number,
    )

    for idx in range(1, len(repaired)):
        populated = [
            col for col in depth_cols
            if not _is_blank_value(repaired.iloc[idx].get(col))
        ]
        if not populated:
            continue

        first_col = populated[0]
        first_depth = _depth_number(first_col)
        if first_depth is None or _item_marker_kind(repaired.iloc[idx].get(first_col)) is None:
            continue

        for parent_depth in range(1, first_depth):
            parent_col = f"Depth {parent_depth}"
            if not _is_blank_value(repaired.iloc[idx].get(parent_col)):
                continue
            previous_value = repaired.iloc[idx - 1].get(parent_col)
            if not _is_blank_value(previous_value):
                repaired.at[repaired.index[idx], parent_col] = previous_value

    return repaired


def _same_or_both_blank(left, right):
    if _is_blank_value(left) and _is_blank_value(right):
        return True
    return left == right

def _same_section(left, right):
    a, b = left.get("_section_code"), right.get("_section_code")
    return _is_blank_value(a) or _is_blank_value(b) or a == b


def _conditional_case_block(rows, start, parent_col, depth_cols, preserve_item_row):
    parent_depth = _depth_number(parent_col)
    anchor = rows[start]
    parent = anchor[parent_col]
    end = start + 1
    for index in range(start + 1, len(rows)):
        row = rows[index]
        populated = [col for col in depth_cols if isinstance(row.get(col), str) and row[col].strip()]
        if (
            not populated or not _same_section(anchor, row)
            or (preserve_item_row is not None and preserve_item_row(row))
        ):
            break
        deeper = [col for col in populated if _depth_number(col) > parent_depth]
        conflict = False
        for col in populated:
            depth, value = _depth_number(col), row[col]
            if depth < parent_depth:
                if _is_blank_value(anchor.get(col)) or value != anchor[col]:
                    conflict = True
            elif depth == parent_depth:
                # A standalone repeated marker is a new physical item, not context.
                if value != parent or not deeper:
                    conflict = True
            elif _toc_heading_parts(value):
                conflict = True
        if conflict:
            break
        end = index + 1

    case_depth = None
    cases = []
    previous = {}
    for index in range(start, end):
        row = rows[index]
        populated = [col for col in depth_cols if isinstance(row.get(col), str) and row[col].strip()]
        for col in populated:
            if _depth_number(col) <= parent_depth:
                continue
            value = row[col].strip()
            kind = _item_marker_kind(value)
            if kind is None or (col != populated[-1] and previous.get(col) == value):
                continue
            if kind != "circled_num":
                return None
            if case_depth is None:
                case_depth = _depth_number(col)
            if case_depth != _depth_number(col):
                return None
            line = value.splitlines()[0]
            if not re.search(r"(?:경우|때)\s*[,，:：;]?\s*(?:(?:또는|및|그리고)\s*[,，]?)?$", line):
                return None
            cases.append((index, col, line, int(REVERSE_MAPPING[value[0]])))
        previous = {col: row[col].strip() for col in populated}
    if len(cases) < 2 or [case[3] for case in cases] != list(range(1, len(cases) + 1)):
        return None
    if not any(re.search(r"(?:또는|및|그리고)\s*[,，]?\s*$", case[2]) for case in cases[:-1]):
        return None
    last_index, last_col, _, _ = cases[-1]
    has_result = len(rows[last_index][last_col].strip().splitlines()) > 1 or last_index + 1 < end
    if not has_result:
        return None

    chunks, previous = [parent.strip()], {}
    for index in range(start, end):
        row = rows[index]
        populated = [col for col in depth_cols if isinstance(row.get(col), str) and row[col].strip()]
        for col in populated:
            if _depth_number(col) <= parent_depth:
                continue
            value = row[col].strip()
            if col != populated[-1] and previous.get(col) == value:
                continue
            chunks.append(value)
        previous = {col: row[col].strip() for col in populated}
    merged = anchor.copy()
    merged[parent_col] = "\n".join(chunks)
    for col in depth_cols:
        if _depth_number(col) > parent_depth:
            merged[col] = np.nan
    return merged, end


def merge_ruleunit_continuations(df, *, preserve_item_row=None):
    """Join inherited prose and strongly evidenced shared conditional branches.

    Runs on sparse temp rows and on existing filled preprocessing caches. Genuine
    repeated items at the same depth and independent circled rules stay separate.
    A caller can also protect document-specific numbered rows from either merge.
    """
    if df.empty:
        return df.copy()
    depth_cols = sorted((col for col in df if _depth_number(col) is not None), key=_depth_number)
    rows = [row.copy() for _, row in df.iterrows()]
    grouped = []
    index = 0
    while index < len(rows):
        row = rows[index]
        parents = [col for col in depth_cols if _item_marker_kind(row.get(col)) == "paren_num"]
        merged = None
        if parents and not (preserve_item_row is not None and preserve_item_row(row)):
            parent_col = parents[-1]
            children = [col for col in depth_cols if _depth_number(col) > _depth_number(parent_col)]
            if not any(_item_marker_kind(row.get(col)) is not None for col in children):
                merged = _conditional_case_block(rows, index, parent_col, depth_cols, preserve_item_row)
        if merged is None:
            grouped.append(row)
            index += 1
        else:
            row, index = merged
            grouped.append(row)

    result = []
    anchor = None
    for row in grouped:
        if result:
            previous = anchor if anchor is not None else result[-1]
            parent_col, parent_text = _last_non_empty_cell(previous, depth_cols)
            populated = [col for col in depth_cols if isinstance(row.get(col), str) and row[col].strip()]
            children = [col for col in populated if parent_col and _depth_number(col) > _depth_number(parent_col)]
            prefix_matches = parent_col and all(
                _is_blank_value(row.get(col)) or _same_or_both_blank(row[col], previous.get(col))
                for col in depth_cols if _depth_number(col) <= _depth_number(parent_col)
            )
            is_body = parent_text and (not _toc_heading_parts(parent_text) or "\n" in parent_text)
            if (
                is_body and children and prefix_matches and _same_section(previous, row)
                and not (preserve_item_row is not None and preserve_item_row(row))
                and all(
                    _item_marker_kind(row[col]) is None and not _toc_heading_parts(row[col])
                    for col in children
                )
            ):
                if anchor is None:
                    anchor = previous.copy()
                result[-1][parent_col] += "\n" + "\n".join(row[col].strip() for col in children)
                continue
        result.append(row)
        anchor = None
    return pd.DataFrame(result).reindex(columns=df.columns).reset_index(drop=True)


def fill_blank(df, *, repair_missing_headings=True, heading_repair_log=None, source_file=""):
    from .extraction import SECTION_CODE_COLUMN, _select_heading_candidate, mark_section_occurrences

    df, repairs = repair_missing_heading_separators(df, enabled=repair_missing_headings, source_file=source_file)
    if heading_repair_log is not None:
        heading_repair_log.extend(repairs.to_dict("records"))
    df = trim_repeated_navigation_toc(df)
    df = _merge_non_structural_caption_rows(df)
    df = _merge_broken_table_numeric_rows(df)
    df = _normalize_numeric_heading_depths(df)
    df = _repair_orphaned_item_markers(df)
    df = merge_ruleunit_continuations(df)
    df = mark_section_occurrences(df)
    depth_cols = [col for col in df.columns if col.startswith("Depth")]
    for idx in range(len(df) - 1):
        for depth in depth_cols:
            current_val = df.iloc[idx][depth]
            next_val = df.iloc[idx + 1][depth]
            if (
                isinstance(current_val, str)
                and not _is_non_structural_caption(current_val)
                and (isinstance(next_val, float) or pd.isna(next_val))
            ):
                all_prev_equal = True
                depth_num = int(depth.split()[-1])
                current_section = df.iloc[idx].get(SECTION_CODE_COLUMN)
                next_section = df.iloc[idx + 1].get(SECTION_CODE_COLUMN)
                if not _same_or_both_blank(current_section, next_section):
                    next_heading = _select_heading_candidate(df.iloc[idx + 1], True)
                    if next_heading is not None and depth_num > next_heading[0]:
                        continue
                if _has_conflicting_child_heading(df.iloc[idx + 1], depth_num, current_val, depth_cols):
                    all_prev_equal = False
                for i in range(1, depth_num):
                    prev_depth = f"Depth {i}"
                    if not _same_or_both_blank(df.iloc[idx + 1][prev_depth], df.iloc[idx][prev_depth]):
                        all_prev_equal = False
                        break
                if all_prev_equal:
                    df.at[df.index[idx + 1], depth] = current_val

    drop_indices = []
    for idx in range(len(df)):
        title = df.iloc[idx].get("Depth 2", "")
        if isinstance(title, str):
            normalized = title.strip()
            if any(keyword in normalized for keyword in DESC_KEYWORDS):
                drop_indices.append(df.index[idx])
    df = df.drop(index=drop_indices).reset_index(drop=True)

    indices = []
    for idx in range(len(df)):
        if df.index[idx] in indices:
            continue
        non_na = df.iloc[idx][depth_cols].dropna()
        if non_na.empty: continue
        last_column = non_na.index[-1]
        content = df.iloc[idx][last_column]
        origin_idx = df.index[idx]
        next_idx_pos = idx + 1
        while next_idx_pos < len(df):
            next_non_na = df.iloc[next_idx_pos][depth_cols].dropna()
            if next_non_na.empty:
                next_idx_pos += 1
                continue
            next_column = next_non_na.index[-1]
            next_text = df.iloc[next_idx_pos][next_column]
            if _is_toc_heading(str(content)):
                break
            elif is_mergeable(str(next_text)):
                indices.append(df.index[next_idx_pos])
                content += "\n" + str(next_text)
                next_idx_pos += 1
            else:
                break
        df.at[origin_idx, last_column] = content
    df = df.drop(index=indices).reset_index(drop=True)
    df = split_embedded_circled_korean_items(df)
    df = _repair_inline_table_numeric_fragments(df)
    df = _repair_orphaned_item_markers(df)
    df = _repair_missing_marker_parents(df)
    return merge_ruleunit_continuations(_repair_missing_heading_parents(df))

def _shift_depth_left(rows):
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    first_col = df.columns[0]
    first_col_has_value = df[first_col].apply(lambda value: isinstance(value, str) and value.strip()).any()
    if not first_col_has_value:
        df = df.drop(first_col, axis=1)
        df.columns = [f"Depth {i+1}" for i in range(df.shape[1])]
    return df


def _normalize_toc_value(value):
    if not isinstance(value, str):
        return ""
    normalized = re.sub(r"\s+", " ", value).strip()
    if not re.match(r"^\d+\.(?!\d)", normalized):
        return ""
    return normalized


def _top_numeric_toc_number(value):
    if not isinstance(value, str):
        return None
    normalized = re.sub(r"\s+", " ", value).strip()
    match = re.match(r"^(?P<number>\d+)\.(?!\d)", normalized)
    return int(match.group("number")) if match else None


def _top_alpha_toc_letter(value):
    if not isinstance(value, str):
        return None

    normalized = re.sub(r"\s+", " ", value).strip()
    match = re.match(r"^(?P<letter>[A-Z])\.\s+.+$", normalized)
    return match.group("letter") if match else None


def _normalize_appendix_prefix(value):
    """Normalize OCR spacing in the leading appendix label (for example, '부 록')."""
    if not isinstance(value, str):
        return ""
    normalized = re.sub(r"\s+", " ", value).strip()
    return re.sub(r"^부\s*록", "부록", normalized)


def _is_appendix_marker(value):
    if not isinstance(value, str):
        return False
    normalized = _normalize_appendix_prefix(value)
    return bool(re.match(r"^(?:부록\s*\d*|\(부록\s*\d*\))$", normalized))


def _is_real_appendix_heading(value):
    if not isinstance(value, str):
        return False

    normalized = _normalize_appendix_prefix(value)
    return bool(
        re.match(
            r"^부록\s*(?:[ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ]+|[IVXLCDM]+|[A-Z]|\d+)(?:[.)]|\s)\s*.+$",
            normalized,
        )
        or re.match(r"^\(부록\s*\d*\)\s*.+$", normalized)
        or re.match(r"^부록\s*\d*[.)]\s*.+$", normalized)
    )


def _is_appendix_heading(value):
    if not isinstance(value, str):
        return False
    normalized = _normalize_appendix_prefix(value)
    compact = re.sub(r"\s+", "", value).strip()
    return (
        _is_appendix_marker(value)
        or _is_real_appendix_heading(value)
        or bool(
            re.match(r"^(?:부록\d*|\(부록\d*\))[.)]\s*.+$", normalized)
            or re.match(r"^(?:부록\d*|\(부록\d*\))[.)].+$", compact)
        )
    )


def _appendix_marker_number(value):
    if not isinstance(value, str):
        return None
    normalized = _normalize_appendix_prefix(value)
    match = re.match(r"^(?:부록\s*(?P<number1>\d*)|\(부록\s*(?P<number2>\d*)\))(?:[.).].*)?$", normalized)
    if not match:
        return None
    return match.group("number1") if match.group("number1") is not None else match.group("number2")


def _non_empty_string_values(row):
    return [
        value for value in row.tolist()
        if isinstance(value, str) and value.strip()
    ]


def _is_appendix_marker_only_row(row):
    non_empty_values = _non_empty_string_values(row)
    return len(non_empty_values) == 1 and _is_appendix_marker(non_empty_values[0])


def _first_non_empty_depth(row, depth_cols):
    for col in depth_cols:
        value = row.get(col)
        if isinstance(value, str) and value.strip():
            return _depth_number(col), value
    return None, None


def _is_main_toc_restart(value):
    if not isinstance(value, str):
        return False
    normalized = re.sub(r"\s+", " ", value).strip()
    return bool(re.match(r"^\d+(?:\.\d+)*\.?\s+.+$", normalized))


def _trim_appendix_boundaries(df):
    if df.empty or len(df.columns) == 0:
        return df.reset_index(drop=True)

    working = df.copy().reset_index(drop=True)
    depth_cols = sorted(
        [col for col in working.columns if _depth_number(col) is not None],
        key=_depth_number,
    )
    if not depth_cols:
        return working

    start_idx = None
    start_depth = None
    for idx, row in working.iterrows():
        for col in depth_cols:
            value = row.get(col)
            if _is_real_appendix_heading(value):
                start_idx = idx
                start_depth = _depth_number(col)
                break
        if start_idx is not None:
            break

    if start_idx is None:
        return working

    working = working.iloc[start_idx:].reset_index(drop=True)
    for idx in range(1, len(working)):
        non_empty_values = _non_empty_string_values(working.iloc[idx])
        row_depth, value = _first_non_empty_depth(working.iloc[idx], depth_cols)
        if row_depth is None or start_depth is None:
            continue
        if (
            row_depth <= start_depth
            and len(non_empty_values) == 1
            and (_is_real_appendix_heading(value) or _is_appendix_marker(value))
        ):
            return working.iloc[:idx].reset_index(drop=True)
        if row_depth <= start_depth and _is_main_toc_restart(value):
            return working.iloc[:idx].reset_index(drop=True)

    return working


def _is_standalone_appendix_row(row):
    non_empty_values = [
        value for value in row.tolist()
        if isinstance(value, str) and value.strip()
    ]
    return len(non_empty_values) == 1 and _is_appendix_heading(non_empty_values[0])


def _has_appendix_section(df):
    return any(_is_standalone_appendix_row(row) for _, row in df.iterrows())


def _is_appendix_start_row(row):
    return _is_standalone_appendix_row(row)


def _clean_appendix_section(df):
    if df.empty or len(df.columns) == 0:
        return df.reset_index(drop=True)

    cleaned = _trim_appendix_boundaries(df)
    while len(cleaned) > 0 and len(cleaned.columns) > 0:
        first_col = cleaned.columns[0]
        first_row = cleaned.iloc[0].dropna()
        if first_row.empty:
            cleaned = cleaned.iloc[1:].reset_index(drop=True)
            continue
        non_empty_values = [
            value for value in first_row.tolist()
            if isinstance(value, str) and value.strip()
        ]
        if len(non_empty_values) == 1 and _is_appendix_heading(cleaned.iloc[0][first_col]):
            cleaned = cleaned.iloc[1:].reset_index(drop=True)
            continue
        break

    while len(cleaned.columns) > 0:
        first_col = cleaned.columns[0]
        non_empty_values = [
            value for value in cleaned[first_col]
            if isinstance(value, str) and value.strip()
        ]
        if non_empty_values and not all(_is_appendix_heading(value) for value in non_empty_values):
            break
        cleaned = cleaned.drop(columns=[first_col])

    while len(cleaned) > 0 and _is_appendix_marker_only_row(cleaned.iloc[-1]):
        cleaned = cleaned.iloc[:-1].reset_index(drop=True)

    cleaned.columns = [f"Depth {idx + 1}" for idx in range(cleaned.shape[1])]
    return cleaned.reset_index(drop=True)


def _is_appendix_form_label(value):
    if not isinstance(value, str):
        return False
    normalized = re.sub(r"\s+", " ", value).strip()
    return bool(re.match(r"^\[(?:별표\s*\d+[^\]]*|별지\s+제[^\]]+)\]", normalized))


def _appendix_form_label_depth(row, depth_cols):
    for col in depth_cols:
        value = row.get(col)
        if _is_appendix_form_label(value):
            return _depth_number(col)
    return None


def _is_appendix_tail_main_toc_row(row, depth_cols):
    row_depth, value = _first_non_empty_depth(row, depth_cols)
    if row_depth != 1 or not isinstance(value, str):
        return False

    normalized = re.sub(r"\s+", " ", value).strip()
    return bool(re.match(r"^\d+\.\s+.+$", normalized) or re.match(r"^[A-Z]\.\s+.+$", normalized))


def _is_form_section_toc_value(value):
    if not isinstance(value, str):
        return False
    normalized = re.sub(r"\s+", " ", value).strip()
    return bool(re.match(r"^\d+\.\s*.+$", normalized) or re.match(r"^[A-Z]\.\s*.+$", normalized))


def _form_label_has_own_shallow_toc(df, start_idx, end_idx, label_depth, depth_cols):
    for idx in range(start_idx + 1, end_idx):
        row_depth, value = _first_non_empty_depth(df.iloc[idx], depth_cols)
        if row_depth is None:
            continue
        if row_depth < label_depth and _is_form_section_toc_value(value):
            return True
    return False


def _loose_form_heading_parts(value):
    if not isinstance(value, str):
        return None

    normalized = re.sub(r"\s+", " ", value).strip()
    numeric_match = re.match(r"^(\d+(?:\.\d+)*)(?:\.|\s)+", normalized)
    if numeric_match:
        return tuple(int(part) for part in numeric_match.group(1).split("."))

    alpha_match = re.match(r"^(?P<letter>[A-Z])(?:\.(?P<tail>\d+(?:\.\d+)*))?(?:\.|\s)+", normalized)
    if not alpha_match:
        return None

    letter_index = ord(alpha_match.group("letter")) - ord("A") + 1
    parts = [letter_index]
    tail = alpha_match.group("tail")
    if tail:
        parts.extend(int(part) for part in tail.split("."))
    return tuple(parts)


def _strip_loose_form_heading_number(value):
    if not isinstance(value, str):
        return ""
    normalized = re.sub(r"\s+", " ", value).strip()
    stripped = re.sub(
        r"^(?:\d+(?:\.\d+)*|[A-Z](?:\.\d+)*)(?:\.|\s)+\s*",
        "",
        normalized,
        count=1,
    ).strip()
    return stripped or normalized


def _format_form_heading(parts, title):
    number = ".".join(str(part) for part in parts)
    if len(parts) == 1:
        number = f"{number}."
    return f"{number} {title}".strip()


def _is_form_title_value(value):
    if not isinstance(value, str):
        return False
    normalized = re.sub(r"\s+", " ", value).strip()
    if not normalized:
        return False
    return not (
        _is_appendix_form_label(value)
        or _is_form_section_toc_value(value)
        or _item_marker_kind(value) is not None
        or normalized.startswith("<table")
        or normalized.startswith("<img")
        or normalized.startswith("※")
    )


def _collect_form_label_title(df, label_idx, end_idx, label_depth, depth_cols):
    row_depth, label = _first_non_empty_depth(df.iloc[label_idx], depth_cols)
    titles = [label.strip()] if isinstance(label, str) and label.strip() else []
    consumed = set()

    for idx in range(label_idx + 1, end_idx):
        title_depth, value = _first_non_empty_depth(df.iloc[idx], depth_cols)
        if title_depth is None:
            consumed.add(idx)
            continue
        if title_depth < label_depth or not _is_form_title_value(value):
            break
        titles.append(re.sub(r"\s+", " ", value).strip())
        consumed.add(idx)

    return " ".join(titles), consumed


def _set_row_heading(row, target_parts, title):
    new_row = {
        col: value
        for col, value in row.items()
        if not (isinstance(value, str) and value.strip())
    }
    target_col = f"Depth {len(target_parts)}"
    new_row[target_col] = _format_form_heading(target_parts, title)
    return new_row


def _normalize_appendix_form_labels_as_toc(df):
    if df.empty or len(df.columns) == 0:
        return None

    working = df.reset_index(drop=True)
    depth_cols = sorted(
        [col for col in working.columns if _depth_number(col) is not None],
        key=_depth_number,
    )
    if not depth_cols:
        return None

    form_labels = [
        (idx, label_depth)
        for idx, row in working.iterrows()
        for label_depth in [_appendix_form_label_depth(row, depth_cols)]
        if label_depth is not None
    ]
    if not form_labels:
        return None

    tail_end = len(working)
    for idx in range(form_labels[-1][0] + 1, len(working)):
        if _is_appendix_tail_main_toc_row(working.iloc[idx], depth_cols):
            tail_end = idx
            break

    label_by_idx = {}
    consumed_title_indices = set()
    current_section_depth = None

    for pos, (label_idx, label_depth) in enumerate(form_labels):
        if label_idx >= tail_end:
            continue
        next_label_idx = form_labels[pos + 1][0] if pos + 1 < len(form_labels) else tail_end
        starts_new_section = (
            current_section_depth is None
            or label_depth <= current_section_depth
            or _form_label_has_own_shallow_toc(
                working, label_idx, next_label_idx, label_depth, depth_cols
            )
        )

        title, consumed = _collect_form_label_title(
            working, label_idx, next_label_idx, label_depth, depth_cols
        )
        label_by_idx[label_idx] = (label_depth, starts_new_section, title)
        consumed_title_indices.update(consumed)
        if starts_new_section:
            current_section_depth = label_depth

    rows = []
    top_counter = 0
    current_top_parts = None
    prefix_by_raw_depth = {}
    nested_counts = {}
    for idx in range(tail_end):
        if idx in consumed_title_indices:
            continue

        row = working.iloc[idx]
        row_depth, value = _first_non_empty_depth(row, depth_cols)
        if row_depth is None:
            continue
        if _is_standalone_appendix_row(row):
            continue

        if idx in label_by_idx:
            label_depth, starts_new_section, title = label_by_idx[idx]
            if starts_new_section:
                top_counter += 1
                label_parts = (top_counter,)
                current_top_parts = label_parts
            else:
                parent_parts = None
                for raw_depth in sorted(prefix_by_raw_depth.keys(), reverse=True):
                    if raw_depth < label_depth:
                        parent_parts = prefix_by_raw_depth[raw_depth]
                        break
                if parent_parts is None:
                    parent_parts = current_top_parts or (top_counter or 1,)

                parent_key = tuple(parent_parts)
                nested_counts[parent_key] = nested_counts.get(parent_key, 0) + 1
                label_parts = tuple(parent_parts) + (nested_counts[parent_key],)

            rows.append(_set_row_heading(row, label_parts, title))
            for raw_depth in list(prefix_by_raw_depth.keys()):
                if raw_depth >= label_depth:
                    del prefix_by_raw_depth[raw_depth]
            prefix_by_raw_depth[label_depth] = label_parts
            continue

        heading_parts = _loose_form_heading_parts(value)
        if heading_parts and current_top_parts:
            target_parts = tuple(current_top_parts) + tuple(heading_parts)
            title = _strip_loose_form_heading_number(value)
            rows.append(_set_row_heading(row, target_parts, title))
            for raw_depth in list(prefix_by_raw_depth.keys()):
                if raw_depth >= row_depth:
                    del prefix_by_raw_depth[raw_depth]
            prefix_by_raw_depth[row_depth] = target_parts
            continue

        rows.append(row.to_dict())

    if not rows:
        return None

    normalized = pd.DataFrame(rows)
    depth_cols = sorted(
        [col for col in normalized.columns if _depth_number(col) is not None],
        key=_depth_number,
    )
    other_cols = [col for col in normalized.columns if col not in depth_cols]
    normalized = normalized[depth_cols + other_cols]
    return normalized.dropna(how="all").reset_index(drop=True)


def _split_appendix_by_form_labels(df):
    if df.empty or len(df.columns) == 0:
        return []

    working = df.reset_index(drop=True)
    depth_cols = sorted(
        [col for col in working.columns if _depth_number(col) is not None],
        key=_depth_number,
    )
    if not depth_cols:
        return []

    form_labels = [
        (idx, label_depth)
        for idx, row in working.iterrows()
        for label_depth in [_appendix_form_label_depth(row, depth_cols)]
        if label_depth is not None
    ]
    if not form_labels:
        return []

    tail_end = len(working)
    for idx in range(form_labels[-1][0] + 1, len(working)):
        if _is_appendix_tail_main_toc_row(working.iloc[idx], depth_cols):
            tail_end = idx
            break

    split_points = []
    current_section_depth = None
    for pos, (label_idx, label_depth) in enumerate(form_labels):
        next_label_idx = form_labels[pos + 1][0] if pos + 1 < len(form_labels) else tail_end
        starts_new_section = (
            current_section_depth is None
            or label_depth <= current_section_depth
            or _form_label_has_own_shallow_toc(
                working, label_idx, next_label_idx, label_depth, depth_cols
            )
        )
        if not starts_new_section:
            continue
        split_points.append(label_idx)
        current_section_depth = label_depth

    sections = []
    for pos, start_idx in enumerate(split_points):
        end_idx = split_points[pos + 1] if pos + 1 < len(split_points) else tail_end
        if end_idx <= start_idx:
            continue
        section = _clean_appendix_form_section(working.iloc[start_idx:end_idx])
        if not section.empty:
            sections.append(section.reset_index(drop=True))
    return sections


def _clean_appendix_form_section(df):
    cleaned = _clean_appendix_section(df)
    if cleaned.empty or len(cleaned.columns) == 0:
        return cleaned

    depth_cols = sorted(
        [col for col in cleaned.columns if _depth_number(col) is not None],
        key=_depth_number,
    )
    if "Depth 1" not in cleaned.columns:
        return cleaned

    for col in depth_cols:
        value = cleaned.at[0, col]
        if not _is_appendix_form_label(value):
            continue

        if col != "Depth 1":
            current_depth1 = cleaned.at[0, "Depth 1"]
            if not isinstance(current_depth1, str) or not current_depth1.strip():
                cleaned.at[0, "Depth 1"] = value
                cleaned.at[0, col] = np.nan
        break

    empty_depth_cols = [
        col for col in depth_cols
        if col in cleaned.columns
        and not any(isinstance(value, str) and value.strip() for value in cleaned[col])
    ]
    if empty_depth_cols:
        cleaned = cleaned.drop(columns=empty_depth_cols)
        cleaned.columns = [f"Depth {idx + 1}" for idx in range(cleaned.shape[1])]

    return cleaned.reset_index(drop=True)


def _split_lettered_appendix_sections(df):
    """Split explicit appendix labels, not alphabetic section numbers such as A.1."""
    depth_cols = sorted((col for col in df if _depth_number(col) is not None), key=_depth_number)
    markers = []
    seen = set()
    root_depth = None
    end = len(df)
    for idx, (_, row) in enumerate(df.iterrows()):
        depth, value = _first_non_empty_depth(row, depth_cols)
        if depth is None:
            continue
        if root_depth is not None and depth <= root_depth and _is_main_toc_restart(_normalize_heading_spacing(value)):
            end = idx
            break
        if (root_depth is not None and depth != root_depth) or len(_non_empty_string_values(row)) != 1:
            continue
        match = re.fullmatch(r"부록\s*([A-Z])\s*[.)]\s+\S.*", _normalize_appendix_prefix(value))
        if not match:
            if _is_appendix_heading(value):
                return None
            continue
        number = ord(match[1]) - ord("A") + 1
        if number in seen:
            end = idx
            break
        root_depth = depth
        seen.add(number)
        markers.append((idx, number))

    if not markers:
        return None
    sections = []
    for pos, (start, number) in enumerate(markers):
        stop = markers[pos + 1][0] if pos + 1 < len(markers) else end
        section = _clean_appendix_section(df.iloc[start:stop])
        if not section.empty:
            sections.append((number, section))
    if len(markers) == 1 and sections and sections[0][0] == 1:
        return [(None, sections[0][1])]
    return sections


def _split_implicit_appendix_sections(df):
    if df.empty:
        return []

    if len(df.columns) == 0:
        return [df.reset_index(drop=True)]

    working_df = _trim_appendix_boundaries(df)
    if working_df.empty:
        return []

    normalized_form_appendix = _normalize_appendix_form_labels_as_toc(working_df)
    if normalized_form_appendix is not None:
        return [normalized_form_appendix]

    form_label_sections = _split_appendix_by_form_labels(working_df)
    if form_label_sections:
        return form_label_sections

    working_df = working_df.reset_index(drop=True)
    first_col = working_df.columns[0]
    marker_indices = []
    current_marker_number = None
    for idx, value in enumerate(working_df[first_col]):
        marker_number = _appendix_marker_number(value)
        if marker_number is not None and marker_number != current_marker_number:
            marker_indices.append(idx)
            current_marker_number = marker_number

    if marker_indices:
        sections = []
        if marker_indices[0] > 0:
            first_section = _clean_appendix_section(working_df.iloc[:marker_indices[0]])
            if not first_section.empty:
                sections.append(first_section)

        for pos, marker_idx in enumerate(marker_indices):
            start_idx = marker_idx
            end_idx = marker_indices[pos + 1] if pos + 1 < len(marker_indices) else len(working_df)
            section = _clean_appendix_section(working_df.iloc[start_idx:end_idx])
            if not section.empty:
                sections.append(section)

        if len(sections) > 1:
            return sections
        working_df = sections[0] if sections else _clean_appendix_section(working_df)

    if working_df.empty or len(working_df.columns) == 0:
        return []

    df = working_df
    first_col = df.columns[0]

    split_indices = [0]
    base_toc_number = None
    previous_toc_number = None
    saw_other_toc = False

    for idx, value in enumerate(df[first_col]):
        toc_number = _top_numeric_toc_number(value)
        if toc_number is None or toc_number == previous_toc_number:
            continue

        if base_toc_number is None:
            base_toc_number = toc_number
        elif toc_number == base_toc_number and saw_other_toc:
            split_indices.append(idx)
            saw_other_toc = False
        else:
            saw_other_toc = True
        previous_toc_number = toc_number

    if len(split_indices) == 1:
        cleaned = _clean_appendix_section(df)
        return [cleaned.reset_index(drop=True)] if not cleaned.empty else []

    sections = []
    for pos, start_idx in enumerate(split_indices):
        end_idx = split_indices[pos + 1] if pos + 1 < len(split_indices) else len(df)
        section = _clean_appendix_section(df.iloc[start_idx:end_idx])
        if not section.empty:
            sections.append(section.reset_index(drop=True))
    return sections


def split_appendix_sections(df):
    """Return each appendix frame with the number used in its file prefix."""
    lettered = _split_lettered_appendix_sections(df)
    if lettered is not None:
        return lettered
    sections = _split_implicit_appendix_sections(df)
    return [(number if len(sections) > 1 else None, section) for number, section in enumerate(sections, 1)]


def split_repeated_appendix_dataframe(df):
    return [section for _, section in split_appendix_sections(df)]


def _find_appendix_alpha_section_end(df, start_idx, alpha_depth):
    if alpha_depth is None:
        return len(df)

    depth_cols = sorted(
        [col for col in df.columns if _depth_number(col) is not None],
        key=_depth_number,
    )
    for idx in range(start_idx, len(df)):
        row = df.iloc[idx]
        for col in depth_cols:
            depth = _depth_number(col)
            if depth is None or depth > alpha_depth:
                continue
            value = row.get(col)
            if not isinstance(value, str):
                continue
            normalized = re.sub(r"\s+", " ", value).strip()
            compact = re.sub(r"\s+", "", value).strip()
            if re.match(r"^\d+\.\s+", normalized) or _is_appendix_marker(compact):
                return idx
    return len(df)


def split_repeated_appendix_file(file_path):
    path = Path(file_path)
    match = re.match(r"^\(부록(?P<number>\d*)\)(?P<code>.+)\.parquet$", path.name)
    if not match:
        return [path]

    df = pd.read_parquet(path)
    sections = split_appendix_sections(df)
    if not sections:
        path.unlink(missing_ok=True)
        return []

    code_name = match.group("code")
    output_paths = []
    for appendix_idx, section in sections:
        if section.empty:
            continue
        output_path = path if appendix_idx is None else path.with_name(f"(부록{appendix_idx}){code_name}{path.suffix}")
        temp_path = output_path.with_name(f"{output_path.stem}.__tmp__{output_path.suffix}")
        section.to_parquet(temp_path, index=False, engine="pyarrow", compression="snappy")
        temp_path.replace(output_path)
        output_paths.append(output_path)

    if path not in output_paths:
        path.unlink(missing_ok=True)
    return output_paths


def seperate_document(code, df, output_path):
    sheet1_data = []
    sheet2_data = []
    in_sheet2 = False
    has_appendix = _has_appendix_section(df)

    for idx in range(len(df)):
        row = df.iloc[idx].dropna()
        if has_appendix and _is_appendix_start_row(row):
            in_sheet2 = True

        if not in_sheet2:
            sheet1_data.append(df.iloc[idx].to_dict())
        else:
            sheet2_data.append(df.iloc[idx].to_dict())

    os.makedirs(output_path, exist_ok=True)
    sheet1_df = pd.DataFrame(sheet1_data)
    # The appendix heading is already in sheet2_data; preserve the final main row.
    
    sheet1_filename = f"{output_path}/{code}.parquet"
    sheet1_df.to_parquet(sheet1_filename, index=False, engine="pyarrow", compression="snappy")

    sheet2_df = _shift_depth_left(sheet2_data)
    if has_appendix and not sheet2_df.empty:
        sheet2_filename = f"{output_path}/(부록){code}.parquet"
        sheet2_df.to_parquet(sheet2_filename, index=False, engine="pyarrow", compression="snappy")
