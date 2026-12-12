import re
import pandas as pd
from .constants import REVERSE_MAPPING, DEPTH_PATTERNS, PARENTHESIZED_NUMERIC_SYMBOLS, CIRCLED_NUMERIC_SYMBOLS
from .code_utils import ALPHA_HEADING_PATTERN, appendix_heading_parts, starts_with_section_reference

SECTION_CODE_COLUMN = "_section_code"

APPENDIX_PATTERN = r"^\(부록(?P<number>\d*)\)"
_KDS335505_HOT_WATER_VISITOR_PATH = {
    "Depth 3": "4.2.9 건축기계 및 건축전기설비",
    "Depth 4": "(2) 냉·난방 및 위생설비",
    "Depth 5": "⑤ 위생설비",
    "Depth 6": "나. 급탕 설비",
    "Depth 7": "(라) 급탕량 산정은 기구수와 유지관리 인원수로 산정하며, 이를 고려하여 결정한다.",
    "Depth 8": "㉯ 방문자 : 10ℓ/일·인",
}


def _depth_number(column):
    match = re.match(r"^Depth\s+(\d+)$", str(column))
    return int(match.group(1)) if match else None


def _is_appendix_code(value):
    return bool(re.match(APPENDIX_PATTERN, str(value)))


def _is_appendix_heading_value(value):
    if not isinstance(value, str):
        return False

    normalized = re.sub(r"\s+", " ", value).strip()
    compact = re.sub(r"\s+", "", value).strip()
    return bool(
        re.match(r"^(?:부록\d*|\(부록\d*\))$", normalized)
        or re.match(r"^(?:부록\d*|\(부록\d*\))[.)]\s*.+$", normalized)
        or re.match(r"^(?:부록\d*|\(부록\d*\))[.)].+$", compact)
    )


def _normalize_appendix_depth_columns(df):
    """Drop appendix marker-only leading depth columns before code extraction."""
    if df.empty or len(df.columns) == 0:
        return df

    normalized = df.copy().reset_index(drop=True)
    dropped = False
    while len(normalized.columns) > 0:
        first_col = normalized.columns[0]
        non_empty_values = [
            value for value in normalized[first_col]
            if isinstance(value, str) and value.strip()
        ]
        if non_empty_values and not all(_is_appendix_heading_value(value) for value in non_empty_values):
            break
        normalized = normalized.drop(columns=[first_col])
        dropped = True

    if dropped:
        normalized = normalized.dropna(how="all").reset_index(drop=True)
        normalized.columns = [f"Depth {idx + 1}" for idx in range(normalized.shape[1])]

    return normalized


def _appendix_alpha_heading_parts(value):
    if not isinstance(value, str):
        return None

    match = ALPHA_HEADING_PATTERN.match(re.sub(r"\s+", " ", value).strip())
    if not match:
        return None

    return appendix_heading_parts(match.group("letter"), match.group("tail") or "") or None


def _heading_parts(value, numeric_pattern, is_appendix):
    text = str(value)
    if starts_with_section_reference(text):
        return None
    if is_appendix:
        alpha_parts = _appendix_alpha_heading_parts(text)
        if alpha_parts:
            return alpha_parts

    if not re.match(numeric_pattern, text):
        return None

    num_match = re.search(r'^\d+[\d.]*', text)
    if not num_match:
        return None

    number = num_match.group()
    if number.endswith("."):
        number = number[:-1]
    return number.split(".")


def _parts_tuple(parts):
    try:
        return tuple(int(part) for part in parts)
    except (TypeError, ValueError):
        return None


def _is_child_heading(parent_parts, child_parts):
    return (
        parent_parts is None
        or (
            len(child_parts) > len(parent_parts)
            and child_parts[:len(parent_parts)] == parent_parts
        )
    )


def _select_heading_candidate(row, is_appendix):
    selected = None
    parent_parts = None

    for i in range(len(DEPTH_PATTERNS) - 1, -1, -1):
        pattern = DEPTH_PATTERNS[i]
        depth_num = 7 - i
        depth_col = f"Depth {depth_num}"
        if depth_col not in row.index:
            continue

        heading_parts = _heading_parts(row.get(depth_col, ""), pattern, is_appendix)
        heading_tuple = _parts_tuple(heading_parts)
        if heading_tuple is None:
            continue

        if not _is_child_heading(parent_parts, heading_tuple):
            continue

        selected = (depth_num, heading_parts)
        parent_parts = heading_tuple

    return selected


def mark_section_occurrences(df, standard_code_str=""):
    """Record repeated physical headings before title-only rows are removed."""
    result = df.copy()
    if SECTION_CODE_COLUMN in result.columns:
        # Older caches omitted the alphabetic component. Upgrade only a known
        # missing prefix, preserving Z marks and already-upgraded tokens.
        for index, row in result.iterrows():
            selected = _select_heading_candidate(row, True)
            if selected is None:
                continue
            depth, parts = selected
            heading = ALPHA_HEADING_PATTERN.match(str(row.get(f"Depth {depth}", "")).strip())
            if heading is None:
                continue
            prefix = f"{ord(heading.group('letter')) - ord('A') + 1:02d}"
            expected = "".join(f"{int(part):02d}" for part in parts)
            old = row.get(SECTION_CODE_COLUMN)
            if isinstance(old, str) and prefix + old.replace("Z", "") == expected:
                result.at[index, SECTION_CODE_COLUMN] = prefix + old
            elif not isinstance(old, str) and expected == prefix:
                result.at[index, SECTION_CODE_COLUMN] = prefix
        return result
    is_appendix = _is_appendix_code(standard_code_str) or any(
        isinstance(value, str) and ALPHA_HEADING_PATTERN.match(value)
        for column in result.columns if _depth_number(column) is not None
        for value in result[column]
    )
    active = {}
    counts = {}
    codes = []
    current_code = None
    depth_columns = [column for column in result if _depth_number(column) is not None]
    for _, row in result.iterrows():
        selected = _select_heading_candidate(row, is_appendix)
        if selected is None:
            codes.append(current_code)
            continue
        selected_depth, selected_parts = selected
        selected_key = tuple(map(int, selected_parts))
        populated = [column for column in depth_columns if isinstance(row[column], str) and row[column].strip()]
        explicit = bool(populated and populated[-1] == f"Depth {selected_depth}" and len(row[populated[-1]].strip().splitlines()) == 1)
        active = {key: data for key, data in active.items() if selected_key[:len(key)] == key}
        chain = []
        for depth in range(1, selected_depth + 1):
            column = f"Depth {depth}"
            if column not in row.index:
                continue
            parts = _heading_parts(row[column], DEPTH_PATTERNS[7 - depth], is_appendix)
            key = _parts_tuple(parts)
            if key and selected_key[:len(key)] == key:
                chain.append((key, re.sub(r"\s+", " ", str(row[column])).strip()))
        for key, label in chain:
            parent_tokens = ()
            for parent in sorted(active, key=len):
                if len(parent) < len(key) and key[:len(parent)] == parent:
                    parent_tokens = active[parent]["tokens"]
            # Missing intermediate titles still retain the original numeric path.
            for part in key[len(parent_tokens):-1]:
                parent_tokens += (f"{part:02d}",)
            previous = active.get(key)
            same = previous and previous["label"] == label and previous["tokens"][:-1] == parent_tokens
            if same and not (key == selected_key and explicit):
                continue
            counter_key = (parent_tokens, key[-1])
            occurrence = counts.get(counter_key, 0)
            counts[counter_key] = occurrence + 1
            active[key] = {"tokens": parent_tokens + (f"{key[-1]:02d}" + "Z" * occurrence,), "label": label}
        current_code = "".join(active[selected_key]["tokens"])
        codes.append(current_code)
    result[SECTION_CODE_COLUMN] = codes
    return result


def _deduplicate_codes(df):
    """Mark repeated clauses and carry repeated parent-item IDs to their children."""
    if "code" not in df:
        return df
    used = set()
    active = {}
    previous_section = None
    for index in df.index:
        raw = df.at[index, "code"]
        if not isinstance(raw, str) or not raw:
            continue
        parts = raw.split("_")
        section = "_".join(parts[:2])
        if section != previous_section:
            active = {}
            previous_section = section
        for depth in range(2, len(parts)):
            parent = "_".join(parts[:depth])
            active.setdefault(parent, parent)
        parent = "_".join(parts[:-1])
        candidate = active.get(parent, parent) + "_" + parts[-1] if len(parts) > 2 else raw
        while candidate in used:
            candidate += "Z"
        active = {key: value for key, value in active.items() if not key.startswith(raw + "_")}
        active[raw] = candidate
        df.at[index, "code"] = candidate
        used.add(candidate)
    return df


def _split_embedded_circled_korean_items(text):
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
        item_text = text[match.start():end].strip()
        if item_text:
            items.append((match.group(1), item_text))
    return prefix, items


def _ensure_next_depth_column(df, depth_col):
    depth_num = _depth_number(depth_col)
    if depth_num is None:
        return df, None

    next_col = f"Depth {depth_num + 1}"
    if next_col in df.columns:
        return df, next_col

    insert_at = df.columns.get_loc("code") if "code" in df.columns else len(df.columns)
    df.insert(insert_at, next_col, pd.NA)
    return df, next_col


def _expand_embedded_circled_korean_rows(df):
    if "code" not in df.columns:
        return df

    expanded_rows = []
    existing_codes = set(df["code"].dropna().astype(str))
    depth_cols = sorted(
        [col for col in df.columns if _depth_number(col) is not None],
        key=_depth_number,
    )

    for _, row in df.iterrows():
        code = row.get("code")
        candidate_col = None
        prefix = ""
        items = []

        if isinstance(code, str) and code.strip() and len(code.split("_")) < 7:
            for col in reversed(depth_cols):
                prefix_candidate, items_candidate = _split_embedded_circled_korean_items(row.get(col))
                if prefix_candidate and items_candidate:
                    candidate_col = col
                    prefix = prefix_candidate
                    items = items_candidate
                    break

        parent_row = row.copy()
        if candidate_col is not None and prefix:
            parent_row[candidate_col] = prefix
        expanded_rows.append(parent_row)

        if candidate_col is None:
            continue

        df, next_col = _ensure_next_depth_column(df, candidate_col)
        if next_col is None:
            continue

        for marker, item_text in items:
            mapped = REVERSE_MAPPING.get(marker)
            if not mapped:
                continue

            child_code = f"{code}_{mapped}"
            if child_code in existing_codes:
                continue

            child_row = row.copy()
            if prefix:
                child_row[candidate_col] = prefix
            child_row[next_col] = item_text
            child_row["code"] = child_code
            expanded_rows.append(child_row)
            existing_codes.add(child_code)

    expanded_df = pd.DataFrame(expanded_rows)
    ordered_columns = [col for col in df.columns if col in expanded_df.columns]
    ordered_columns.extend([col for col in expanded_df.columns if col not in ordered_columns])
    return expanded_df.reindex(columns=ordered_columns).reset_index(drop=True)


def _kds335505_hot_water_child_number(row):
    text = row.get("Depth 9")
    if not isinstance(text, str):
        return None
    match = re.match(r"^([가나])\.?[^\S\r\n]+(\S+)", text.lstrip())
    if not match or match[2] != {"가": "급탕온도는", "나": "배관방식은"}[match[1]]:
        return None
    if all(
        isinstance(value := row.get(column), str) and " ".join(value.split()) == parent
        for column, parent in _KDS335505_HOT_WATER_VISITOR_PATH.items()
    ):
        return REVERSE_MAPPING[match[1]]
    return None


def standard_code(df, standard_code_str):
    from .preprocessing import _is_kds335505_quality_heading, merge_ruleunit_continuations

    standard_code_str = re.sub(r"\s+", "", standard_code_str)
    if standard_code_str == "KDS335505" and not df.empty:
        # This title is retained in preprocessing; bodyless ruleunits remain optional.
        df = df.loc[~df.apply(_is_kds335505_quality_heading, axis=1)]
    extra_item_number = _kds335505_hot_water_child_number if standard_code_str == "KDS335505" else None
    df = merge_ruleunit_continuations(df, preserve_item_row=extra_item_number)
    is_appendix = _is_appendix_code(standard_code_str)
    if is_appendix:
        df = _normalize_appendix_depth_columns(df)
    df = mark_section_occurrences(df, standard_code_str)
    df["code"] = pd.NA
    depth_columns = [column for column in df if _depth_number(column) is not None]
    
    for idx in range(len(df)):
        index_1 = None
        index_2 = None
        index_3 = None
        index_4 = None
        index_5 = None

        row = df.iloc[idx]
        extra_number = extra_item_number(row) if extra_item_number is not None else None
        selected = _select_heading_candidate(row, is_appendix)
        if selected is None:
            continue

        depth_num, num_list = selected
        flag = f"Depth {depth_num + 1}"
        
        content_code = ""
        for code in num_list:
            mapped = REVERSE_MAPPING.get(code)
            if mapped:
                content_code += mapped
        section_code = row.get(SECTION_CODE_COLUMN)
        if isinstance(section_code, str) and section_code.replace("Z", "") == content_code:
            content_code = section_code

        non_na = row[depth_columns].dropna()
        if non_na.empty: continue
        last_column = non_na.index[-1]
        
        try:
            flag_idx = df.columns.get_loc(flag)
            last_idx = df.columns.get_loc(last_column)
            data_list = [
                row[column] for column in depth_columns
                if flag_idx <= df.columns.get_loc(column) <= last_idx
                and isinstance(row[column], str)
                and not (extra_number and column == "Depth 9")
            ]
        except (KeyError, ValueError):
            continue

        for data in data_list:
            match_1 = re.match(
                rf'^(\(\d+\)|[{re.escape(PARENTHESIZED_NUMERIC_SYMBOLS)}])',
                data,
            )
            if match_1:
                index_1 = REVERSE_MAPPING.get(match_1.group(1))

            match_2 = re.match(rf'^([{re.escape(CIRCLED_NUMERIC_SYMBOLS)}\u24B6-\u24E9])', data)
            if match_2:
                index_2 = REVERSE_MAPPING.get(match_2.group(1))

            match_3 = re.match(r'^([가-하])\.\s*(.*)', data)
            if match_3:
                index_3 = REVERSE_MAPPING.get(match_3.group(1))

            match_4 = re.match(r'^\(([가-하]+)\)', data)
            if match_4:
                index_4 = REVERSE_MAPPING.get(match_4.group(1))

            match_5 = re.match(r'^([㉠-㉻㈎-㈛])', data)
            if match_5:
                index_5 = REVERSE_MAPPING.get(match_5.group(1))

        code = standard_code_str + "_" + content_code
        if index_1: code += "_" + index_1
        if index_2: code += "_" + index_2
        if index_3: code += "_" + index_3
        if index_4: code += "_" + index_4
        if index_5: code += "_" + index_5
        if extra_number: code += "_" + extra_number

        df.at[idx, "code"] = code

    df = _deduplicate_codes(df)
    return _deduplicate_codes(_expand_embedded_circled_korean_rows(df))
