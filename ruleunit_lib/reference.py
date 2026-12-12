import re
from pathlib import Path

import pandas as pd
import numpy as np
from .code_utils import ALPHA_HEADING_PATTERN, appendix_heading_parts, split_ruleunit_code, starts_with_section_reference

from .constants import (
    KOREAN_LIST_SYMBOL_SEQUENCES,
    MAPPING_DICT,
    PARENTHESIZED_NUMERIC_SYMBOLS,
    REVERSE_MAPPING,
    SYMBOLS,
    CIRCLED_NUMERIC_SYMBOLS,
    KOREAN_SYMBOLS,
)

# --- 공통 기초 숫자 추출 ---

OBJECT_NUMBER_PATTERN = r"\d+(?:\.\d+)*-\d+(?:\.\d+)*(?:\([a-zA-Z]\)|[a-zA-Z])?"


def _iter_text_cells(row):
    for cell in row:
        if isinstance(cell, str) and cell.strip():
            yield cell


def _last_text_cell(row):
    for cell in reversed(list(row)):
        if isinstance(cell, str) and cell.strip():
            return cell
    return ""


def _dedupe_keep_order(values):
    result = []
    for value in values:
        if value not in result:
            result.append(value)
    return result


def _span_overlaps(span, spans):
    start, end = span
    return any(start < other_end and other_start < end for other_start, other_end in spans)


def _object_general_matches(cell, label, used_spans):
    matches = []
    pattern = rf"{label}\s*\(?({OBJECT_NUMBER_PATTERN})\)?"
    for match in re.finditer(pattern, cell):
        if _span_overlaps(match.span(), used_spans):
            continue
        matches.append(match.group(1))
    return matches


def strip_object_reference_expressions(text, prefix="KCS"):
    if not isinstance(text, str) or not text.strip():
        return text

    cleaned = text
    patterns = [
        rf"(?:식|표|그림)\s*\(?{OBJECT_NUMBER_PATTERN}\)?\s*<key\s+(?:null|{prefix}\s+\d{{2}}\s+\d{{2}}\s+\d{{2}})\s+(?:식\s+|표\s+|그림\s+)?{OBJECT_NUMBER_PATTERN}>",
        rf"<key\s+(?:null|{prefix}\s+\d{{2}}\s+\d{{2}}\s+\d{{2}})\s+(?:식\s+|표\s+|그림\s+)?{OBJECT_NUMBER_PATTERN}>",
        rf"{prefix}\s+\d{{2}}\s+\d{{2}}\s+\d{{2}}\s*\(\s*(?:식|표|그림)\s*{OBJECT_NUMBER_PATTERN}\s*\)",
        rf"{prefix}\s+\d{{2}}\s+\d{{2}}\s+\d{{2}}(?:\s*\([^)]+\))?(?:\s*<[^>]+>)?\s*(?:의\s*)?(?:식|표|그림)\s*\(?{OBJECT_NUMBER_PATTERN}\)?",
        rf"(?:식|표|그림)\s*\(?{OBJECT_NUMBER_PATTERN}\)?",
        rf"\(\s*{OBJECT_NUMBER_PATTERN}\s*\)",
        rf"(?<![\d.]){OBJECT_NUMBER_PATTERN}(?![\d.])",
    ]
    for pattern in patterns:
        cleaned = re.sub(pattern, " ", cleaned)
    return cleaned


def strip_key_tags(text):
    if not isinstance(text, str):
        return text
    return re.sub(r"<key\s+[^>]+>", " ", text)


def extract_expression_numbers(row):
    numbers = []
    image_pattern = rf"<img[^>]*>\s*\((?P<number>{OBJECT_NUMBER_PATTERN})\)"
    text_formula_pattern = (
        rf"<(?!/?(?:a|br|caption|col|div|hr|img|key|p|span|table|tbody|td|th|thead|tr)\b)"
        rf"[^<>]{{2,1200}}>\s*\((?P<number>{OBJECT_NUMBER_PATTERN})\)"
    )
    for cell in _iter_text_cells(row):
        numbers.extend(match.group("number") for match in re.finditer(image_pattern, cell))
        numbers.extend(match.group("number") for match in re.finditer(text_formula_pattern, cell))
    return _dedupe_keep_order(numbers)

def extract_table_numbers(row):
    numbers = []
    caption_pattern = rf"(?:<caption[^>]*>.*?|(?:^|\n)\s*)표\s*(?P<number>{OBJECT_NUMBER_PATTERN})"
    table_after_pattern = rf"표\s*(?P<number>{OBJECT_NUMBER_PATTERN})(?:(?!표\s*{OBJECT_NUMBER_PATTERN}).){{0,600}}?<table"
    for cell in _iter_text_cells(row):
        numbers.extend(match.group("number") for match in re.finditer(caption_pattern, cell, flags=re.DOTALL))
        numbers.extend(match.group("number") for match in re.finditer(table_after_pattern, cell, flags=re.DOTALL))
    return _dedupe_keep_order(numbers)

def extract_img_numbers(row):
    numbers = []
    pattern = rf"(?:^|\n|>)\s*그림\s*(?P<number>{OBJECT_NUMBER_PATTERN})(?!\s*참조)"
    for cell in _iter_text_cells(row):
        numbers.extend(match.group("number") for match in re.finditer(pattern, cell))
    return _dedupe_keep_order(numbers)

# --- 개별 참조 매핑 (KCS/KDS 범용) ---

def extract_expression_refs(row, prefix="KCS"):
    results = []
    used_spans = []
    depth_cells = {col: row[col] for col in row.index if "depth" in col.lower()}
    cell = next((depth_cells[col] for col in reversed(list(depth_cells)) if isinstance(depth_cells[col], str) and depth_cells[col].strip()), "")
    if not cell: return results

    key_pattern = rf"식\s*\(?(?P<label>{OBJECT_NUMBER_PATTERN})\)?\s*<key\s+(?P<standard>null|{prefix}\s+\d{{2}}\s+\d{{2}}\s+\d{{2}})\s+(?P<number>{OBJECT_NUMBER_PATTERN})>"
    for match in re.finditer(key_pattern, cell):
        used_spans.append(match.span())
        standard = match.group("standard")
        number = match.group("number")
        results.append(number if standard.lower() == "null" else f"{standard.strip()} {number}")

    explicit_pattern = rf"{prefix}\s+(\d{{2}}\s+\d{{2}}\s+\d{{2}})(?:\s*\(\s*식\s*({OBJECT_NUMBER_PATTERN})\s*\)|\s*(?:의\s*)?식\s*\(?({OBJECT_NUMBER_PATTERN})\)?)"
    for match in re.finditer(explicit_pattern, cell):
        used_spans.append(match.span())
        groups = match.groups()
        K = groups[0]
        number = next(value for value in groups[1:] if value)
        results.append(f"{prefix} {K.strip()} {number}")

    general_matches = _object_general_matches(cell, "식", used_spans)
    for number in row.get('expression numbers', []):
        if number in general_matches: general_matches.remove(number)
    results.extend(general_matches)
    return _dedupe_keep_order(results)

def extract_table_ref(row, prefix="KCS"):
    results = []
    used_spans = []
    depth_cells = {c: row[c] for c in row.index if "depth" in c.lower()}
    cell = next((depth_cells[c] for c in reversed(list(depth_cells)) if isinstance(depth_cells[c], str) and depth_cells[c].strip()), "")
    if not cell: return results

    # key 매핑 1
    key_pat1 = rf"표\s*\(?(?P<label>{OBJECT_NUMBER_PATTERN})\)?\s*<key\s+(?P<standard>null|{prefix}\s+\d{{2}}\s+\d{{2}}\s+\d{{2}})\s+(?P<number>{OBJECT_NUMBER_PATTERN})>"
    for match in re.finditer(key_pat1, cell):
        used_spans.append(match.span())
        standard = match.group("standard")
        number = match.group("number")
        results.append(number if standard.lower() == "null" else f"{standard.strip()} {number}")
    # key 매핑 2
    key_pat2 = rf"<key\s+({prefix}\s+\d{{2}}\s+\d{{2}}\s+\d{{2}})\s+표\s*({OBJECT_NUMBER_PATTERN})>"
    for match in re.finditer(key_pat2, cell):
        used_spans.append(match.span())
        K, number = match.groups()
        results.append(f"{K.strip()} {number}")

    # 명시적 매핑
    explicit_pat1 = rf"{prefix}\s+(\d{{2}}\s+\d{{2}}\s+\d{{2}})(?:\s*\(\s*표\s*({OBJECT_NUMBER_PATTERN})\s*\)|\s*(?:의)?\s*표\s*\(?({OBJECT_NUMBER_PATTERN})\)?)"
    for match in re.finditer(explicit_pat1, cell):
        used_spans.append(match.span())
        groups = match.groups()
        K = groups[0]
        number = next(value for value in groups[1:] if value)
        results.append(f"{prefix} {K.strip()} {number}")
    explicit_pat2 = rf"{prefix}\s+(\d{{2}}\s+\d{{2}}\s+\d{{2}})(?:\s*\([^)]+\))?(?:\s*<[^>]+>)?\s*의\s*표\s*({OBJECT_NUMBER_PATTERN})"
    for match in re.finditer(explicit_pat2, cell):
        used_spans.append(match.span())
        K, number = match.groups()
        results.append(f"{prefix} {K.strip()} {number}")

    general_matches = _object_general_matches(cell, "표", used_spans)
    for number in row.get('table numbers', []):
        if number in general_matches: general_matches.remove(number)
    results.extend(general_matches)
    return _dedupe_keep_order(results)

def extract_img_ref(row, prefix="KCS"):
    results = []
    used_spans = []
    depth_cells = {col: row[col] for col in row.index if "depth" in col.lower()}
    cell = next((depth_cells[c] for c in reversed(list(depth_cells)) if isinstance(depth_cells[c], str) and depth_cells[c].strip()), "")
    if not cell: return results

    key_pat1 = rf"그림\s*\(?(?P<label>{OBJECT_NUMBER_PATTERN})\)?\s*<key\s+(?P<standard>null|{prefix}\s+\d{{2}}\s+\d{{2}}\s+\d{{2}})\s+(?P<number>{OBJECT_NUMBER_PATTERN})>"
    for match in re.finditer(key_pat1, cell):
        used_spans.append(match.span())
        standard = match.group("standard")
        number = match.group("number")
        results.append(number if standard.lower() == "null" else f"{standard.strip()} {number}")
    key_pat2 = rf"<key\s+(null|{prefix}\s+\d{{2}}\s+\d{{2}}\s+\d{{2}})\s+그림\s+({OBJECT_NUMBER_PATTERN})>"
    for match in re.finditer(key_pat2, cell):
        used_spans.append(match.span())
        K, number = match.groups()
        results.append(number if K.lower() == "null" else f"{K.strip()} {number}")

    explicit_pattern = rf"{prefix}\s+(\d{{2}}\s+\d{{2}}\s+\d{{2}})(?:\s*\(\s*그림\s*({OBJECT_NUMBER_PATTERN})\s*\)|\s*(?:의\s*)?그림\s*\(?({OBJECT_NUMBER_PATTERN})\)?)"
    for match in re.finditer(explicit_pattern, cell):
        used_spans.append(match.span())
        groups = match.groups()
        K = groups[0]
        number = next(value for value in groups[1:] if value)
        results.append(f"{prefix} {K.strip()} {number}")

    general_matches = _object_general_matches(cell, "그림", used_spans)
    for number in row.get('img numbers', []):
        if number in general_matches: general_matches.remove(number)
    results.extend(general_matches)
    return _dedupe_keep_order(results)

# --- 문서 참조 정규화 및 확장 (원본 로직 완벽 복구) ---

APPENDIX_REGEX = r"\(부록\d*\)"
CIRCLED_NUMERIC_RE = rf"[{re.escape(CIRCLED_NUMERIC_SYMBOLS)}]"
PARENTHESIZED_NUMERIC_RE = rf"[{re.escape(PARENTHESIZED_NUMERIC_SYMBOLS)}]"
KOREAN_LIST_RE = r"[㉠-㉻㈎-㈛]"
REF_TOKEN_RE = rf"\(\d+\)|{PARENTHESIZED_NUMERIC_RE}|{CIRCLED_NUMERIC_RE}|{KOREAN_LIST_RE}|[가-힣]\.|[가-힣]|\([가-힣]\)"
APPENDIX_ALPHA_SUFFIX_TOKEN_RE = rf"\(\d+\)|{PARENTHESIZED_NUMERIC_RE}|{CIRCLED_NUMERIC_RE}|{KOREAN_LIST_RE}|[가-힣]\.|\([가-힣]\)"
APPENDIX_ALPHA_REF_RE = re.compile(
    rf"(?<![A-Za-z0-9])(?P<letter>[A-Z])\.(?P<tail>\d+(?:\.\d+)*)(?![\d.-])"
    rf"(?P<suffix>(?:\s*(?:{APPENDIX_ALPHA_SUFFIX_TOKEN_RE}))*)"
)
APPENDIX_ALPHA_EQUATION_RE = re.compile(
    r"(?<![A-Za-z0-9])[A-Z]\.\d+(?:\.\d+)*-\d+(?:\([a-zA-Z]\)|[a-zA-Z])?"
)


def _format_standard_with_spaces(standard, prefix):
    match = re.match(rf"({prefix})(\d{{2}})(\d{{2}})(\d{{2}})", str(standard))
    if not match:
        return str(standard)
    _, g1, g2, g3 = match.groups()
    return f"{prefix} {g1} {g2} {g3}"


def _standard_numbering_from_code(code, prefix):
    normalized = re.sub(APPENDIX_REGEX, "", str(code))
    match = re.match(rf"{prefix}\d{{6}}", normalized)
    return match.group(0) if match else ""


def normalize_ref_code(full_ref: str, prefix="KCS", *, source_code=None, source_alpha_letter=None) -> str:
    # KCS/KDS 범용 정규화
    match = re.match(
        rf"(?P<appendix>{APPENDIX_REGEX})?{prefix}\s*(\d{{2}})\s*(\d{{2}})\s*(\d{{2}})"
        rf"(?:\s+((?:[A-Z]\.)?\d+(?:\.\d+)*))?(.*)",
        full_ref,
    )
    if not match: return full_ref
    appendix, g1, g2, g3, item, suffix = match.groups()
    if item and re.match(r"^[A-Z]\.", item):
        letter, item = item.split(".", 1)
        same_document = source_code and _standard_numbering_from_code(source_code, prefix) == f"{prefix}{g1}{g2}{g3}"
        source_appendix = re.match(APPENDIX_REGEX, str(source_code)) if same_document else None
        appendix = appendix or (source_appendix.group(0) if source_appendix else "(부록)")
        item = ".".join(appendix_heading_parts(letter, item))
    base = f"{appendix}{prefix}{g1}{g2}{g3}" if appendix else f"{prefix}{g1}{g2}{g3}"
    section = "_" + ''.join([f"{int(p):02}" for p in item.split('.') if p.strip()]) if item else ""
    extras = [REVERSE_MAPPING[tok] for tok in re.findall(REF_TOKEN_RE, suffix) if tok in REVERSE_MAPPING]
    return base + section + ''.join(f"_{e}" for e in extras)

def expand_dot_range(start, end):
    def to_tuple(s): return tuple(map(int, s.split('.')))
    def to_str(t): return '.'.join(map(str, t))
    st, et = to_tuple(start), to_tuple(end)
    res, curr = [], list(st)
    while curr <= list(et):
        res.append(to_str(curr))
        for i in reversed(range(len(curr))):
            curr[i] += 1
            if curr[i] <= et[i]: break
            curr[i] = 0
            if i == 0: return res
    return res

def extract_full_expression_with_brackets(text, prefix="KCS"):
    pattern = rf'((?:{APPENDIX_REGEX})?{prefix}\s+\d{{2}}\s+\d{{2}}\s+\d{{2}})(?:>)?\s*\('
    results, remaining, to_remove = [], text, []
    for m in re.finditer(pattern, text):
        start, stack, end = m.end() - 1, 1, m.end()
        while end < len(text) and stack > 0:
            if text[end] == '(': stack += 1
            elif text[end] == ')': stack -= 1
            end += 1
        if stack == 0:
            results.append(f"{m.group(1)} {text[start + 1:end - 1]}")
            to_remove.append(text[m.start():end])
    for part in to_remove: remaining = remaining.replace(part, "")
    return results, remaining.strip()

def split_refs_separate_extended(exprs, prefix="KCS"):
    res = []
    for expr in exprs:
        exp = expr.strip()
        m = re.match(rf'((?:{APPENDIX_REGEX})?{prefix}\s+\d{{2}}\s+\d{{2}}\s+\d{{2}})\s+(([\d.]+)(\([^)]+\))?({CIRCLED_NUMERIC_RE})?(\([가-힣]\))?)', exp)
        if m:
            pref, full, dot, p_num, circ, p_kor = m.groups()
            p_num, circ, p_kor = p_num or "", circ or "", p_kor or ""
            suffix = expr[len(f"{pref} {full}"):].strip()
            res.append(f"{pref} {full}")
            for part in re.split(r'\s*(?:,|및|또는|과|와)\s*', suffix):
                if not part.strip(): continue
                if re.fullmatch(CIRCLED_NUMERIC_RE, part): res.append(f"{pref} {dot}{p_num}{part}")
                elif re.fullmatch(r'\(\d+\)', part): res.append(f"{pref} {dot}{part}")
                elif re.fullmatch(r'\([가-힣]\)', part): res.append(f"{pref} {dot}{p_num}{circ}{part}")
                else: res.append(f"{pref} {full}{part}")
        else: res.append(expr)
    return res

def expand_all_ranges(exprs, prefix="KCS"):
    res = []
    for expr in exprs:
        skip = False
        m1 = re.match(rf'^({prefix}\s+\d{{2}}\s+\d{{2}}\s+\d{{2}})\s+(\d+(?:\.\d+)+)\s*(~|∼|에서|부터)\s*(\d+(?:\.\d+)+)$', expr)
        if m1:
            p, s, _, e = m1.groups()
            for d in expand_dot_range(s, e): res.append(f"{p} {d}")
            skip = True
        if not skip:
            m2 = re.match(rf'^({prefix}\s+\d{{2}}\s+\d{{2}}\s+\d{{2}})\s+([\d.]+)\((\d+)\)\s*(~|∼|에서|부터)\s*\((\d+)\)$', expr)
            if m2:
                p, d, s, _, e = m2.groups()
                for n in range(int(s), int(e) + 1): res.append(f"{p} {d}({n})")
                skip = True
        if not skip: res.append(expr)
    return res

def extract_single_items(text):
    item_token = rf"(?:\([^)]+\)|{CIRCLED_NUMERIC_RE}|{KOREAN_LIST_RE}|[가-힣]\.|\([가-힣]\))"
    pattern = rf'(?<!\d)(\d+(?:\.\d+)+(?:의)?(?:(?:\s*{item_token}(?:의)?)+)+(?:\s*(?:,|및|또는|에서|부터|와|과|~|∼)\s*{item_token}(?:의)?)*)'
    matches = list(re.finditer(pattern, text))
    res = [m.group(0).strip() for m in reversed(matches)]
    cleaned = text
    for m in reversed(matches): cleaned = cleaned[:m.start()] + cleaned[m.end():]
    return res, cleaned.strip()

def extract_individual_items(text):
    sep = r"(?:에서|부터|~|∼|,|및|또는|과|와)"
    dot_ref = r"(?<![\d.-])\d+(?:\.\d+)+(?![\d.-])"
    # 단독 항목 마커는 본문 목록 시작과 구분이 불가능해서 대량 오매핑을 만든다.
    # 예: "... 제출하여야 한다. ① 에너지 ..."의 ①은 참조가 아니라 현 행의 내용이다.
    pattern = rf'(\(\d+\)\s*의\s*{CIRCLED_NUMERIC_RE}\s*{sep}\s*{CIRCLED_NUMERIC_RE}|\(\d+\)\s*{CIRCLED_NUMERIC_RE}\s*{sep}\s*{CIRCLED_NUMERIC_RE}|\(\d+\)\s*의\s*{CIRCLED_NUMERIC_RE}|\(\d+\)\s*{CIRCLED_NUMERIC_RE}|{CIRCLED_NUMERIC_RE}\s*의\s*\([가-힣]\)|{CIRCLED_NUMERIC_RE}\s*\([가-힣]\)\s*{sep}\s*\([가-힣]\)|\([가-힣]\)\s*{KOREAN_LIST_RE}\s*{sep}\s*{KOREAN_LIST_RE}|\([가-힣]\)\s*{KOREAN_LIST_RE}|\([가-힣]\)\s*의\([가-힣].\)|\(\d+\)\s*{sep}\s*\(\d+\)|\([가-힣]\)\s*{sep}\s*\([가-힣]\)|{CIRCLED_NUMERIC_RE}\s*{sep}\s*{CIRCLED_NUMERIC_RE}|{KOREAN_LIST_RE}\s*{sep}\s*{KOREAN_LIST_RE}|{dot_ref}\s*{sep}\s*{dot_ref}|{dot_ref})'
    return [m.group(0).strip() for m in re.finditer(pattern, text) if m.group(0).strip()]

def _expand_korean_list_symbol_range(start, end):
    for sequence in KOREAN_LIST_SYMBOL_SEQUENCES:
        if start in sequence and end in sequence:
            return [sequence[i] for i in range(sequence.index(start), sequence.index(end) + 1)]
    return []


def expand_individual_range_refs(exprs):
    res, circled, kor = [], SYMBOLS, KOREAN_SYMBOLS
    for e in exprs:
        m1 = re.match(rf'^({CIRCLED_NUMERIC_RE})\s*(?:~|∼|부터|에서)\s*({CIRCLED_NUMERIC_RE})(?:까지)?$', e)
        if m1:
            start, end = (int(REVERSE_MAPPING[token]) for token in m1.groups())
            if start <= end:
                res.extend(circled[number - 1] for number in range(start, end + 1))
            else:
                res.append(e)
            continue
        m2 = re.match(r'^\(([가-힣])\)\s*(?:~|∼|부터|에서)\s*\(([가-힣])\)(?:까지)?$', e)
        if m2: res.extend([f'({k})' for k in kor[kor.index(m2.group(1)):kor.index(m2.group(2)) + 1]]); continue
        m3 = re.match(r'^\((\d+)\)\s*(?:~|∼|부터|에서)\s*\((\d+)\)(?:까지)?$', e)
        if m3: res.extend([f'({n})' for n in range(int(m3.group(1)), int(m3.group(2)) + 1)]); continue
        m4 = re.match(rf'^({KOREAN_LIST_RE})\s*(?:~|∼|부터|에서)\s*({KOREAN_LIST_RE})(?:까지)?$', e)
        if m4:
            expanded = _expand_korean_list_symbol_range(m4.group(1), m4.group(2))
            if expanded:
                res.extend(expanded)
                continue
        m5 = re.match(rf'^(\([가-힣]\))\s*({KOREAN_LIST_RE})\s*(?:~|∼|부터|에서)\s*({KOREAN_LIST_RE})(?:까지)?$', e)
        if m5:
            prefix, start, end = m5.groups()
            expanded = _expand_korean_list_symbol_range(start, end)
            if expanded:
                res.extend([f"{prefix}{symbol}" for symbol in expanded])
                continue
        m6 = re.match(r'^(\d+(?:\.\d+)+)\s*(,|및|또는|과|와)\s*(\d+(?:\.\d+)+)$', e)
        if m6:
            start, _, end = m6.groups()
            res.extend([start, end])
            continue
        m7 = re.match(r'^(\d+(?:\.\d+)+)\s*(~|∼|부터|에서)\s*(\d+(?:\.\d+)+)(?:까지)?$', e)
        if m7:
            start, _, end = m7.groups()
            res.extend(expand_dot_range(start, end))
            continue
        res.append(e)
    return res

def has_double_zero_segment(s):
    match = re.search(r'_(\d+)(?:_|$)', s)
    if not match: return False
    number = match.group(1)
    segments = [number[i:i+2] for i in range(0, len(number), 2)]
    return "00" in segments

def strip_leading_item_number(text):
    if not isinstance(text, str):
        return text

    cleaned = text.strip()
    leading_patterns = [
        r'^\s*\d+(?:\.\d+){0,9}\.?\s+',
        r'^\s*\(\d{1,3}\)\s*',
        rf'^\s*{PARENTHESIZED_NUMERIC_RE}\s*',
        rf'^\s*{CIRCLED_NUMERIC_RE}\s*',
        rf'^\s*{KOREAN_LIST_RE}\s*',
        r'^\s*[가-힣]\.\s*',
        r'^\s*\([가-힣]\)\s*',
    ]

    changed = True
    while changed:
        changed = False
        if starts_with_section_reference(cleaned):
            break
        for pattern in leading_patterns:
            updated = re.sub(pattern, '', cleaned, count=1)
            if updated != cleaned:
                cleaned = updated.lstrip()
                changed = True
                break

    return cleaned


def _appendix_source_alpha_heading(code, prefix="KCS", source_alpha_letter=None):
    if not isinstance(code, str):
        return ""

    appendix_match = re.match(r"\(부록(?P<number>\d*)\)", code)
    if not appendix_match:
        return ""

    parsed = split_ruleunit_code(code)
    if parsed is None or not parsed["sections"]:
        return ""
    parts = [str(int(token.rstrip("Z"))) for token in parsed["sections"]]
    letter_index = int(parts[0])
    if not 1 <= letter_index <= 26:
        return ""
    letter = source_alpha_letter or chr(ord("A") + letter_index - 1)
    if letter_index != ord(letter) - ord("A") + 1:
        return ""
    parts = parts[1:]
    return ".".join([letter] + parts)


def strip_leading_appendix_alpha_heading(text, code=None, prefix="KCS", source_alpha_letter=None):
    if not isinstance(text, str):
        return text

    stripped = text.strip()
    match = re.match(r"^\s*(?P<heading>[A-Z](?:\.\d+)*)\.?\s+", stripped)
    if not match:
        return stripped

    source_heading = _appendix_source_alpha_heading(code, prefix, source_alpha_letter)
    if source_heading and match.group("heading") != source_heading:
        return stripped

    return stripped[match.end():].lstrip()


def extract_full_appendix_alpha_refs(text, prefix="KCS"):
    """Consume qualified alphabetic references before resolving local sections."""
    pattern = re.compile(
        rf"(?:{APPENDIX_REGEX})?{prefix}\s*\d{{2}}\s*\d{{2}}\s*\d{{2}}\s+"
        + APPENDIX_ALPHA_REF_RE.pattern
    )
    matches = list(pattern.finditer(text))
    refs = [match.group(0) for match in matches]
    cleaned = text
    for match in reversed(matches):
        cleaned = cleaned[:match.start()] + cleaned[match.end():]
    return refs, cleaned.strip()


def extract_appendix_alpha_refs(text, code, prefix="KCS", source_alpha_letter=None):
    if (
        not isinstance(text, str)
        or not isinstance(code, str)
        or not re.match(rf"{APPENDIX_REGEX}{prefix}\d{{6}}", code)
    ):
        return [], text

    standard = _standard_numbering_from_code(code, prefix)
    if not standard:
        return [], text

    refs = []
    spans = []
    standard_with_spaces = _format_standard_with_spaces(standard, prefix)
    for match in APPENDIX_ALPHA_REF_RE.finditer(text):
        letter = match.group("letter")
        tail = match.group("tail")
        suffix = match.group("suffix") or ""
        appendix_label = re.match(APPENDIX_REGEX, code).group(0)
        tail = ".".join(appendix_heading_parts(letter, tail))
        refs.append(f"{appendix_label}{standard_with_spaces} {tail}{suffix}")
        spans.append(match.span())

    cleaned = text
    for start, end in reversed(spans):
        cleaned = cleaned[:start] + cleaned[end:]

    return refs, cleaned.strip()


def strip_appendix_alpha_equation_refs(text):
    if not isinstance(text, str):
        return text
    return APPENDIX_ALPHA_EQUATION_RE.sub("", text)


def normalize_relative_item_ref(source_code, token):
    if not isinstance(source_code, str) or not isinstance(token, str):
        return None
    if re.search(r"\d+\.\d+", token):
        return None

    tokens = re.findall(REF_TOKEN_RE, token)
    if not tokens:
        return None
    if any(t not in REVERSE_MAPPING for t in tokens):
        return None

    leftover = re.sub(REF_TOKEN_RE, "", token).strip()
    if leftover:
        return None

    return source_code + "".join(f"_{REVERSE_MAPPING[t]}" for t in tokens)


def extract_doc_ref(text, code, prefix="KCS", source_alpha_letter=None):
    if not isinstance(code, str) or not re.match(rf'(?:{APPENDIX_REGEX})?{prefix}\d{{6}}', code): return []
    numbering = re.match(rf'(?:{APPENDIX_REGEX})?{prefix}\d{{6}}', code).group(0)
    text = strip_leading_item_number(text)
    text = strip_object_reference_expressions(text, prefix)
    if re.match(rf"{APPENDIX_REGEX}{prefix}\d{{6}}", code):
        text = strip_leading_appendix_alpha_heading(text, code, prefix, source_alpha_letter)
    
    qualified_alpha, rem = extract_full_appendix_alpha_refs(text, prefix)
    full, rem = extract_full_expression_with_brackets(rem, prefix)
    full = qualified_alpha + full
    full = expand_all_ranges(split_refs_separate_extended(full, prefix), prefix)

    appendix_alpha, rem = extract_appendix_alpha_refs(rem, code, prefix, source_alpha_letter)
    rem = strip_appendix_alpha_equation_refs(rem)
    rem = strip_key_tags(rem)
    
    single, rem = extract_single_items(rem)
    single = [f"{numbering} {s.replace('의','')}" for s in single]
    
    indiv = expand_individual_range_refs(extract_individual_items(rem))
    relative_indiv = []
    absolute_indiv = []
    for item in indiv:
        relative_ref = normalize_relative_item_ref(code, item)
        if relative_ref:
            relative_indiv.append(relative_ref)
        else:
            absolute_indiv.append(f"{numbering} {item}")
    
    final = set([normalize_ref_code(r, prefix, source_code=code, source_alpha_letter=source_alpha_letter) for r in (full + appendix_alpha + single + absolute_indiv)])
    final.update(relative_indiv)
    return [r for r in final if not has_double_zero_segment(r)]


def get_last_depth_cell(row):
    depth_cells = {col: row[col] for col in row.index if "depth" in col.lower()}
    for col in reversed(list(depth_cells)):
        cell = depth_cells[col]
        if isinstance(cell, str) and cell.strip():
            return cell
    return ""


def _heading_parts(text, is_appendix=False):
    if not isinstance(text, str) or starts_with_section_reference(text):
        return None

    normalized = re.sub(r"\s+", " ", text).strip()
    if is_appendix:
        alpha_match = ALPHA_HEADING_PATTERN.match(normalized)
        if alpha_match:
            letter_index = ord(alpha_match.group("letter")) - ord("A") + 1
            parts = [letter_index]
            tail = alpha_match.group("tail")
            if tail:
                parts.extend(int(part) for part in tail.split("."))
            return tuple(parts)

    numeric_match = re.match(r"^(\d+(?:\.\d+){0,9})\.?\s+", normalized)
    if numeric_match:
        return tuple(int(part) for part in numeric_match.group(1).split("."))

    return None


def _is_child_heading(parent_parts, child_parts):
    return (
        parent_parts is None
        or (
            len(child_parts) > len(parent_parts)
            and child_parts[:len(parent_parts)] == parent_parts
        )
    )


def enrich_reference_dataframe(df, prefix="KCS"):
    enriched = df.copy()
    enriched["expression numbers"] = enriched.apply(extract_expression_numbers, axis=1)
    enriched["table numbers"] = enriched.apply(extract_table_numbers, axis=1)
    enriched["img numbers"] = enriched.apply(extract_img_numbers, axis=1)
    enriched["expression ref"] = enriched.apply(lambda r: extract_expression_refs(r, prefix), axis=1)
    enriched["table ref"] = enriched.apply(lambda r: extract_table_ref(r, prefix), axis=1)
    enriched["img ref"] = enriched.apply(lambda r: extract_img_ref(r, prefix), axis=1)

    if "document ref" not in enriched.columns:
        enriched["document ref"] = [[] for _ in range(len(enriched))]

    for index, row in enriched.iterrows():
        code = row.get("code")
        if isinstance(code, str) and "부록" in code:
            code = code.replace("부록", "부록")
            enriched.at[index, "code"] = code
        alpha_letter = None
        if isinstance(code, str) and re.match(APPENDIX_REGEX, code):
            for column in row.index:
                if re.fullmatch(r"Depth\s+\d+", str(column)) and isinstance(row[column], str):
                    heading = ALPHA_HEADING_PATTERN.match(row[column].strip())
                    if heading:
                        alpha_letter = heading.group(1)
                        break
        _, content = _split_row_description_content(row)
        enriched.at[index, "document ref"] = extract_doc_ref(content, code, prefix, alpha_letter)

    return enriched


def _split_row_description_content(row):
    description, content = [], []
    previous_parts = None
    body_started = False
    code = row.get("code")
    parsed = split_ruleunit_code(code)
    sections = tuple(int(token.rstrip("Z")) for token in parsed["sections"]) if parsed else None
    is_appendix = bool(parsed and parsed["appendix_tag"])
    columns = sorted(
        (column for column in row.index if re.fullmatch(r"Depth\s+\d+", str(column))),
        key=lambda column: int(column.split()[-1]),
    )
    for column in columns:
        text = row.get(column)
        if not isinstance(text, str) or not text.strip() or text.strip().lower() in {"nan", "none", "<na>"}:
            continue
        lines = text.strip().splitlines()
        heading = lines[0].strip()
        parts = _heading_parts(heading, is_appendix)
        matches_code = sections is None or (parts and sections[:len(parts)] == parts)
        if not body_started and parts and matches_code and _is_child_heading(previous_parts, parts):
            description.append(heading)
            previous_parts = parts
            # A structural cell may contain both its title and subsequent prose.
            if len(lines) > 1 and any(line.strip() for line in lines[1:]):
                content.append("\n".join(lines[1:]).strip())
        else:
            content.append(text.strip())
            body_started = True
    return "\n".join(description), "\n".join(content)


def build_reference_output_dataframe(df):
    data = []

    for _, row in df.iterrows():
        code = row.get("code")
        if pd.isna(code):
            continue

        code_index = df.columns.get_loc("code")
        after_code_columns = df.columns[code_index + 1:]
        description, content = _split_row_description_content(row)

        row_data = {
            "description": description,
            "content": content,
            "code": code,
        }
        for col in after_code_columns:
            row_data[col] = row.get(col, None)
        data.append(row_data)

    return pd.DataFrame(data)


NUMBER_COLUMNS = ["expression numbers", "table numbers", "img numbers"]
OBJECT_REF_SPECS = {
    "expression ref": ("expression", "expression numbers"),
    "table ref": ("table", "table numbers"),
    "img ref": ("img", "img numbers"),
}


def _code_hierarchy_key(code):
    parsed = split_ruleunit_code(code)
    if parsed is None:
        return None
    base = parsed["standard"] + ("_" + parsed["appendix_tag"] if parsed["appendix_tag"] else "")
    return base, parsed["sections"], parsed["items"]


def _nearest_child_codes(ref, code_list):
    ref_key = _code_hierarchy_key(ref)
    if not ref_key:
        return [code for code in code_list if isinstance(code, str) and code.startswith(ref)]

    ref_base, ref_sections, ref_items = ref_key
    grouped = {}
    for code in code_list:
        code_key = _code_hierarchy_key(code)
        if not code_key:
            continue
        code_base, code_sections, code_items = code_key
        if code_base != ref_base:
            continue

        if ref_items:
            if code_sections != ref_sections:
                continue
            if len(code_items) <= len(ref_items):
                continue
            if code_items[:len(ref_items)] != ref_items:
                continue
            branch = ("item", code_items[:len(ref_items) + 1])
        elif code_sections == ref_sections and code_items:
            branch = ("item", code_items[:1])
        elif len(code_sections) > len(ref_sections) and code_sections[:len(ref_sections)] == ref_sections:
            branch = ("section", code_sections[:len(ref_sections) + 1])
        else:
            continue

        current_depth, current_codes = grouped.get(branch, (None, []))
        depth = len(code_sections) + len(code_items)
        if current_depth is None or depth < current_depth:
            grouped[branch] = (depth, [code])
        elif depth == current_depth:
            current_codes.append(code)

    selected = []
    for _, codes in grouped.values():
        for code in codes:
            if code not in selected:
                selected.append(code)
    return selected


def expand_ref_to_existing_codes(ref, code_list):
    if not isinstance(ref, str) or not ref.strip():
        return []
    if ref in code_list:
        return [ref]
    return _nearest_child_codes(ref, code_list)


def _as_list(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return []


def _standard_key_from_code(code, prefix):
    if not isinstance(code, str):
        return ""

    parsed = split_ruleunit_code(code)
    if parsed is None or not parsed["standard"].startswith(prefix):
        return ""
    return parsed["standard"] + ("_" + parsed["appendix_tag"] if parsed["appendix_tag"] else "")


def _parse_object_ref(ref, source_code, prefix):
    if not isinstance(ref, str) or not ref.strip():
        return None

    text = ref.strip()
    explicit_pattern = re.compile(
        rf"(?P<appendix>{APPENDIX_REGEX})?{prefix}\s*(?P<g1>\d{{2}})\s*(?P<g2>\d{{2}})\s*(?P<g3>\d{{2}})"
        rf"\s+(?P<number>{OBJECT_NUMBER_PATTERN})"
    )
    explicit_match = explicit_pattern.search(text)
    if explicit_match:
        appendix = explicit_match.group("appendix") or ""
        standard_key = (
            f"{appendix}{prefix}"
            f"{explicit_match.group('g1')}{explicit_match.group('g2')}{explicit_match.group('g3')}"
        )
        return _standard_key_from_code(standard_key, prefix), explicit_match.group("number")

    number_match = re.search(rf"(?P<number>{OBJECT_NUMBER_PATTERN})", text)
    if not number_match:
        return None

    standard_key = _standard_key_from_code(source_code, prefix)
    if not standard_key:
        return None
    return standard_key, number_match.group("number")


def build_object_code_index(df, prefix):
    index = {}
    for _, row in df.iterrows():
        code = row.get("code")
        standard_key = _standard_key_from_code(code, prefix)
        if not standard_key:
            continue

        for _, (kind, number_col) in OBJECT_REF_SPECS.items():
            for number in _as_list(row.get(number_col)):
                if not isinstance(number, str) or not number.strip():
                    continue
                key = (kind, standard_key, number.strip())
                index.setdefault(key, [])
                if code not in index[key]:
                    index[key].append(code)
    return index


def filter_reference_lists_to_existing_codes(df, code_set, object_code_index=None, prefix="KCS"):
    filtered = df.copy()
    code_list = sorted(code_set)

    def filter_refs(row):
        refs = row.get("document ref")
        source_code = row.get("code")
        if isinstance(refs, np.ndarray):
            refs = refs.tolist()
        elif not isinstance(refs, list):
            return []

        valid_refs = []
        for ref in refs:
            for matched_ref in expand_ref_to_existing_codes(ref, code_list):
                if matched_ref != source_code and matched_ref not in valid_refs:
                    valid_refs.append(matched_ref)
        return valid_refs

    if "document ref" in filtered.columns:
        filtered["document ref"] = filtered.apply(filter_refs, axis=1)

    object_code_index = object_code_index or {}

    def filter_object_refs(row, ref_col, kind):
        source_code = row.get("code")
        refs = _as_list(row.get(ref_col))
        valid_refs = []
        for ref in refs:
            parsed_ref = _parse_object_ref(ref, source_code, prefix)
            if not parsed_ref:
                continue
            standard_key, number = parsed_ref
            for matched_ref in object_code_index.get((kind, standard_key, number), []):
                if matched_ref != source_code and matched_ref not in valid_refs:
                    valid_refs.append(matched_ref)
        return valid_refs

    for ref_col, (kind, _) in OBJECT_REF_SPECS.items():
        if ref_col in filtered.columns:
            filtered[ref_col] = filtered.apply(lambda row, col=ref_col, k=kind: filter_object_refs(row, col, k), axis=1)

    return filtered


def drop_number_columns(df):
    return df.drop(columns=[col for col in NUMBER_COLUMNS if col in df.columns])


def write_parquet_atomic(df, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(f"{output_path.stem}.__tmp__{output_path.suffix}")
    df.to_parquet(temp_path, index=False)
    try:
        temp_path.replace(output_path)
    except PermissionError:
        backup_path = output_path.with_name(f"{output_path.stem}.bak{output_path.suffix}")
        try:
            if output_path.exists():
                output_path.replace(backup_path)
            temp_path.replace(output_path)
        except PermissionError:
            updated_path = output_path.with_name(f"{output_path.stem}_updated{output_path.suffix}")
            temp_path.replace(updated_path)
            print(f"Could not replace locked file: {output_path}. Saved updated output to: {updated_path}")


def unlink_stale_file(path):
    try:
        path.unlink()
    except PermissionError:
        print(f"Could not remove locked stale file: {path}. It will be overwritten or an _updated file will be written.")


def run_reference_pipeline(input_dir, temp_dir, output_dir, prefix="KCS", merged_output_path=None):
    input_dir = Path(input_dir)
    temp_dir = Path(temp_dir)
    output_dir = Path(output_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    for stale_file in temp_dir.glob("*.parquet"):
        unlink_stale_file(stale_file)
    for stale_file in output_dir.glob("*.parquet"):
        unlink_stale_file(stale_file)

    detailed_outputs = []

    for file in sorted(input_dir.glob("*.parquet")):
        df = pd.read_parquet(file)
        enriched_df = enrich_reference_dataframe(df, prefix)
        write_parquet_atomic(enriched_df, temp_dir / file.name)

        detailed_outputs.append((file.name, build_reference_output_dataframe(enriched_df)))

    detailed_combine_df = pd.concat([df for _, df in detailed_outputs], ignore_index=True) if detailed_outputs else pd.DataFrame()
    code_set = set(detailed_combine_df["code"].dropna().astype(str)) if "code" in detailed_combine_df.columns else set()
    object_code_index = build_object_code_index(detailed_combine_df, prefix) if not detailed_combine_df.empty else {}

    combine_df = pd.DataFrame()
    for file_name, detailed_final_df in detailed_outputs:
        clean_df = drop_number_columns(filter_reference_lists_to_existing_codes(
            detailed_final_df,
            code_set,
            object_code_index=object_code_index,
            prefix=prefix,
        ))
        write_parquet_atomic(clean_df, output_dir / file_name)
        combine_df = pd.concat([combine_df, clean_df], ignore_index=True)

    if merged_output_path is not None:
        merged_output_path = Path(merged_output_path)
        merged_output_path.parent.mkdir(parents=True, exist_ok=True)
        write_parquet_atomic(combine_df, merged_output_path)

    return combine_df
