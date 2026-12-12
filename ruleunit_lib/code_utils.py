"""Shared appendix tags and duplicate-aware RuleUnit code tokens."""

import re
from .constants import CIRCLED_NUMERIC_SYMBOLS, PARENTHESIZED_NUMERIC_SYMBOLS


APPENDIX_PATTERN = r"\(부록(?P<number>\d*)\)"
# A dot distinguishes alphabetic sections from formula variables such as C jt.
ALPHA_HEADING_PATTERN = re.compile(r"^(?P<letter>[A-Z])\.(?:(?P<tail>\d+(?:\.\d+)*)\.?)?\s+(?=\S)")


def starts_with_section_reference(value):
    """A leading section citation with a particle is prose, not a heading."""
    if not isinstance(value, str):
        return False
    return bool(re.match(
        r"^\s*(?:\d+(?:\.\d+)+|[A-Z](?:\.\d+)+)"
        rf"(?:\(\d+\)|[{re.escape(CIRCLED_NUMERIC_SYMBOLS + PARENTHESIZED_NUMERIC_SYMBOLS)}])*\s*"
        r"(?:에(?:서|게)?[는도만의]?(?!\w)|의(?=\s)|[을를과와](?=\s)|및(?=\s)|또는(?=\s)|부터|까지|내지|"
        r"경우(?:나|에는|에도)(?=\s)|때(?:에는|에도)(?=\s)|"
        r"(?:참조|참고)(?=\s*(?:$|[.。]|한다|하여|하고|하는|하되|하라|하면|하기|할|해)))",
        value,
    ))


def appendix_tag(value):
    match = re.search(APPENDIX_PATTERN, str(value))
    if not match:
        return ""
    number = max(1, int(match.group("number") or 1))
    return "A" + chr(ord("A") + number - 1)


def appendix_heading_parts(letter, tail=""):
    """Alphabetic sections are numeric paths inside the filename's appendix."""
    parts = tail.split(".") if tail else []
    return [str(ord(letter) - ord("A") + 1)] + parts


def notebook_code(value):
    raw = re.sub(r"\s+", "", str(value))
    match = re.match(APPENDIX_PATTERN, raw)
    if match:
        stripped = raw[match.end():]
        standard, separator, tail = stripped.partition("_")
        return standard + "_" + appendix_tag(raw) + tail if separator else standard + "_" + appendix_tag(raw)
    # Accept previously generated single-A identifiers when comparing old data.
    return re.sub(r"^((?:KDS|KCS)\d{6}_)A(?=\d|_|$|[TIE])", r"\1AA", raw)


def numeric_tokens(value):
    """Keep Z attached to its numeric component, including inside a section."""
    if not value:
        return ()
    if re.fullmatch(r"(?:\d{2}Z*)+", value):
        return tuple(re.findall(r"\d{2}Z*", value))
    if re.fullmatch(r"\d+Z*", value):
        return (value,)
    return None


def split_ruleunit_code(value):
    normalized = notebook_code(value)
    match = re.fullmatch(r"(?P<standard>(?:KDS|KCS)\d{6})(?:_(?P<tail>.*))?", normalized)
    if not match:
        return None
    tail = match.group("tail") or ""
    tag_match = re.match(r"A[A-Z]", tail)
    tag = tag_match.group(0) if tag_match else ""
    if tag:
        tail = tail[len(tag):]
    groups = tail.split("_") if tail else []
    sections = numeric_tokens(groups[0]) if groups else ()
    items = []
    for group in groups[1:]:
        tokens = numeric_tokens(group)
        if tokens is None:
            return None
        items.extend(tokens)
    if sections is None:
        return None
    label_match = re.match(APPENDIX_PATTERN, str(value))
    label = label_match.group(0) if label_match else ("(부록)" if tag == "AA" else f"(부록{ord(tag[1]) - ord('A') + 1})" if tag else "")
    return {
        "standard": match.group("standard"), "appendix_tag": tag,
        "appendix_label": label, "sections": sections, "items": tuple(items),
        "display_code": normalized,
    }
