"""Parse reference expressions, without inventing intermediate identifiers."""

from dataclasses import dataclass, replace
from html import unescape
import re

from ruleunit_lib.constants import CIRCLED_NUMERIC_SYMBOLS, PARENTHESIZED_NUMERIC_SYMBOLS, REVERSE_MAPPING


STANDARD = r"(?:KDS|KCS)\s*\d{2}\s*\d{2}\s*\d{2}"
APPENDIX = r"\ubd80\ub85d\s*(?P<appendix>[1-9]\d*|[A-Z])?"
BOOK = re.compile(rf"(?:<\s*)?(?P<code>{STANDARD})(?!\d)\s*>?", re.I)
APP = re.compile(rf"\(?{APPENDIX}(?:\s*\)|(?=\s|\uc758|$))")
DASH = r"[-\u2010-\u2015\u2212]"
SECTION = r"(?:[A-Z]\.\d+(?:\.\d+)*|\d+(?:\.\d+)+)"
OBJECT = rf"(?:[A-Z]\.)?\d+(?:\.\d+)*\s*{DASH}\s*\d+(?:\.\d+)*(?:\([a-zA-Z]\)|[a-zA-Z])?"
OBJECT_LABELS = {"\ud45c": "table", "\uadf8\ub9bc": "figure", "\uc2dd": "equation"}
OBJECT_LABEL = re.compile("|".join(OBJECT_LABELS))
OBJECT_ID = re.compile(rf"\(?\s*({OBJECT})(?![.\d])\s*\)?")
SECTION_ID = re.compile(rf"({SECTION})(?![.\d-])|\uc81c\s*(\d+)\s*\uc808")
WRAPPED_SECTION = re.compile(rf"\(\s*({SECTION}|\d+(?=\s*\)))(?![.\d-])")
WRAPPED_DOTTED = re.compile(rf"\(\s*({SECTION})(?![.\d-])")
BOOK_CHAPTER = re.compile(r"(\d+)(?=$|\s|[~\u223c\uff5e)]|\uc5d0|\uc758|\ubd80\ud130|\uae4c\uc9c0)(?![-.\d])")
ITEM = re.compile(
    rf"\(\s*(\d+|[\uac00-\ud7a3])\s*\)|[{re.escape(CIRCLED_NUMERIC_SYMBOLS + PARENTHESIZED_NUMERIC_SYMBOLS)}]"
    r"|[\u3260-\u327b\u320e-\u321b]|[\uac00-\ud7a3]\.(?![.\w])"
)
CONNECTOR = re.compile(
    r"\s*(?:(?P<range>[~\u223c\uff5e]|\ubd80\ud130|\ub0b4\uc9c0|\uc5d0\uc11c|\s+[-\u2013\u2014]\s+)"
    r"|,|\ubc0f|\ub610\ub294|\uacfc|\uc640)\s*"
)
HINT = re.compile(
    r"\uc5d0\s*(?:\ub530\ub974|\ub530\ub77c|\ub530\ub978|\ub530\ub77c\uc57c|\uc758\ud558|\uaddc\uc815)"
    r"|\uc758\s*\uaddc\uc815|\ucc38\uc870|\ucc38\uace0|\uaddc\uc815|\ub530\ub978\ub2e4|\uac19\ub2e4"
    r"|\ubcf8\ub2e4|\uc801\uc6a9|\uae4c\uc9c0|\uc900\uc6a9"
)
UNIT = re.compile(r"\s*(?:%|[\u2103\u00b0]|(?:mm|cm|km|m|MPa|kPa|kN|kg|Hz)(?![A-Za-z]))")
KEY = re.compile(rf"<key\s+(?P<book>{STANDARD}|null)\s+(?P<label>[^<>]+)>", re.I)
HTML = re.compile(r"<(?!key\s|(?:KDS|KCS)\s)[^<>]*>", re.I)
START = re.compile(rf"(?<![\w.])(?:<\s*(?:key\s|{STANDARD})|{STANDARD}|\(?{APPENDIX}|"
                   rf"{'|'.join(OBJECT_LABELS)}|{SECTION}|\uc81c\s*\d+\s*\uc808|{ITEM.pattern})", re.I)
OBJECT_CAPTION = re.compile(rf"^\s*({'|'.join(OBJECT_LABELS)})\s*({OBJECT})(?=\s|$|[:(])")
IMAGE_TOKEN = "\ufffc"


def compact_code(number):
    return re.sub(r"\s+", "", number).upper()


def object_number(text):
    normalized = re.sub(DASH, "-", re.sub(r"\s+", "", text))
    return re.sub(r"\(([a-zA-Z])\)$", r"\1", normalized).upper()


def number_parts(text):
    parts = text.split(".")
    letter = parts[0].upper() if parts[0].isalpha() else None
    if letter:
        parts[0] = str(ord(letter) - ord("A") + 1)
    return tuple(f"{int(part):02d}" for part in parts), bool(letter)


def marker_value(value):
    if value.startswith("("):
        value = re.sub(r"\s+", "", value)
        if value[1:-1].isdigit():
            return f"{int(value[1:-1]):02d}", "paren"
        return REVERSE_MAPPING.get(value), "hangul_paren"
    if value.endswith("."):
        return REVERSE_MAPPING.get(value) or REVERSE_MAPPING.get(value[:-1]), "hangul_dot"
    kind = ("circled" if value in CIRCLED_NUMERIC_SYMBOLS else
            "paren" if value in PARENTHESIZED_NUMERIC_SYMBOLS else "hangul_symbol")
    return REVERSE_MAPPING.get(value), kind


def appendix_tag(value):
    if value is None:
        return "AA"
    if value.isalpha():
        return "A" + value
    return "A" + chr(64 + int(value)) if 1 <= int(value) <= 26 else None


@dataclass(frozen=True)
class Endpoint:
    kind: str
    book: str | None = None
    appendix: str | None = None
    sections: tuple[str, ...] = ()
    items: tuple[str, ...] = ()
    number: str = ""
    marker_family: str = ""
    alpha: bool = False
    tagged: bool = False


@dataclass(frozen=True)
class Citation:
    expression: str
    first: Endpoint
    last: Endpoint | None = None
    parse_issue: str | None = None


def visible_text(text):
    text = re.sub(r"<img\b[^>]*>", IMAGE_TOKEN, text, flags=re.I)
    text = re.sub(r"</?(?:p|br|table|tr|caption|div)\b[^>]*>", "\n", text, flags=re.I)
    text = re.sub(r"</?(?:td|th)\b[^>]*>", " ", text, flags=re.I)
    return unescape(HTML.sub(" ", text))


def _tag(text, pos, expected=None):
    match = KEY.match(text, pos)
    if not match:
        return None, pos
    book = compact_code(match["book"]) if match["book"].lower() != "null" else None
    label = match["label"].strip()
    object_label = OBJECT_LABEL.match(label)
    if object_label:
        kind = OBJECT_LABELS[object_label[0]]
        label = label[object_label.end():].strip()
    else:
        kind = expected.kind if expected else "section"
    if kind != "section":
        found = OBJECT_ID.fullmatch(label)
        endpoint = Endpoint(kind, book, number=object_number(found[1]), tagged=True) if found else None
    else:
        found = _endpoint(label, 0, allow_key=False)
        endpoint = None
        if found and found[1] == len(label) and found[0].sections:
            endpoint = replace(found[0], book=book, tagged=True)
    # Use a target-carrying tag only when its kind is consistent with the visible mention.
    if endpoint and expected and endpoint.kind != expected.kind:
        endpoint = None
    return endpoint, match.end()


def _space(text, pos):
    return pos + len(text[pos:]) - len(text[pos:].lstrip(" \t\r"))


def _endpoint(text, pos, inherited=None, allow_key=True):
    origin = pos
    book = BOOK.match(text, pos)
    book_code = compact_code(book["code"]) if book else (inherited.book if inherited else None)
    appendix = inherited.appendix if inherited and not book else None
    if book:
        pos = _space(text, book.end())
        title = re.match(r"\(([^()0-9]{2,100})\)", text[pos:])
        if title:
            pos = _space(text, pos + title.end())
    app = APP.match(text, pos)
    if app:
        appendix = appendix_tag(app["appendix"])
        if appendix is None:
            return None
        pos = _space(text, app.end())
    if book or app:
        particle = re.match(r"\uc758\s*", text[pos:])
        if particle:
            pos += particle.end()
    label = OBJECT_LABEL.match(text, pos)
    kind = OBJECT_LABELS[label[0]] if label else (inherited.kind if inherited else "section")
    if label:
        pos = _space(text, label.end())
    if kind != "section":
        match = OBJECT_ID.match(text, pos)
        if not match:
            return None
        endpoint = Endpoint(kind, book_code, appendix, number=object_number(match[1]))
        pos = match.end()
    else:
        wrapped = (WRAPPED_SECTION if book or app else WRAPPED_DOTTED).match(text, pos)
        match = wrapped or SECTION_ID.match(text, pos)
        if match is None and (book or app or inherited and len(inherited.sections) == 1):
            match = BOOK_CHAPTER.match(text, pos)
        sections, alpha = (), False
        items, family = (), ""
        if match:
            value = match[1] or match[2]
            sections, alpha = number_parts(value)
            pos = match.end()
        elif inherited and not (book or app):
            sections, alpha = inherited.sections, inherited.alpha
            items = inherited.items[:-1]
        while True:
            next_pos = _space(text, pos)
            if items and text.startswith("\uc758", next_pos):
                next_pos = _space(text, next_pos + 1)
            token = ITEM.match(text, next_pos)
            if not token:
                break
            value, family = marker_value(token[0])
            if not value:
                break
            items += (value,)
            pos = token.end()
        if not (match or family) or (book or app) and not sections:
            if allow_key and pos == origin:
                endpoint, end = _tag(text, pos)
                return (endpoint, end) if endpoint else None
            return None
        if wrapped and text.startswith(")", pos):
            pos += 1
        endpoint = Endpoint("section", book_code, appendix, sections, items, marker_family=family, alpha=alpha)
    if allow_key:
        tagged, key_end = _tag(text, _space(text, pos), endpoint)
        if tagged:
            endpoint = replace(tagged, book=tagged.book or endpoint.book, appendix=endpoint.appendix,
                               marker_family=tagged.marker_family or endpoint.marker_family)
            pos = key_end
    return endpoint, pos


def _has_context(text, start, end, endpoints):
    if any(e.kind != "section" or e.book or e.tagged or e.appendix for e in endpoints):
        return True
    if UNIT.match(text, end):
        return False
    if any(any(part == "00" for part in e.sections) for e in endpoints):
        return False
    if len(endpoints) == 1 and not endpoints[0].sections and len(endpoints[0].items) == 1:
        return bool(re.match(
            r"\s*(?:(?:\uc5d0|\uc744|\ub97c)\s*(?:\ub530\ub974|\ub530\ub77c|\ub530\ub978|\ucc38\uc870|\uc801\uc6a9)"
            r"|\uc758\s*\uaddc\uc815)", text[end:]))
    nearby = text[max(0, start - 30):start] + text[end:end + 30]
    if HINT.search(nearby):
        return True
    return bool((endpoints[0].sections or len(endpoints) > 1) and not text[:start].strip() and not text[end:].strip())


def citations(content):
    text = visible_text(content)
    results = []
    consumed = 0
    for match in START.finditer(text):
        start = match.start()
        if start < consumed:
            continue
        parsed = _endpoint(text, start)
        if parsed is None:
            continue
        first, end = parsed
        # A bare opening marker in the ruleunit body is a label, not a reference.
        connector = CONNECTOR.match(text, end)
        if not first.sections and first.items and not text[:start].strip() and not connector:
            consumed = end
            continue
        segments = [(first, None, None)]
        while connector:
            following = _endpoint(text, connector.end(), segments[-1][1] or segments[-1][0])
            if following is None:
                # Korean locative "at/in" does not require a range endpoint.
                if connector["range"] and connector["range"] != "\uc5d0\uc11c":
                    segments[-1] = (segments[-1][0], segments[-1][1], "range_end_not_parsed")
                    end = connector.end()
                break
            right, right_end = following
            if connector["range"] and segments[-1][1] is None:
                segments[-1] = (segments[-1][0], right, None)
            elif not connector["range"]:
                segments.append((right, None, None))
            else:
                segments[-1] = (segments[-1][0], segments[-1][1], "chained_range_ambiguous")
                end = right_end
                break
            end = right_end
            connector = CONNECTOR.match(text, end)
        consumed = end
        if not _has_context(text, start, end, [e for a, b, _ in segments for e in (a, b) if e]):
            continue
        if text[start:end].count("(") > text[start:end].count(")") and text.startswith(")", end):
            end += 1
        if text.startswith("\uae4c\uc9c0", end):
            end += 2
        expression = re.sub(r"<key\s+[^<>]+>", "", text[start:end], flags=re.I).strip()
        if not expression:
            expression = text[start:end].strip()
        results.extend(Citation(expression, left, right, issue) for left, right, issue in segments)
    return results
