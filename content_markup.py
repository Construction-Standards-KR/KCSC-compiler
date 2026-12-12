"""Markup helpers available to the offline compiler without Selenium."""

import re

from bs4 import BeautifulSoup

from ruleunit_lib.constants import LIST_ITEM_MARKER_PATTERN


MARKER = re.compile(rf"^\s*({LIST_ITEM_MARKER_PATTERN})")
INVISIBLE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")


def normalize_extracted_text(text):
    return INVISIBLE.sub("", text.replace("\xa0", " ")).strip() if isinstance(text, str) else ""


def extract_item_marker(value):
    text = normalize_extracted_text(value)
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        text = text[1:-1]
    text = re.sub(r"\\([0-9a-fA-F]{1,6})\s?", lambda match: chr(int(match[1], 16)), text)
    found = MARKER.match(text)
    return found[1] if found else ""


def prefix_item_marker(text, marker):
    marker = extract_item_marker(marker)
    text = normalize_extracted_text(text)
    return f"{marker} {text}".strip() if marker and not extract_item_marker(text) else text


def table_parse(node):
    table = BeautifulSoup(str(node), "html.parser").table
    for row in (table, *table.select("td, th, tr, table")):
        for attr in ("valign", "align", "width", "height", "style", "border", "cellpadding", "cellspacing"):
            row.attrs.pop(attr, None)
    return str(table)
