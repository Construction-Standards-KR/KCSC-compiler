"""Audit published equation markup without changing the archived formulas."""

import argparse
from bisect import bisect_right
from collections import Counter
from functools import lru_cache
from html import unescape
from pathlib import Path
import re

from PIL import Image

from archive_core import atomic_write, json_text
from formula_render import (
    BOOK_CODE, IMAGE_OR_TABLE, NUMBERED_EQUATION_TABLE, REVISION_KEY, table_nesting,
)


MATH = re.compile(r"\$`([^`\n]+)`\$|^\$\$\n(.*?)^\$\$[ \t]*$", re.M | re.S)
TABLE_OR_CODE = re.compile(r"</?table\b[^>]*>|<code>([^<>]+)</code>", re.I)
DELIMITER = re.compile(
    r"\\(left|right|middle)(?![A-Za-z])\s*(?:\\[A-Za-z]+|\\[^\w\s]|\S)"
    r"|\\[A-Za-z]+|\\[^\w\s]|[()\[\]]"
)


def delimiter_issue(value):
    if re.fullmatch(r"\d+\)", value):
        return None
    dynamic_depth = 0
    opened = []
    pairs = {")": "(", "]": "["}
    for token in DELIMITER.finditer(value):
        command = token[1]
        if command == "left":
            dynamic_depth += 1
        elif command == "right":
            dynamic_depth -= 1
            if dynamic_depth < 0:
                return "unpaired_left_right"
        elif token[0] in ("(", "["):
            opened.append(token[0])
        elif token[0] in pairs:
            if not opened or (opened.pop() != pairs[token[0]] and "," not in value):
                return "unpaired_visible_delimiter"
    if dynamic_depth:
        return "unpaired_left_right"
    return "unpaired_visible_delimiter" if opened else None


def blank_image(path):
    try:
        with Image.open(path) as image:
            if getattr(image, "n_frames", 1) != 1:
                return None
            background = Image.new("RGBA", image.size, "white")
            background.alpha_composite(image.convert("RGBA"))
            if all(low == high for low, high in background.convert("RGB").getextrema()):
                return list(image.size)
    except (OSError, ValueError, Image.DecompressionBombError):
        return None
    return None


def scan_archive(archive):
    @lru_cache(maxsize=None)
    def blank(filename):
        return blank_image(archive / "assets" / filename)

    issues = []
    counts = Counter()
    scanned = 0
    paths = sorted(path for prefix in ("KDS", "KCS")
                   for path in (archive / prefix).glob("*/revisions/*.md")
                   if REVISION_KEY.fullmatch(path.stem) and BOOK_CODE.fullmatch(path.parents[1].name))
    for path in paths:
        markdown = path.read_text(encoding="utf-8")
        relative = path.relative_to(archive).as_posix()
        line_ends = [match.start() for match in re.finditer("\n", markdown)]

        def add(kind, start, **evidence):
            issues.append({"kind": kind, "file": relative, "line": bisect_right(line_ends, start) + 1, **evidence})
            counts[kind] += 1

        scanned += 1
        for match in MATH.finditer(markdown):
            value = (match[1] or match[2]).strip()
            if issue := delimiter_issue(value):
                add(issue, match.start(), latex=value)
        depth = 0
        for match in TABLE_OR_CODE.finditer(markdown):
            if match[1] is None:
                depth = table_nesting(depth, match[0])
            elif depth:
                add("table_code", match.start(), latex=unescape(match[1]))
        for match in NUMBERED_EQUATION_TABLE.finditer(markdown):
            add("numbered_equation_table", match.start(), asset=match["file"], equation=match["number"])
        for match in IMAGE_OR_TABLE.finditer(markdown):
            filename = match["file"]
            if filename and (size := blank(filename)):
                add("blank_image", match.start(), asset=filename, size=size)

    issues.sort(key=lambda row: (row["file"], row["line"], row["kind"]))
    return {"schema": 1, "scanned_editions": scanned, "counts": dict(sorted(counts.items())), "issues": issues}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Archive data directory")
    parser.add_argument("--output", type=Path, required=True, help="JSON review list")
    args = parser.parse_args()
    report = scan_archive(args.archive)
    atomic_write(args.output, json_text(report))
    print(json_text({key: value for key, value in report.items() if key != "issues"}), end="")


if __name__ == "__main__":
    main()
