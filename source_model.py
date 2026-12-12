"""Small versioned contract shared by the API fetcher and the offline compiler."""

from dataclasses import dataclass
from datetime import date
import re
from urllib.parse import quote


ORIGIN = "https://www.kcsc.re.kr"
KEYWORD_EXTRACTOR = "bareun-baropy-nouns-v1"
VIEWER = "/standardCode/viewer/"
CODE = re.compile(r"(KCS|KDS)\s*(\d{2})\s*(\d{2})\s*(\d{2})", re.ASCII)


def standard_code(value):
    match = CODE.fullmatch(str(value).strip().upper())
    if not match:
        raise ValueError(f"Invalid standard code: {value!r}")
    return " ".join(match.groups())


def parse_date(value):
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError(f"Expected an ISO date, got {value!r}")
    return date.fromisoformat(value)


@dataclass(frozen=True)
class Revision:
    code: str
    source_id: int
    revision_date: date
    name: str
    effective_date: date | None = None

    @property
    def key(self):
        return f"{self.revision_date}-{self.source_id}"

    @property
    def url(self):
        return ORIGIN + VIEWER + quote(self.code) + ":" + self.revision_date.isoformat()

    def metadata(self):
        return {
            "code": self.code, "source_id": self.source_id,
            "revision_date": self.revision_date.isoformat(),
            "effective_date": self.effective_date.isoformat() if self.effective_date else None,
            "source_url": self.url, "name": self.name,
        }

    @classmethod
    def from_metadata(cls, raw):
        revision = cls(standard_code(raw["code"]), int(raw["source_id"]), parse_date(raw["revision_date"]),
                       str(raw["name"]), parse_date(raw["effective_date"]) if raw.get("effective_date") else None)
        if revision.source_id <= 0 or raw.get("source_url") != revision.url:
            raise ValueError("Invalid revision identity or KCSC source URL")
        return revision
