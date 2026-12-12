"""Per-revision searchable sections and conservative, catalogue-backed links."""

from collections import defaultdict
from dataclasses import asdict, dataclass
import re

from bareun_keywords import engine_metadata, extract_keyword_lists
from citation_parser import (
    IMAGE_TOKEN, KEY, OBJECT, OBJECT_CAPTION, citations, object_number, visible_text,
)
from ruleunit_lib.code_utils import notebook_code, split_ruleunit_code
from ruleunit_lib.reference import build_reference_output_dataframe
from source_model import KEYWORD_EXTRACTOR


EQ_DEFINITION = re.compile(rf"{IMAGE_TOKEN}\s*\(({OBJECT})\)")
TABLE = re.compile(r"<table\b.*?</table>", re.I | re.S)
CAPTION = re.compile(r"<caption\b[^>]*>(.*?)</caption>", re.I | re.S)


def _without_media(text):
    text = KEY.sub("", visible_text(text))
    return " ".join(text.replace(IMAGE_TOKEN, " ").split())


def _rank(parts):
    return tuple((int(token.rstrip("Z")), token.count("Z")) for token in parts)


def _unmarked(parts):
    return tuple(token.rstrip("Z") for token in parts)


def _definition_numbers(content):
    text = visible_text(content)
    found = []
    for match in EQ_DEFINITION.finditer(text):
        found.append((match.start(), "equation", object_number(match[1])))
    lines = text.splitlines()
    for i, line in enumerate(lines):
        match = OBJECT_CAPTION.match(line)
        if match and match[1] == "\uadf8\ub9bc":
            # Require adjacent image evidence, not merely a line beginning with a reference.
            prev = next((lines[j] for j in range(i-1, -1, -1) if lines[j].strip()), "")
            following = next((lines[j] for j in range(i+1, len(lines)) if lines[j].strip()), "")
            image_only = lambda value: bool(value.strip()) and not value.replace(IMAGE_TOKEN, "").strip()
            if IMAGE_TOKEN in line or image_only(prev) or image_only(following):
                found.append((i, "figure", object_number(match[2])))
    for match in TABLE.finditer(content):
        captions = list(CAPTION.finditer(match[0]))
        if not captions:
            preceding = next((s for s in reversed(visible_text(content[:match.start()]).splitlines())
                              if s.strip()), "")
            label = OBJECT_CAPTION.match(preceding)
            if label and label[1] == "\ud45c" and re.search(r"\uc5d0\s*\ub530\ub974|\ucc38\uc870", preceding) is None:
                found.append((match.start(), "table", object_number(label[2])))
        for caption in captions:
            label = OBJECT_CAPTION.match(visible_text(caption[1]))
            if label and label[1] == "\ud45c":
                found.append((match.start(), "table", object_number(label[2])))
    return list(dict.fromkeys((kind, number) for _, kind, number in sorted(found)))


@dataclass(frozen=True)
class Source:
    code: str
    title: str
    content: str
    body_state: str
    order: int


def build_sources(ruleunits, optional, ordered_sections):
    concrete = build_reference_output_dataframe(ruleunits)
    positions = {code: ix for ix, code in enumerate(ordered_sections)}
    rows = []
    for frame, is_optional in ((concrete, False), (optional, True)):
        for row in frame.to_dict("records"):
            code = notebook_code(row["code"])
            parts = split_ruleunit_code(code)
            if parts is None or not parts["sections"]:
                continue
            description = row.get("description", "").splitlines()
            title = row.get("title") or (description[-1] if description else "")
            content = row["content"]
            state = row["optional_kind"] if is_optional else "body"
            key = parts["standard"] + "_" + parts["appendix_tag"] + "".join(parts["sections"])
            rows.append((parts, code, title, content, state, positions.get(key)))
    # Preserve source order where the heading was observed before continuation joins.
    rows.sort(key=lambda row: (row[0]["appendix_tag"], row[5] is None,
                               row[5] if row[5] is not None else _rank(row[0]["sections"]),
                               _rank(row[0]["items"])))
    full_bodies = {(parts["standard"], parts["appendix_tag"], parts["sections"], parts["items"]): content.rstrip()
                   for parts, _, _, content, state, _ in rows if state == "body" and content.strip()}
    sources = []
    for order, (parts, code, title, content, state, _) in enumerate(rows):
        if state == "body" and parts["items"]:
            key = (parts["standard"], parts["appendix_tag"], parts["sections"])
            for level in range(len(parts["items"]) - 1, -1, -1):
                parent_body = full_bodies.get(key + (parts["items"][:level],))
                if parent_body and content.startswith(parent_body + "\n"):
                    content = content[len(parent_body):].lstrip()
                    break
        sources.append(Source(code, title, content, state, order))
    return sources


def revision_identity(revision):
    return {"book": revision.code.replace(" ", ""), "key": revision.key,
            "revision_date": revision.revision_date.isoformat(), "source_id": revision.source_id}


def make_catalogue(revision, sources):
    entries = []
    for source in sources:
        parts = split_ruleunit_code(source.code)
        common = {"code": source.code, "appendix": parts["appendix_tag"],
                  "sections": parts["sections"], "items": parts["items"], "order": source.order}
        entries.append(common | {"kind": "section", "id": source.code, "body_state": source.body_state})
        for kind, number in _definition_numbers(source.content):
            entries.append(common | {"kind": kind, "number": number,
                                     "id": f"{source.code}:{kind}:{number}"})
    return {"schema": 1, "revision": revision_identity(revision), "targets": entries}


def build_keywords(revision, sources):
    sources = list(sources)
    texts = []
    for source in sources:
        title = re.sub(r"^(?:[A-Z]\.)?\d+(?:\.\d+)*\.?\s+", "", _without_media(source.title))
        content = "" if source.body_state != "body" else _without_media(source.content)
        texts.extend((title, content))
    terms = extract_keyword_lists(texts)
    rows = []
    for i, source in enumerate(sources):
        unique = {}
        for term in terms[i * 2] + terms[i * 2 + 1]:
            unique.setdefault(term.casefold(), term)
        rows.append({"code": source.code, "body_state": source.body_state, "keywords": list(unique.values())})
    return {"schema": 1, "revision": revision_identity(revision),
            "extractor": KEYWORD_EXTRACTOR, "analyzer": engine_metadata(), "sections": rows}


class TargetCatalogue:
    def __init__(self, catalogues, archived=()):
        self.by_book = defaultdict(list)
        self.nodes = {}
        self.loaders = {}
        for catalogue in catalogues:
            meta = catalogue["revision"]
            book, key = meta["book"], meta["key"]
            if (book, key) in self.nodes:
                raise ValueError(f"Duplicate reference catalogue: {book} {key}")
            self.by_book[book].append(meta)
            self.nodes[book, key] = self._index(catalogue)
        for meta, loader in archived:
            identity = (meta["book"], meta["key"])
            if identity in self.nodes:
                continue
            if identity in self.loaders:
                raise ValueError(f"Duplicate archived reference catalogue: {identity}")
            self.by_book[meta["book"]].append(meta)
            self.loaders[identity] = loader
        for records in self.by_book.values():
            records.sort(key=lambda meta: (meta["revision_date"], meta["source_id"]), reverse=True)

    @staticmethod
    def _index(catalogue):
        scopes = defaultdict(list)
        for entry in catalogue["targets"]:
            scopes[(entry["kind"], entry["appendix"])].append(entry)
        return scopes

    def _scope(self, endpoint, source_revision, source_parts):
        book = endpoint.book or source_revision["book"]
        appendix = endpoint.appendix if endpoint.appendix is not None else (
            source_parts["appendix_tag"] if endpoint.book is None else ""
        )
        if endpoint.alpha and not appendix:
            return None, [], "appendix_not_specified"
        if book == source_revision["book"]:
            meta = source_revision
        else:
            meta = next((m for m in self.by_book.get(book, ())
                         if m["revision_date"] <= source_revision["revision_date"]), None)
        identity = (book, meta["key"]) if meta else None
        if identity in self.loaders and identity not in self.nodes:
            self.nodes[identity] = self._index(self.loaders[identity]())
        scopes = self.nodes.get(identity)
        if scopes is None:
            return None, [], "target_revision_not_available"
        return (book, meta["key"], appendix, endpoint.kind), scopes.get((endpoint.kind, appendix), []), None

    def _find(self, endpoint, source_revision, source_parts):
        scope, entries, error = self._scope(endpoint, source_revision, source_parts)
        if error:
            return scope, entries, None, error
        if endpoint.kind == "section":
            sections = endpoint.sections or tuple(source_parts["sections"])
            items = endpoint.items if endpoint.sections else tuple(source_parts["items"]) + endpoint.items
            if not sections or not (endpoint.sections or endpoint.items):
                return scope, entries, None, "section_or_item_not_specified"
            candidates = [node for node in entries
                          if (_unmarked(node["sections"]) if endpoint.sections else tuple(node["sections"])) == sections
                          and _unmarked(node["items"]) == _unmarked(items)]
            if not endpoint.sections and source_parts["items"]:
                parent = tuple(source_parts["items"])
                candidates = [node for node in candidates if tuple(node["items"][:len(parent)]) == parent]
        else:
            candidates = [node for node in entries if node["number"] == endpoint.number]
        if len(candidates) != 1:
            return scope, entries, None, "ambiguous_target" if candidates else "target_not_found"
        return scope, entries, candidates[0], None

    def resolve(self, mention, source_revision, source_parts):
        if mention.parse_issue:
            return [], mention.parse_issue
        scope, entries, first, error = self._find(mention.first, source_revision, source_parts)
        if error:
            return [], error
        if mention.last is None:
            return [self._public(scope, first)], None
        last_scope, _, last, error = self._find(mention.last, source_revision, source_parts)
        if error:
            return [], error
        if scope != last_scope:
            return [], "range_crosses_scope"
        if first["kind"] == "section":
            left, right = first["items"], last["items"]
            if left or right:
                if (not left or not right or left[:-1] != right[:-1] or first["sections"] != last["sections"]
                        or mention.first.marker_family != mention.last.marker_family):
                    return [], "range_crosses_item_parent"
                entries = [node for node in entries if node["sections"] == first["sections"]
                           and node["items"] and node["items"][:-1] == left[:-1]]
            else:
                if len(first["sections"]) != len(last["sections"]):
                    return [], "range_crosses_section_depth"
                entries = [node for node in entries if not node["items"]
                           and len(node["sections"]) == len(first["sections"])]
        # A slice of real, ordered targets never creates a label absent from the source.
        indices = {node["id"]: pos for pos, node in enumerate(entries)}
        start, end = indices[first["id"]], indices[last["id"]]
        if end < start:
            return [], "reversed_range"
        return [self._public(scope, node) for node in entries[start:end + 1]], None

    @staticmethod
    def _public(scope, node):
        book, revision, appendix, kind = scope
        target = {"book": book, "revision": revision, "appendix": appendix,
                  "kind": kind, "code": node["code"], "id": node["id"]}
        return target | {"number": node["number"]} if "number" in node else target


def build_references(revision, sources, catalogue):
    source_revision = revision_identity(revision)
    references, unresolved, edges = [], [], {}
    for source in sources:
        parts = split_ruleunit_code(source.code)
        definitions = set(_definition_numbers(source.content))
        seen = set()
        # Caption contents are definitions rather than outgoing references.
        body = CAPTION.sub("", source.content)
        for mention in citations(body):
            targets, error = catalogue.resolve(mention, source_revision, parts)
            if not error:
                targets = [t for t in targets if t["id"] != source.code and not (
                    t["code"] == source.code and (t["kind"], t.get("number")) in definitions
                    and t["revision"] == revision.key and t["book"] == source_revision["book"]
                )]
                if not targets:
                    continue
            record = {"source_code": source.code, "expression": mention.expression,
                      "kind": mention.first.kind, "is_range": mention.last is not None or mention.parse_issue is not None}
            key = (tuple(t["id"] for t in targets), mention.expression, mention.first, mention.last, error)
            if key in seen:
                continue
            seen.add(key)
            if error:
                unresolved.append(record | {"reason": error, "start": asdict(mention.first),
                                            "end": asdict(mention.last) if mention.last else None})
            else:
                references.append(record | {"targets": targets})
                for target in targets:
                    edge_key = (source.code, target["revision"], target["id"])
                    edge = edges.setdefault(edge_key, {"source_code": source.code, "target": target, "evidence": []})
                    if mention.expression not in edge["evidence"]:
                        edge["evidence"].append(mention.expression)
    return {"schema": 1, "revision": source_revision, "references": references, "unresolved": unresolved,
            "edges": list(edges.values())}
