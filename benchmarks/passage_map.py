"""Map released pilot passage handles back to source locations before grading."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from evidence import InvalidLocator, locate, locate_indexed, normalized
from validate_pack import load_pack

Record = dict[str, Any]


def xml_candidates(path: Path, section: str) -> Iterator[Record]:
    root = ET.parse(path)
    if section == "Abstract":
        for field in ("title", "abstract"):
            front = {"article_meta": field}
            try:
                locate_indexed(path, front)
            except InvalidLocator:
                continue
            yield front

    def walk(node: ET.Element, parents: list[str]) -> Iterator[Record]:
        for sec in [*node.findall("sec"), *node.findall("boxed-text/sec")]:
            title = normalized(sec.findtext("title", ""))
            chain = [*parents, title]
            if section in (title, " > ".join(chain)):
                for i in range(1, len(list(sec.iter("p"))) + 1):
                    loc = {"xml_section": chain, "paragraph": i}
                    try:
                        locate(path, loc)
                    except InvalidLocator:
                        break
                    yield loc
            for table in sec.findall("table-wrap"):
                label = table.findtext("label")
                if not label or section != label:
                    continue
                rows = table.findall(".//tr")
                if not rows:
                    continue
                headers = ["".join(c.itertext()).strip() for c in rows[0]]
                for row in rows[1:]:
                    cells = list(row)
                    if not cells:
                        continue
                    for col in headers[1:]:
                        yield {
                            "xml_section": chain,
                            "table": {
                                "label": label,
                                "row": "".join(cells[0].itertext()).strip(),
                                "column": col,
                            },
                        }
            yield from walk(sec, chain)

    body = root.find("body")
    if body is not None:
        yield from walk(body, [])


def markdown_candidates(path: Path, section: str) -> Iterator[Record]:
    headings: list[tuple[int, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("#"):
            continue
        level = len(line) - len(line.lstrip("#"))
        title = line[level:].strip()
        headings = [(n, t) for n, t in headings if n < level] + [(level, title)]
        if title != section and section != "Abstract":
            continue
        paragraph = 1
        while True:
            loc = {"headings": [t for _, t in headings], "paragraph": paragraph}
            try:
                locate(path, loc)
            except InvalidLocator:
                break
            yield loc
            paragraph += 1


def build(index: Path, sources: Record, *, include_evidence_handles: bool = False) -> Record:
    by_alias = {alias: k for k, s in sources.items() for alias in s.get("aliases", [])}
    by_file = {Path(s["path"]).name: k for k, s in sources.items()}
    result = {}
    with closing(
        sqlite3.connect(
            (index / "sqlite/litkit.sqlite3").resolve().as_uri() + "?mode=ro&immutable=1", uri=True
        )
    ) as conn:
        for pmcid, file, ordinal, page, section, text in conn.execute(
            "SELECT p.pmcid,p.source_path,c.ord,c.page,c.section,c.text FROM chunks c JOIN papers p ON p.id=c.paper_id ORDER BY c.id"
        ):
            ident = by_alias.get(pmcid) if pmcid else by_file.get(file)
            if ident is None:
                raise ValueError(f"Unrecognized indexed source: {pmcid or file}")
            path = Path(sources[ident]["path"])
            handle = ("pmcid:" + pmcid if pmcid else "file:" + file) + (
                f"#p:{page}" if file and page else f"#chunk:{ordinal}"
            )
            if handle in result:
                raise ValueError("Duplicate pilot passage handle: " + handle)
            candidates: list[Record] = []
            if path.suffix == ".pdf":
                candidates = [{"page": page}] if page else [{"page": 1}]
            elif path.suffix == ".md":
                candidates = list(markdown_candidates(path, section))
            else:
                candidates = list(xml_candidates(path, section))
            words = re.findall(r"\w+", normalized(text).casefold())
            owned = []
            for candidate in candidates:
                original = locate_indexed(path, candidate)
                terms = re.findall(r"\w+", normalized(original).casefold())
                if not terms:
                    continue
                match = SequenceMatcher(None, terms, words, autojunk=False).find_longest_match()
                if match.size >= min(5, len(terms)):
                    owned.append(candidate)
            result[handle] = {"source": ident, "text": text, "locators": owned}
            if include_evidence_handles:
                from chatty.corpora.evidence import evidence_handle

                # All public pack sources use stable PMC or filename identities.
                result[evidence_handle(handle, ordinal, text, "")] = result[handle]
    if set(by_file.values()) != {v["source"] for v in result.values()}:
        raise ValueError("Frozen index is missing a source")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument(
        "--evidence-handles",
        action="store_true",
        help="Also map the current wheel's content-checked citations.",
    )
    args = parser.parse_args()
    tasks, sources, keys = load_pack()
    print(
        json.dumps(
            build(args.index, sources, include_evidence_handles=args.evidence_handles),
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
    )
