"""Resolve source-native locators independently of the retrieval index."""

from __future__ import annotations

import re
import subprocess
import unicodedata
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET


class InvalidLocator(ValueError):
    pass


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def _text(node: ET.Element | None) -> str:
    return normalized("".join(node.itertext())) if node is not None else ""


def _one(values: list[Any], ordinal: Any = 1) -> Any:
    if type(ordinal) is not int or not 1 <= ordinal <= len(values):
        raise InvalidLocator("Location outside the source")
    return values[ordinal - 1]


def _cell(rows: list[list[str]], descriptor: dict[str, Any]) -> str:
    if len(rows) < 2 or not rows[0]:
        raise InvalidLocator("Table has no data cells")
    row = descriptor.get("row")
    column = descriptor.get("column")
    data = rows[1:]
    if isinstance(row, str):
        data = [r for r in data if r and normalized(r[0]) == normalized(row)]
        if len(data) != 1:
            raise InvalidLocator("Table row is absent or ambiguous")
        cells = data[0]
    else:
        cells = _one(data, row)
    if isinstance(column, str):
        indices = [i for i, name in enumerate(rows[0]) if normalized(name) == normalized(column)]
        if len(indices) != 1:
            raise InvalidLocator("Table column is absent or ambiguous")
        pos = indices[0]
    else:
        # The first column in the frozen JATS tables is the condition stub.
        if type(column) is not int or column < 1:
            raise InvalidLocator("Invalid data column")
        pos = column
    if pos >= len(cells):
        raise InvalidLocator("Cell outside table")
    return str(cells[pos])


def _xml(path: Path, loc: dict[str, Any]) -> str:
    root = ET.parse(path).getroot()
    for el in root.iter():
        el.tag = el.tag.rsplit("}", 1)[-1]
    sec = root.find("body")
    parts = loc.get("xml_section")
    if (
        sec is None
        or not isinstance(parts, list)
        or not parts
        or not all(isinstance(x, str) for x in parts)
    ):
        raise InvalidLocator("Expected a JATS section path")
    for heading in parts:
        matches = [
            s
            for s in [*sec.findall("sec"), *sec.findall("boxed-text/sec")]
            if _text(s.find("title")) == heading
        ]
        if len(matches) != 1:
            raise InvalidLocator("JATS section absent or ambiguous")
        sec = matches[0]

    # Paragraphs and tables of a nested titled section have their own path.
    def contained(parent: ET.Element, tag: str) -> list[ET.Element]:
        out = []
        for child in parent:
            if child.tag == tag:
                out.append(child)
            elif child.tag not in {"sec", "table-wrap", "ref-list"}:
                out.extend(contained(child, tag))
        return out

    if "table" not in loc:
        return _text(_one(contained(sec, "p"), loc.get("paragraph")))
    desc = loc["table"]
    if (
        not isinstance(desc, dict)
        or ("label" in desc) == ("occurrence" in desc)
        or "paragraph" in loc
    ):
        raise InvalidLocator("Invalid JATS table locator")
    tables = contained(sec, "table-wrap")
    if "label" in desc:
        tables = [t for t in tables if _text(t.find("label")) == desc["label"]]
        if len(tables) != 1:
            raise InvalidLocator("JATS table absent or ambiguous")
    table = _one(tables, desc.get("occurrence", 1))
    rows = [
        [_text(cell) for cell in tr if cell.tag in {"td", "th"}] for tr in table.findall(".//tr")
    ]
    return _cell(rows, desc)


def _markdown(path: Path, loc: dict[str, Any]) -> str:
    headings = loc.get("headings")
    if (
        not isinstance(headings, list)
        or not headings
        or not all(isinstance(x, str) for x in headings)
    ):
        raise InvalidLocator("Expected a Markdown heading path")
    blocks: list[list[str]] = []
    stack: list[tuple[int, str]] = []
    chosen = False
    for line in path.read_text(encoding="utf-8").splitlines():
        title = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if title:
            level = len(title[1])
            stack = [(n, h) for n, h in stack if n < level] + [(level, title[2])]
            chosen = [h for _, h in stack] == headings
            if chosen:
                blocks.append([])
        elif chosen:
            blocks[-1].append(line)
    if len(blocks) != 1:
        raise InvalidLocator("Markdown heading absent or ambiguous")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", "\n".join(blocks[0])) if p.strip()]
    if "table" in loc:
        raise InvalidLocator("This pack has no Markdown table at that location")
    return normalized(str(_one(paragraphs, loc.get("paragraph"))))


def locate(path: Path, locator: dict[str, Any]) -> str:
    if not isinstance(locator, dict):
        raise InvalidLocator("Expected a locator object")
    keys = set(locator)
    if path.suffix == ".pdf" and keys == {"page"}:
        page = locator["page"]
        if type(page) is not int or page < 1:
            raise InvalidLocator("Invalid physical page")
        # pdftotext can clamp a requested page range. Split a whole extraction
        # on physical page breaks and validate the requested page independently.
        text = subprocess.check_output(["pdftotext", "-layout", str(path), "-"], encoding="utf-8")
        pages = text.split("\f")
        if pages and not pages[-1].strip():
            pages.pop()
        return normalized(str(_one(pages, page)))
    if path.suffix in {".xml", ".nxml"} and keys in (
        {"xml_section", "paragraph"},
        {"xml_section", "table"},
    ):
        return _xml(path, locator)
    if path.suffix == ".md" and keys in ({"headings", "paragraph"}, {"headings", "table"}):
        return _markdown(path, locator)
    raise InvalidLocator("Locator does not match the source format")


def locate_indexed(path: Path, locator: dict[str, Any]) -> str:
    """Recover title/abstract text for suite handles pointing into JATS front matter."""
    if path.suffix in {".xml", ".nxml"} and set(locator) == {"article_meta"}:
        fields = {
            "title": "./{*}front/{*}article-meta/{*}title-group/{*}article-title",
            "abstract": "./{*}front/{*}article-meta/{*}abstract",
        }
        location = fields.get(locator["article_meta"])
        if location:
            node = ET.parse(path).find(location)
            if node is not None:
                return _text(node)
        raise InvalidLocator("Absent original article front matter")
    return locate(path, locator)
