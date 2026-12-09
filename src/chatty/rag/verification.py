"""Verify literal source quotations against one snapshot of a corpus."""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from collections.abc import Iterable, Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from chatty.cli_json import EXIT_USAGE, StructuredCLIError
from chatty.corpora import open_readonly_db
from chatty.corpora.citations import quote_citations
from chatty.rag.retrieval import RetrievalError, _require_db, cited_passages


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    handle: str = Field(min_length=1)
    quote: str = Field(min_length=1)
    value: str | int | float | None = None
    unit: str | None = None
    table_row: str | None = None
    table_column: str | None = None
    conditions: list[str] = Field(default_factory=list)


def read_claims(path: Path) -> Iterator[Claim]:
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield Claim.model_validate(json.loads(line))
                except (ValueError, ValidationError) as exc:
                    raise StructuredCLIError(
                        "invalid_argument",
                        f"Invalid claim at line {line_number}: {exc}",
                        exit_code=EXIT_USAGE,
                    ) from exc


_UNSIGNED = (
    r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{1,3}(?: \d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?|[.,]\d+)"
)
_NUMBER = re.compile(
    rf"(?:[+-] *)?{_UNSIGNED}(?: */ *{_UNSIGNED})?"
    r"(?:(?:[eE][+-]?\d+)|(?: *[×·*] *10 *(?:\^ *[+-]?\d+|[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)))?"
)
_TRANSLATE = str.maketrans({"µ": "μ", "−": "-"})
_UNIT_OPERATORS = "/·⋅*^⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹"


def _normalize(text: str) -> tuple[str, list[tuple[int, int]]]:
    """Keep original Python string offsets for each normalized character."""
    parts: list[str] = []
    offsets: list[tuple[int, int]] = []
    i = 0
    while i < len(text):
        end = i + 1
        if text[i].isspace():
            while end < len(text) and text[end].isspace():
                end += 1
            part = " "
        elif text.startswith("+/-", i):
            end = i + 3
            part = "±"
        else:
            while end < len(text) and unicodedata.combining(text[end]):
                end += 1
            part = unicodedata.normalize("NFD", text[i:end]).translate(_TRANSLATE)
        parts.append(part)
        offsets.extend([(i, end)] * len(part))
        i = end
    return "".join(parts), offsets


def _positions(text: str, quote: str, *, unit_only: bool = False) -> Iterator[int]:
    """Exclude fragments of words, numeric tokens and units."""
    protected = {
        p for match in _NUMBER.finditer(text) for p in range(match.start() + 1, match.end())
    }
    core = quote.strip()
    start = text.find(quote)
    while start >= 0:
        left = start + len(quote) - len(quote.lstrip())
        end = left + len(core)
        before, after = text[left - 1 : left] if left else "", text[end : end + 1]
        prefix = text[:left].rstrip()
        suffix = text[end:].lstrip()
        if not (
            left in protected
            or end in protected
            or (before.isalnum() and core[0].isalnum() and not (unit_only and before.isdecimal()))
            or (unit_only and prefix and prefix[-1] in _UNIT_OPERATORS)
            or (
                (core[-1].isalnum() or core[-1] in "°%‰Ω′″")
                and (after.isalnum() or (suffix and suffix[0] in _UNIT_OPERATORS))
            )
            or (after and unicodedata.combining(after))
        ):
            yield start
        start = text.find(quote, start + 1)


def _spans(source: str, quote: str, normalized_quote: str) -> Iterator[tuple[str, list[int]]]:
    normalized, offsets = _normalize(source)
    for at in _positions(normalized, normalized_quote):
        start, end = offsets[at][0], offsets[at + len(normalized_quote) - 1][1]
        original = source[start:end]
        literal = original.find(quote)
        if literal >= 0:
            yield "exact", [start + literal, start + literal + len(quote)]
        elif _normalize(source[start:end])[0] == normalized_quote:
            yield "normalized", [start, end]


def _measurement(quote: str, claim: Claim) -> bool:
    unit = _normalize(claim.unit)[0].strip() if claim.unit else None
    unit_positions = set(_positions(quote, unit, unit_only=True)) if unit else set()
    if claim.value is None:
        return bool(unit_positions)
    value = _normalize(str(claim.value))[0].strip()
    if not _NUMBER.fullmatch(value):
        return False
    for number in _NUMBER.finditer(quote):
        if number.group() != value:
            continue
        if unit is None:
            return True
        suffix = quote[number.end() :]
        gap = re.match(rf" *(?:± *{_UNSIGNED} *)?", suffix)
        if gap and number.end() + gap.end() in unit_positions:
            return True
    return False


PACKED_TABLE_BOUNDARY = re.compile(r"(?<= \|) (?=\| )")


def _table_cell_matches(text: str, span: list[int], claim: Claim) -> bool:
    """Read the contiguous block of pipe rows at the quoted location."""
    # LitKit packs consecutive table paragraphs with one space between the
    # closing and opening pipes. An empty cell has two spaces between pipes.
    start, end = 0, len(text)
    for join in PACKED_TABLE_BOUNDARY.finditer(text):
        if join.end() <= span[0]:
            start = join.end()
        elif join.start() >= span[1]:
            end = join.start()
            break
        else:
            return False
    rows: list[list[tuple[int, int]]] = []
    offset = start
    for line in text[start:end].splitlines(keepends=True):
        pipes = [m.start() for m in re.finditer(r"(?<!\\)\|", line)]
        if len(pipes) >= 3 and not line[: pipes[0]].strip() and not line[pipes[-1] + 1 :].strip():
            rows.append(
                [(offset + a + 1, offset + b) for a, b in zip(pipes, pipes[1:], strict=False)]
            )
        else:
            if rows and rows[-1][-1][1] >= span[0]:
                break
            rows = []
        offset += len(line)
    if not rows:
        return False

    def label(cell: tuple[int, int]) -> str:
        a, b = cell
        return _normalize(text[a:b].replace(r"\|", "|"))[0].strip()

    dividers = [
        i
        for i, row in enumerate(rows)
        if all(re.fullmatch(r":?-{3,}:?", label(cell)) for cell in row)
    ]
    if len(dividers) > 1 or (not dividers and claim.table_column is not None):
        return False
    divider = dividers[0] if dividers else -1
    width = len(rows[divider]) if dividers else max(map(len, rows))
    row_label = _normalize(claim.table_row)[0].strip() if claim.table_row else None
    column_label = _normalize(claim.table_column)[0].strip() if claim.table_column else None
    for row in rows[divider + 1 :]:
        # Flattened JATS can omit the occupied positions beneath a rowspan.
        if len(row) != width or (row_label is not None and label(row[0]) != row_label):
            continue
        for col, (a, b) in enumerate(row):
            if column_label is not None and not any(
                len(header) == width and label(header[col]) == column_label
                for header in rows[:divider]
            ):
                continue
            if claim.value is None and claim.unit is None:
                if a <= span[0] and span[1] <= b:
                    return True
            elif _measurement(_normalize(text[max(span[0], a) : min(span[1], b)])[0], claim):
                return True
    return False


def _conditions(
    conn: sqlite3.Connection, passage: sqlite3.Row, conditions: list[str]
) -> list[dict[str, Any]]:
    ordinal = passage["ord"]
    nearby = conn.execute(
        "SELECT ord, text FROM chunks WHERE paper_id=? AND ord BETWEEN ? AND ? ORDER BY ord",
        (
            passage["paper_id"],
            max(0, ordinal - 1) if ordinal >= 0 else ordinal,
            min(2**63 - 1, ordinal + 1) if ordinal >= 0 else ordinal,
        ),
    )
    texts = [(row["ord"], _normalize(row["text"])[0]) for row in nearby]
    return [
        {
            "condition": c,
            "chunk_ords": [
                n
                for n, t in texts
                if next(_positions(t, _normalize(c)[0].strip()), None) is not None
            ],
        }
        for c in conditions
    ]


def _check(conn: sqlite3.Connection, claim: Claim, visible_end: int | None) -> dict[str, Any]:
    quote = _normalize(claim.quote)[0]
    if not quote.strip() or any(
        x is not None and not str(x).strip()
        for x in (claim.value, claim.unit, claim.table_row, claim.table_column, *claim.conditions)
    ):
        raise StructuredCLIError(
            "invalid_argument",
            "Quote and supplied claim fields must contain text.",
            exit_code=EXIT_USAGE,
        )
    report: dict[str, Any] = {
        "handle": claim.handle,
        "handle_status": "resolved",
        "quote_match": "missing",
        "span": None,
        "missing_numbers": None,
        "supported": False,
    }
    try:
        passages = cited_passages(conn, claim.handle)
    except RetrievalError as exc:
        if exc.code not in {
            "not_found",
            "stale_handle",
            "ambiguous_identifier",
            "invalid_argument",
        }:
            raise
        report.update(handle_status=exc.code, error=exc.to_dict()["error"])
        return report
    numbers: set[str] = set()
    best: tuple[bool, bool, bool] | None = None
    selected = None
    table = claim.table_row is not None or claim.table_column is not None
    for passage in passages:
        text = passage["text"]
        numbers.update(_NUMBER.findall(_normalize(text)[0]))
        conditions = None
        for match, span in _spans(text, claim.quote, quote):
            if visible_end is not None and span[1] > visible_end:
                continue
            cell = not table or _table_cell_matches(text, span, claim)
            if conditions is None:
                conditions = (
                    _conditions(conn, passage, claim.conditions) if claim.conditions else []
                )
            matches_conditions = all(item["chunk_ords"] for item in conditions)
            rank = (cell and matches_conditions, cell, match == "exact")
            if best is None or rank > best:
                best, selected = rank, passage
                report.update(
                    quote_match=match, span=span, chunk_id=passage["id"], chunk_ord=passage["ord"]
                )
                if table:
                    report["table_cell_match"] = cell
                if claim.conditions:
                    report["conditions"] = conditions
            if rank == (True, True, True):
                break
        if best == (True, True, True):
            break
    if selected is not None:
        report["citation_context"] = quote_citations(conn, selected, report["span"])
    report["missing_numbers"] = [
        n for n in dict.fromkeys(_NUMBER.findall(quote)) if n not in numbers
    ]
    supported = best is not None and best[0] and not report["missing_numbers"]
    if claim.value is not None or claim.unit is not None:
        in_quote = _measurement(quote, claim)
        report["measurement_in_quote"] = in_quote
        supported = supported and in_quote
    report["supported"] = supported
    return report


def verify_claims(
    workspace: Path, claims: Iterable[Claim], *, visible_ends: dict[str, int] | None = None
) -> dict[str, Any]:
    with closing(open_readonly_db(_require_db(workspace))) as conn:
        conn.execute("BEGIN")
        results = [
            _check(
                conn, claim, visible_ends.get(claim.handle) if visible_ends is not None else None
            )
            for claim in claims
        ]
    if not results:
        raise StructuredCLIError(
            "invalid_argument", "Supply at least one claim.", exit_code=EXIT_USAGE
        )
    ok = all(row["supported"] for row in results)
    return {"ok": ok, "code": "ok" if ok else "claim_not_supported", "claims": results}
