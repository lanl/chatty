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
from chatty.rag.retrieval import RetrievalError, _require_db, cited_passages


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    handle: str = Field(min_length=1)
    quote: str = Field(min_length=1)
    value: str | int | float | None = None
    unit: str | None = None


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


def _span(source: str, quote: str, normalized_quote: str) -> tuple[str, list[int]] | None:
    normalized, offsets = _normalize(source)
    first = None
    for at in _positions(normalized, normalized_quote):
        start, end = offsets[at][0], offsets[at + len(normalized_quote) - 1][1]
        original = source[start:end]
        literal = original.find(quote)
        if literal >= 0:
            return "exact", [start + literal, start + literal + len(quote)]
        if first is None and _normalize(source[start:end])[0] == normalized_quote:
            first = ("normalized", [start, end])
    return first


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


def _check(conn: sqlite3.Connection, claim: Claim) -> dict[str, Any]:
    quote = _normalize(claim.quote)[0]
    if not quote.strip() or any(
        x is not None and not str(x).strip() for x in (claim.value, claim.unit)
    ):
        raise StructuredCLIError(
            "invalid_argument", "Quote, value and unit must contain text.", exit_code=EXIT_USAGE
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
    for passage in passages:
        text = passage["text"]
        normalized = _normalize(text)[0]
        numbers.update(_NUMBER.findall(normalized))
        match = _span(text, claim.quote, quote)
        if match and (report["span"] is None or match[0] == "exact"):
            report.update(
                quote_match=match[0],
                span=match[1],
                chunk_id=passage["id"],
                chunk_ord=passage["ord"],
            )
            if match[0] == "exact":
                break
    report["missing_numbers"] = [
        n for n in dict.fromkeys(_NUMBER.findall(quote)) if n not in numbers
    ]
    supported = report["span"] is not None and not report["missing_numbers"]
    if claim.value is not None or claim.unit is not None:
        in_quote = _measurement(quote, claim)
        report["measurement_in_quote"] = in_quote
        supported = supported and in_quote
    report["supported"] = supported
    return report


def verify_claims(workspace: Path, claims: Iterable[Claim]) -> dict[str, Any]:
    with closing(open_readonly_db(_require_db(workspace))) as conn:
        conn.execute("BEGIN")
        results = [_check(conn, claim) for claim in claims]
    if not results:
        raise StructuredCLIError(
            "invalid_argument", "Supply at least one claim.", exit_code=EXIT_USAGE
        )
    ok = all(row["supported"] for row in results)
    return {"ok": ok, "code": "ok" if ok else "claim_not_supported", "claims": results}
