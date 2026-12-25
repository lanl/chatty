"""Verify literal source quotations against one snapshot of a corpus."""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from bisect import bisect_right
from collections.abc import Iterable, Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from chatty.cli_json import EXIT_USAGE, StructuredCLIError
from chatty.corpora import open_readonly_db
from chatty.corpora.citations import quote_citations
from chatty.rag.retrieval import RetrievalError, _require_db, cited_passages, is_retracted


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    handle: str = Field(min_length=1)
    quote: str = Field(min_length=1)
    value: str | int | float | None = None
    unit: str | None = None
    table_row: str | None = None
    table_column: str | None = None
    conditions: list[str] = Field(default_factory=list)

    def has_text(self) -> bool:
        return all(
            x is None or str(x).strip()
            for x in (
                self.quote,
                self.value,
                self.unit,
                self.table_row,
                self.table_column,
                *self.conditions,
            )
        )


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
# Whitespace is normalized. Treat 55-60 and 55 - 60 as ranges but preserve
# the sign in adjacent signed readings such as "10 -60".
_DIGIT = r"[\d⁰¹²³⁴⁵⁶⁷⁸⁹]"
_RANGE_DASH = re.compile(rf"(?:(?<={_DIGIT})-|(?<={_DIGIT} )- )(?= *[.,]?\d)")
_NUMBER = re.compile(
    rf"(?:(?!{_RANGE_DASH.pattern})[+-] *)?{_UNSIGNED}(?: */ *{_UNSIGNED})?"
    r"(?:(?:[eE][+-]?\d+)|(?: *[×·*] *10 *(?:\^ *[+-]?\d+|[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)))?"
)
_TRANSLATE = str.maketrans({"µ": "μ", "−": "-"})
_UNIT_OPERATORS = "/·⋅*^⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹"
# In flattened text cm−1 and cm-1 normalize to the same token. A space
# can also multiply units, as in mg L−1 or mL min⁻¹. For an additional
# factor, limit ambiguous hyphens to common powers to leave IL-1, B-12
# and Fe-56 alone. A scientific exponent like 1.7e-5 ends a number.
_UNIT_FACTOR = r"(?:[a-zμ][A-Za-z]{0,3}|[A-Z][a-z]{0,2}|[°Ω]C?)"
_UNIT_POWER = r"(?:-[1-3]|[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+| *\^ *[+-]?[0-9]+)"
_UNIT_END = re.compile(rf"[A-Za-zμΩ°%‰′″](?<!\d[eE]){_UNIT_POWER}?$")
_UNIT_CONTINUATION = re.compile(rf"(?:-[0-9]+| {_UNIT_FACTOR}{_UNIT_POWER})(?!\w|[.,]\d)")
_UPPER_ENDPOINT = re.compile(rf"-{_UNSIGNED} *")
_METRIC_SYMBOL = re.compile(
    r"[qryzafpnμmcdhkMGTPEZYRQ]?(Hz|mol|Pa|W|V|A|L|M|J|N|K|g|m|s)(?![A-Za-z])"
)
_POWER_END = re.compile(r"[A-Za-zμΩ°](?<!\d[eE])(?:-\d+| *\^ *[+-]?\d+)$")
_PERCENT_UNITS = ("%", "percent", "per cent")
_PERCENT_AT_END = re.compile(r"(?:%|\bpercent|\bper cent)$")
# Only > can finish an ASCII arrow (-> or =>). A minus may instead
# belong to an ion before a bound, as in "Cl−<10 mg/L".
_QUALIFIER_AT_END = re.compile(r"(?:(?<![-=])>|[<＜＞≤≥⩽⩾≦≧≲≳≪≫±∓]|[<>＜＞] ?[=＝])$")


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


def _ends_in_measurement(text: str, end: int, number_ends: list[int]) -> bool:
    """Look back in the source, even if the quote starts at the unit."""
    index = bisect_right(number_ends, end)
    if not index:
        return False
    # A unit can follow a complete number (including its exponent), with
    # optional spaces around the operators in a compound unit like m / s².
    tail = text[number_ends[index - 1] : end].strip()
    # A space may also multiply short unit symbols, as in "kg m/s²".
    compact = re.sub(r" *[/·⋅*^] *", "/", tail)
    if " " not in compact:
        return True
    return all(re.fullmatch(r"[^\W\d_]{1,3}", part) for part in re.split(r"[ /]", compact))


def _continues_unit(text: str, end: int, number_ends: list[int]) -> bool:
    if not _UNIT_CONTINUATION.match(text, end) or not _UNIT_END.search(text, 0, end):
        return False
    # In "5 mg/kg-10 mg/kg" the dash starts a second measurement.
    # Look strictly before end so a final power in "5 cm-1" is part
    # of the repeated unit, not the value at the lower endpoint.
    upper = _UPPER_ENDPOINT.match(text, end)
    index = bisect_right(number_ends, end - 1)
    if not upper:
        return True
    while index and _POWER_END.search(text, 0, number_ends[index - 1]):
        index -= 1
    if not index:
        return True
    unit = text[number_ends[index - 1] : end].lstrip()
    following = text[upper.end() :]
    # A range may change scale, as in "20 Hz-20 kHz". The remaining
    # factors and powers must still match.
    low, high = _METRIC_SYMBOL.match(unit), _METRIC_SYMBOL.match(following)
    if low and high and low[1] == high[1]:
        unit, following = unit[low.end() :], following[high.end() :]
    return not following.startswith(unit) or bool(re.match(r"\w|-\d", following[len(unit) :]))


def _positions(
    text: str,
    quote: str,
    *,
    unit_only: bool = False,
    unit_claim: bool = False,
    source: str = "",
    offsets: list[tuple[int, int]] | None = None,
) -> Iterator[int]:
    """Exclude fragments of words, numeric tokens and units."""
    numbers = list(_NUMBER.finditer(text))
    protected = {p for match in numbers for p in range(match.start() + 1, match.end())}
    number_ends = [match.end() for match in numbers]
    core = quote.strip()
    start = text.find(quote)
    while start >= 0:
        left = start + len(quote) - len(quote.lstrip())
        end = left + len(core)
        before, after = text[left - 1 : left] if left else "", text[end : end + 1]
        prefix = text[:left].rstrip()
        suffix = text[end:].lstrip()
        # Normalization maps a minus to a hyphen. Consult the original
        # character so the charge in "Cl−>10" cannot create an ASCII arrow.
        charge_before_bound = (
            prefix.endswith("->")
            and offsets is not None
            and source[offsets[len(prefix) - 2][0]] == "−"
        )
        if not (
            left in protected
            or end in protected
            # A cropped quote must not turn a separator into a minus sign,
            # even when the same negative number appears elsewhere.
            or _RANGE_DASH.match(text, left)
            # A bound like "> 10 µM" or the error in "0.6 ± 0.2 µM" is not the measured value.
            or (
                (core[0].isdigit() or core[0] in "+-.,")
                and (charge_before_bound or _QUALIFIER_AT_END.search(prefix))
            )
            or (core[0] in "=＝" and prefix.endswith(("<", ">", "＜", "＞")))
            or (before.isalnum() and core[0].isalnum() and not (unit_only and left in number_ends))
            or (
                unit_only
                and prefix
                and prefix[-1] in _UNIT_OPERATORS
                # The superscript closing 3 × 10⁻⁴ is an exponent, not a unit operator.
                and len(prefix) not in number_ends
            )
            or (
                (core[-1].isalnum() or core[-1] in "°%‰Ω′″")
                and (
                    (after.isalnum() and after not in _UNIT_OPERATORS)
                    or (
                        _continues_unit(text, end, number_ends)
                        and (
                            unit_only or unit_claim or _ends_in_measurement(text, end, number_ends)
                        )
                    )
                    or (
                        suffix
                        and suffix[0] in _UNIT_OPERATORS
                        and (
                            suffix[0] in "·⋅^⁻⁺"
                            or unit_only
                            or unit_claim
                            or _ends_in_measurement(text, end, number_ends)
                        )
                    )
                )
            )
            or (after and unicodedata.combining(after))
            or (_PERCENT_AT_END.search(core) and re.match(r"(?:per\b|points?\b)", suffix, re.I))
        ):
            yield start
        start = text.find(quote, start + 1)


def _spans(
    source: str, quote: str, normalized_quote: str, *, unit_claim: bool
) -> Iterator[tuple[str, list[int]]]:
    normalized, offsets = _normalize(source)
    for at in _positions(
        normalized, normalized_quote, unit_claim=unit_claim, source=source, offsets=offsets
    ):
        start, end = offsets[at][0], offsets[at + len(normalized_quote) - 1][1]
        original = source[start:end]
        literal = original.find(quote)
        if literal >= 0:
            yield "exact", [start + literal, start + literal + len(quote)]
        elif _normalize(source[start:end])[0] == normalized_quote:
            yield "normalized", [start, end]


def _unit_spellings(unit: str) -> tuple[str, ...]:
    return _PERCENT_UNITS if unit in _PERCENT_UNITS else (unit,)


def table_statement_measurement(claim: Claim, statement: str) -> tuple[Claim, str | None]:
    """Check the generated statement's scalar before verifying its table citation."""
    if not (claim.table_row and claim.table_column):
        return claim, None
    text = _normalize(statement)[0]
    # A named coordinate such as "Gear 1" may itself contain a number.
    for field in (claim.table_row, claim.table_column):
        label = _normalize(field)[0].strip()
        if _NUMBER.search(label) and not _NUMBER.fullmatch(label):
            text = re.sub(rf"(?<!\w){re.escape(label)}(?!\w)", " ", text, flags=re.IGNORECASE)
    numbers = list(_NUMBER.finditer(text))
    if not numbers:
        if claim.value is None and "|" in claim.quote and _NUMBER.search(claim.quote):
            return claim, "State which value the row quotation supports."
        return claim, None
    value = numbers[0].group()
    end = numbers[0].end()
    if len(numbers) == 2 and text[end : numbers[1].start()].strip() == "±":
        # The table matcher will locate this nominal value in the named cell.
        # Check its uncertainty at that same, unique occurrence in the quote.
        quote = _normalize(claim.quote)[0]
        nominal = [m for m in _NUMBER.finditer(quote) if m.group() == value]
        uncertainty = numbers[1].group()
        if not nominal:
            return claim, "Quote the cell containing the stated uncertainty."
        error = re.match(r" *± *", quote[nominal[0].end() :])
        deviation = _NUMBER.match(quote, nominal[0].end() + error.end()) if error else None
        if deviation is None or deviation.group() != uncertainty:
            return claim, "The stated uncertainty differs from the quoted measurement."
        if any(m.start() != deviation.start() for m in nominal[1:]):
            return claim, "Quote the cell containing the stated uncertainty."
        end = numbers[1].end()
    elif len(numbers) != 1:
        return claim, "A table statement needs one unambiguous measured value."
    if claim.value is not None and _normalize(str(claim.value))[0].strip() != value:
        return claim, "The structured value differs from the table statement."
    # Read an adjacent explicit unit literally, including compound units and
    # percent spellings. A prose qualifier may require a shorter statement.
    suffix = text[end:].lstrip()
    token = re.match(
        r"(?:per cent\b|percentage points?\b|[^\s.,;:!?()]+)"
        r"(?:\s+(?:per\s+[^\s.,;:!?()]+|points?\b)|\s*[/·⋅*^]\s*[^\s.,;:!?()]+)*",
        suffix,
    )
    stated_unit = token.group() if token else None
    if (
        claim.unit
        and stated_unit
        and stated_unit not in _unit_spellings(_normalize(claim.unit)[0].strip())
    ):
        return claim, "The structured unit differs from the table statement."
    return claim.model_copy(update={"value": value, "unit": claim.unit or stated_unit}), None


def _measurement(quote: str, claim: Claim) -> bool:
    unit = _normalize(claim.unit)[0].strip() if claim.unit else None
    unit_positions: set[int] = set()
    if unit:
        for spelling in _unit_spellings(unit):
            unit_positions.update(_positions(quote, spelling, unit_only=True))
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


def _table_match(text: str, span: list[int], claim: Claim, visible_end: int) -> str | None:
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
            return None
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
        return None

    def label(cell: tuple[int, int]) -> str:
        a, b = cell
        return _normalize(text[a:b].replace(r"\|", "|"))[0].strip()

    dividers = [
        i
        for i, row in enumerate(rows)
        if all(re.fullmatch(r":?-{3,}:?", label(cell)) for cell in row)
    ]
    if len(dividers) > 1 or (not dividers and claim.table_column is not None):
        return None
    divider = dividers[0] if dividers else -1
    width = len(rows[divider]) if dividers else max(map(len, rows))
    row_label = _normalize(claim.table_row)[0].strip() if claim.table_row else None
    column_label = _normalize(claim.table_column)[0].strip() if claim.table_column else None
    headers = [list(map(label, row)) for row in rows[: max(0, divider)] if len(row) == width]
    columns = [
        col
        for col in range(width)
        if column_label is None or any(header[col] == column_label for header in headers)
    ]
    # Flattened JATS can omit the occupied positions beneath a rowspan.
    data_rows = [row for row in rows[divider + 1 :] if len(row) == width]
    if row_label is not None:
        row_headers = {header[0] for header in headers if header[0]}
        data_rows = [
            row
            for row in data_rows
            if row_label == label(row[0])
            or any(row_label == f"{heading}: {label(row[0])}" for heading in row_headers)
        ]
    for row in data_rows:
        for col in columns:
            a, b = row[col]
            if b <= span[0] or a >= span[1]:
                continue
            quoted_cell = _normalize(text[max(span[0], a) : min(span[1], b)])[0]
            if claim.value is None and claim.unit is None:
                if a <= span[0] and span[1] <= b:
                    return "cell"
            elif _measurement(quoted_cell, claim):
                return "cell"

            # A full-row quotation can supply a unitless scalar. Require the
            # complete cell, its coordinates and a visible closing delimiter.
            scalar = label((a, b))
            if not (
                row_label
                and column_label
                and len(columns) == len(data_rows) == 1
                and b < visible_end
                and _NUMBER.fullmatch(scalar)
                and quoted_cell.strip() == scalar
                and row[0][0] - 1 <= span[0]
                and span[1] <= row[-1][1] + 1
            ):
                continue
            if claim.value is None and claim.unit is None:
                if len(_NUMBER.findall(_normalize(claim.quote)[0])) == 1:
                    return "cell"
            elif claim.value is not None and claim.unit:
                if _normalize(str(claim.value))[0].strip() != scalar:
                    continue
                # A unit may qualify the named column, e.g. "Efficiency (%)".
                # Do not borrow a unit from a neighboring column or a cell.
                annotation = re.search(r"(?:\(([^()]+)\)|\[([^\[\]]+)\])$", column_label)
                header_unit = (
                    (annotation.group(1) or annotation.group(2)).strip()
                    if annotation
                    else column_label
                )
                if header_unit in _unit_spellings(_normalize(claim.unit)[0].strip()):
                    return "column_unit"
    return None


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
    texts = [(row["ord"], row["text"], *_normalize(row["text"])) for row in nearby]
    return [
        {
            "condition": c,
            "chunk_ords": [
                n
                for n, source, t, offsets in texts
                if next(
                    _positions(t, _normalize(c)[0].strip(), source=source, offsets=offsets), None
                )
                is not None
            ],
        }
        for c in conditions
    ]


def _check(conn: sqlite3.Connection, claim: Claim, visible_end: int | None) -> dict[str, Any]:
    quote = _normalize(claim.quote)[0]
    if not claim.has_text():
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
    if is_retracted(conn, passages[0]["paper_id"]):
        report["retracted"] = True
    numbers: set[str] = set()
    best: tuple[bool, bool, bool] | None = None
    selected = None
    table = claim.table_row is not None or claim.table_column is not None
    for passage in passages:
        text = passage["text"]
        numbers.update(_NUMBER.findall(_normalize(text)[0]))
        conditions = None
        for match, span in _spans(text, claim.quote, quote, unit_claim=bool(claim.unit)):
            if visible_end is not None and span[1] > visible_end:
                continue
            table_match = (
                _table_match(
                    text, span, claim, visible_end if visible_end is not None else len(text)
                )
                if table
                else None
            )
            cell = not table or table_match is not None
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
                    if claim.unit and claim.value is not None:
                        report["measurement_unit_in_column"] = table_match == "column_unit"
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
        supported = supported and (in_quote or report.get("measurement_unit_in_column", False))
    report["supported"] = supported
    return report


def retraction_warnings(claims: list[dict[str, Any]]) -> dict[str, list[str]]:
    numbers = [str(n) for n, claim in enumerate(claims, 1) if claim.get("retracted")]
    if not numbers:
        return {}
    return {"warnings": [f"Citations from papers marked as retracted: {', '.join(numbers)}."]}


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
