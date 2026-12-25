"""Read a corpus's bibliography, passage links, and saved literature discovery edges."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from itertools import islice
from pathlib import Path
from typing import Any

from chatty.corpora.evidence import evidence_handle, parse_evidence_handle, source_digest
from chatty.corpora.registry import open_readonly_db
from chatty.rag.retrieval import (
    ResourceNotFoundError,
    RetrievalError,
    _checked_paper_row,
    _disambiguate_file_handles,
    _paper_select_sql,
    _require_db,
    _resolve_paper_row,
    _row_to_paper_dict,
    _table_columns,
)

_FRAGMENT = re.compile(r"#(chunk|chunk_id|p):(-?\d+)$")


def _paper(db: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
    info = _row_to_paper_dict(row)
    _disambiguate_file_handles(db, [info])
    return {
        k: info[k]
        for k in (
            "handle",
            "paper_id",
            "pmcid",
            "pmid",
            "doi",
            "title",
            "year",
            "source_path",
            "doc_id",
            "retracted",
        )
        if k in info
    }


def _canonical(key: str, text: str) -> str:
    text = text.strip()
    if key == "pmcid" and text.isascii() and text.isdecimal():
        return "PMC" + text
    if key == "doi":
        return re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", text, flags=re.I)
    return text


def _stored_spellings(key: str, value: str) -> Iterator[str]:
    yield value
    if key == "pmcid" and re.fullmatch(r"PMC[0-9]+", value, re.I):
        yield value[3:]
    if key == "doi":
        for prefix in (
            "https://doi.org/",
            "http://doi.org/",
            "https://dx.doi.org/",
            "http://dx.doi.org/",
            "doi:",
            "doi: ",
        ):
            yield prefix + value


def _identifiers(ref: dict[str, Any]) -> Iterator[str]:
    for key in ("pmcid", "pmid", "doi"):
        if value := ref.get(key):
            yield f"{key}:{_canonical(key, str(value))}"


def _targets(db: sqlite3.Connection, refs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    columns = _table_columns(db, "papers")
    select = _paper_select_sql(columns)
    by_key: dict[str, dict[int, dict[str, Any]]] = {}
    grouped: dict[str, set[str]] = {}
    for ref in refs:
        for identifier in _identifiers(ref):
            key, value = identifier.split(":", 1)
            grouped.setdefault(key, set()).update(_stored_spellings(key, value))
        if not any(_identifiers(ref)) and ref.get("title"):
            grouped.setdefault("title", set()).add(str(ref["title"]))
    for key, values in grouped.items():
        if key not in columns:
            continue
        field = f"p.{key}" if key == "pmid" else f"lower(p.{key})"
        ordered = sorted(values)
        for start in range(0, len(ordered), 400):
            batch = ordered[start : start + 400]
            placeholders = ",".join("?" if key == "pmid" else "lower(?)" for _ in batch)
            rows = db.execute(
                f"SELECT {select} FROM papers p WHERE p.{key}<>'' AND {field} IN ({placeholders})",
                batch,
            )
            for row in rows:
                paper = _paper(db, row)
                by_key.setdefault(f"{key}:{_canonical(key, str(paper[key])).casefold()}", {})[
                    paper["paper_id"]
                ] = paper
    out = []
    for ref in refs:
        ids = list(_identifiers(ref))
        keys = ids or ([f"title:{ref['title']}"] if ref.get("title") else [])
        owners = {
            pid: paper
            for key in keys
            for pid, paper in by_key.get(key.casefold(), {}).items()
            if ids
            or not ref.get("year")
            or paper["year"] is None
            or str(paper["year"]) == str(ref["year"])
        }
        owner = next(iter(owners.values())) if len(owners) == 1 else None
        if owner and any(
            owner.get(key) and _canonical(key, str(owner[key])).casefold() != value.casefold()
            for key, value in (identifier.split(":", 1) for identifier in ids)
        ):
            owner = None
        state = (
            "in_corpus" if owner else "ambiguous" if owners else "missing" if ids else "unresolved"
        )
        handle = owner["handle"] if owner else None
        out.append(
            {
                **ref,
                "paper_handle": handle,
                "resolution": state,
                "in_corpus": True if handle else False if state == "missing" else None,
                **({"retracted": True} if owner and owner.get("retracted") else {}),
            }
        )
    return out


def _rids(raw: str | None) -> list[str]:
    try:
        values = json.loads(raw or "[]")
        if not isinstance(values, list) or not all(isinstance(r, str) for r in values):
            raise ValueError
        return values
    except ValueError as exc:
        raise RetrievalError("corrupt_corpus", "Invalid passage reference data.") from exc


def _discoveries(workspace: Path) -> Iterator[tuple[str, str]]:
    seen = set()
    for path in sorted((workspace / "sources/history").glob("*.json")):
        try:
            data = json.loads(path.read_bytes())
            edges = data["edges"]
            for edge in edges:
                pair = edge["citing"], edge["cited"]
                if pair not in seen:
                    seen.add(pair)
                    yield pair
        except (ValueError, KeyError, TypeError) as exc:
            raise RetrievalError("corrupt_corpus", f"Invalid citation history at {path}.") from exc


def _catalog(workspace: Path) -> dict[str, list[str]]:
    by_source: dict[str, list[str]] = {}
    for citing, cited in _discoveries(workspace):
        source = next(_identifiers(_edge_reference(citing)), citing)
        by_source.setdefault(source.casefold(), []).append(cited)
    return by_source


def _edge_reference(identifier: str) -> dict[str, Any]:
    if identifier.upper().startswith("PMC") and identifier[3:].isdecimal():
        return {"pmcid": identifier.upper()}
    kind, _, value = identifier.partition(":")
    if kind in {"doi", "pmid", "pmcid"} and value:
        return {kind: value}
    return {"external_id": identifier}


def _bibliography(db: sqlite3.Connection, pid: int) -> list[dict[str, Any]] | None:
    if "references_json" not in _table_columns(db, "papers"):
        return None
    raw = db.execute("SELECT references_json FROM papers WHERE id=?", (pid,)).fetchone()[0]
    if raw is None:
        return None
    try:
        refs = json.loads(raw)
        if not isinstance(refs, list) or not all(isinstance(r, dict) for r in refs):
            raise ValueError
        return refs
    except ValueError as exc:
        raise RetrievalError("corrupt_corpus", f"Invalid bibliography on paper {pid}.") from exc


def _passage_rids(db: sqlite3.Connection, pid: int, handle: str) -> set[str] | None:
    parsed = parse_evidence_handle(handle)
    fragment = _FRAGMENT.search(handle)
    if parsed:
        kind, ordinal = "chunk", parsed[1]
    elif fragment:
        kind, raw = fragment.groups()
        if len(raw.lstrip("-")) > 19 or not -(2**63) <= int(raw) < 2**63:
            raise ResourceNotFoundError(f"Invalid passage location {handle!r}.")
        ordinal = int(raw)
    else:
        return None
    keys = _table_columns(db, "chunks")
    column = {"p": "page", "chunk": "ord", "chunk_id": "id"}[kind]
    if column not in keys:
        raise ResourceNotFoundError(f"No passage at {handle!r}.")
    field = "cited_refs" if "cited_refs" in keys else "NULL"
    rows = db.execute(
        f"SELECT {field} FROM chunks WHERE paper_id=? AND {column}=?", (pid, ordinal)
    ).fetchall()
    if not rows:
        raise ResourceNotFoundError(f"No passage at {handle!r}.")
    return {rid for (raw_refs,) in rows for rid in _rids(raw_refs)}


def _references(
    db: sqlite3.Connection,
    catalog: dict[str, list[str]],
    info: dict[str, Any],
    handle: str,
    *,
    missing: bool,
) -> tuple[str, list[dict[str, Any]]]:
    bibliography = _bibliography(db, info["paper_id"])
    rids = _passage_rids(db, info["paper_id"], handle)
    refs = [
        dict(r, origin="bibliography")
        for r in (bibliography or [])
        if rids is None or r.get("id") in rids
    ]
    mentioned = rids
    if rids is None and "cited_refs" in _table_columns(db, "chunks"):
        mentioned = {
            rid
            for (raw,) in db.execute(
                "SELECT cited_refs FROM chunks WHERE paper_id=? AND cited_refs IS NOT NULL",
                (info["paper_id"],),
            )
            for rid in _rids(raw)
        }
    if mentioned:
        refs.extend(
            {"id": ref_id, "origin": "unresolved_xref"}
            for ref_id in sorted(mentioned - {r.get("id") for r in refs})
        )
    if rids is None:
        selected = {key.casefold() for ref in refs for key in _identifiers(ref)}
        for endpoint in dict.fromkeys(
            endpoint for key in _identifiers(info) for endpoint in catalog.get(key.casefold(), ())
        ):
            item = _edge_reference(endpoint)
            ids = {key.casefold() for key in _identifiers(item)}
            if selected.isdisjoint(ids):
                refs.append({**item, "origin": "discovery"})
                selected.update(ids)
    state = (
        "unavailable"
        if bibliography is None
        else "partial"
        if any(
            r.get("origin") == "unresolved_xref"
            or (not any(_identifiers(r)) and not r.get("title"))
            for r in refs
        )
        else "available"
    )
    if missing:
        return state, [r for r in _targets(db, refs) if r["resolution"] == "missing"]
    return state, refs


def references(
    workspace: Path, identifier: str, *, missing: bool, limit: int, offset: int
) -> dict[str, Any]:
    with closing(open_readonly_db(_require_db(workspace))) as db:
        db.execute("BEGIN")
        info = _paper(db, _checked_paper_row(db, identifier))
        state, refs = _references(db, _catalog(workspace), info, identifier, missing=missing)
        return {
            "paper": info,
            "handle": identifier,
            "bibliography": state,
            "total": len(refs),
            "references": refs[offset : offset + limit]
            if missing
            else _targets(db, refs[offset : offset + limit]),
            "next_offset": offset + limit if offset + limit < len(refs) else None,
        }


def cited_by(
    workspace: Path,
    identifier: str,
    *,
    limit: int,
    offset: int,
    passage_limit: int | None = None,
    passage_offset: int = 0,
) -> dict[str, Any]:
    with closing(open_readonly_db(_require_db(workspace))) as db:
        db.execute("BEGIN")
        target = _paper(db, _checked_paper_row(db, identifier))
        ids = list(_identifiers(target))
        if target["title"]:
            ids.append("title:" + target["title"])
        papers: set[int] = set()
        indexed = bool(_table_columns(db, "citation_targets"))
        if indexed and ids:
            marks = ",".join("?" for _ in ids)
            papers.update(
                row[0]
                for row in db.execute(
                    f"SELECT paper_id FROM citation_targets WHERE identifier IN ({marks})", ids
                )
            )
        catalog = _catalog(workspace)
        keys = {key.casefold() for key in ids}
        for citing, discovered in catalog.items():
            if any(
                not keys.isdisjoint(key.casefold() for key in _identifiers(_edge_reference(cited)))
                for cited in discovered
            ):
                try:
                    papers.add(_resolve_paper_row(db, citing)["paper_id"])
                except ResourceNotFoundError:
                    continue
        hits: list[dict[str, Any]] = []
        total = 0
        for pid in sorted(papers):
            paper = _paper(db, _resolve_paper_row(db, f"paper:{pid}"))
            state, refs = _references(db, catalog, paper, str(paper["handle"]), missing=False)
            matches = [r for r in _targets(db, refs) if r["paper_handle"] == target["handle"]]
            if not matches:
                continue
            total += 1
            if total <= offset or len(hits) >= limit:
                continue
            rids = {r["id"] for r in matches if r.get("id")}
            passages: list[str] = []
            passage_count = 0
            if rids and "cited_refs" in _table_columns(db, "chunks"):
                identity = source_digest(
                    paper["doc_id"], paper["doi"], paper["source_path"], paper["title"]
                )
                for ordinal, text, raw in db.execute(
                    "SELECT ord,text,cited_refs FROM chunks WHERE paper_id=? AND cited_refs IS NOT NULL ORDER BY ord",
                    (pid,),
                ):
                    if rids.intersection(_rids(raw)):
                        passage_count += 1
                        if passage_count <= passage_offset or (
                            passage_limit is not None and len(passages) >= passage_limit
                        ):
                            continue
                        passages.append(
                            evidence_handle(
                                f"{paper['handle']}#chunk:{ordinal}", ordinal, text, identity
                            )
                        )
            hit: dict[str, Any] = {"paper": paper, "bibliography": state, "passages": passages}
            if passage_limit is not None or passage_offset:
                following = passage_offset + len(passages)
                hit.update(
                    total_passages=passage_count,
                    next_passage_offset=following if following < passage_count else None,
                )
            hits.append(hit)
        return {
            "paper": target,
            "citation_index": "available" if indexed else "unavailable",
            "total": total,
            "cited_by": hits,
            "next_offset": offset + limit if offset + limit < total else None,
        }


def graph(workspace: Path, *, limit: int, offset: int) -> dict[str, Any]:
    with closing(open_readonly_db(_require_db(workspace))) as db:
        db.execute("BEGIN")
        paper_cols = _table_columns(db, "papers")
        columns = _paper_select_sql(paper_cols)
        catalog = _catalog(workspace)
        unavailable = db.execute(
            "SELECT COUNT(*) FROM papers"
            + (" WHERE references_json IS NULL" if "references_json" in paper_cols else "")
        ).fetchone()[0]

        def edges() -> Iterator[dict[str, Any]]:
            external = set(catalog)
            for row in db.execute(f"SELECT {columns} FROM papers p ORDER BY p.id"):
                info = _paper(db, row)
                _, refs = _references(db, catalog, info, info["handle"], missing=False)
                external.difference_update(key.casefold() for key in _identifiers(info))
                emitted: set[str] = set()
                for pos, ref in enumerate(_targets(db, refs), 1):
                    target = ref["paper_handle"] or next(
                        _identifiers(ref),
                        ref.get("external_id") or f"{info['handle']}#reference:{pos}",
                    )
                    if target in emitted:
                        continue
                    emitted.add(target)
                    yield {
                        "citing": info["handle"],
                        "cited": target,
                        "in_corpus": ref["in_corpus"],
                        "origin": ref["origin"],
                    }

            for source in sorted(external):
                for ref in _targets(db, [_edge_reference(target) for target in catalog[source]]):
                    endpoint = ref["paper_handle"] or next(
                        _identifiers(ref), ref.get("external_id")
                    )
                    yield {
                        "citing": source,
                        "cited": endpoint,
                        "in_corpus": ref["in_corpus"],
                        "origin": "discovery",
                    }

        page = list(islice(edges(), offset, offset + limit + 1))
        return {
            "edges": page[:limit],
            "unavailable_bibliographies": unavailable,
            "next_offset": offset + limit if len(page) > limit else None,
        }


def quote_citations(
    db: sqlite3.Connection, passage: sqlite3.Row, span: list[int]
) -> dict[str, Any]:
    """Localize visible bibliography labels; older indexes only store passage-level IDs."""
    context: dict[str, Any] = {
        "status": "unavailable",
        "sentence_references": [],
        "passage_references": [],
    }
    if "cited_refs" not in _table_columns(db, "chunks"):
        return context
    raw = db.execute("SELECT cited_refs FROM chunks WHERE id=?", (passage["id"],)).fetchone()[0]
    ids = _rids(raw)
    if not ids:
        context["status"] = "no_indexed_markers"
        return context
    bibliography = _bibliography(db, passage["paper_id"]) or []
    entries = {ref["id"]: ref for ref in bibliography if ref.get("id")}
    refs = [entries.get(rid, {"id": rid}) for rid in dict.fromkeys(ids)]
    if "retracted" in _table_columns(db, "papers"):
        refs = [
            {**ref, "retracted": True} if target.get("retracted") else ref
            for ref, target in zip(refs, _targets(db, refs), strict=True)
        ]
    context["passage_references"] = refs
    text = passage["text"]
    # Split at visible sentence endings and line boundaries. Work only with text
    # positions here: citation IDs are stored once per passage, without offsets.
    boundaries = [
        0,
        *(m.end() for m in re.finditer(r"""[.!?]["'”’)\]]*\s+|\n+""", text)),
        len(text),
    ]
    start = max(at for at in boundaries if at <= span[0])
    end = min(at for at in boundaries if at >= span[1])
    if not text[:start].strip() and not text[end:].strip():
        context.update(status="sentence_marker", sentence_references=refs)
        return context

    def has_label(group: str, label: str) -> bool:
        for part in re.split(r"\s*[,;]\s*", group.strip()):
            if part == label:
                return True
            interval = re.fullmatch(r"([0-9]{1,9})\s*[-–]\s*([0-9]{1,9})", part)
            if (
                interval
                and re.fullmatch(r"[0-9]{1,9}", label)
                and int(interval[1]) <= int(label) <= int(interval[2])
            ):
                return True
        return False

    groups = list(re.finditer(r"\[([^\[\]\n]+)\]", text))
    inferred = []
    for ref in refs:
        label = str(ref.get("label") or "").strip(" []().")
        if not label:
            continue
        locations = [m for m in groups if has_label(m[1], label)]
        if locations and all(start <= m.start() and m.end() <= end for m in locations):
            inferred.append(ref)
    context.update(
        status="inferred_sentence_marker" if inferred else "passage_only",
        sentence_references=inferred,
    )
    return context
