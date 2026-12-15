"""Add indexed passages from a named local document to a cited-answer prompt."""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from chatty.corpora import open_readonly_db
from chatty.rag.retrieval import (
    PassageHit,
    RetrievalError,
    _bound_chunk_dicts,
    _budgeted_passages,
    _chunk_select_sql,
    _exact_hit,
    _exact_search_chunks,
    _paper_select_sql,
    _require_db,
    _resolve_paper_row,
    _row_to_paper_dict,
    _table_columns,
)

SOURCE_ONLY = re.compile(
    r"\b(?:(?:use|using|cite|citing|consult|from|in)\s+(?:only|solely|exclusively)|"
    r"(?:based|rely|relying)\s+(?:only|solely|exclusively)\s+on)\s+([^,;?!\n]+)",
    re.I,
)
_EXT = r"\.(?:pdf|txt|md|xml|html?)"
_QUOTED_FILE = re.compile(
    r"""(?P<q>["'`])(?:file:)?(?P<path>[^"'\n`]+?""" + _EXT + r")(?P=q)", re.I
)
_FILE = re.compile(r"(?<![\w./-])(?:file:)?([\w./-]+" + _EXT + r")(?![\w/-]|\.\w)", re.I)


def included_sources(directive: re.Match[str]) -> str:
    return re.split(
        r"\s+(?:(?:but\s+)?not|except|excluding)\b", directive[1], maxsplit=1, flags=re.I
    )[0]


def passage_id(hit: dict[str, Any]) -> str:
    return str(
        hit.get("evidence_handle")
        or hit["handle"].rsplit("#", 1)[0] + f"#chunk_id:{hit['chunk_id']}"
    )


@dataclass
class DocumentCoverage:
    document: str
    indexed: int
    abstract_only: bool
    lengths: dict[str, int]

    def report(self, visible: dict[str, int]) -> dict[str, Any]:
        shown = sum(handle in visible for handle in self.lengths)
        whole = sum(visible.get(handle) == length for handle, length in self.lengths.items())
        return {
            "document": self.document,
            "indexed_passages": self.indexed,
            "passages_shown": shown,
            "visible_passages": [
                {"handle": handle, "characters": length}
                for handle, length in visible.items()
                if handle in self.lengths
            ],
            "passages_shown_in_full": whole,
            "all_indexed_text_shown": self.indexed > 0 and whole == self.indexed,
            "abstract_only": self.abstract_only,
        }


def file_mentions(question: str, hits: list[dict[str, Any]]) -> dict[str, set[str]]:
    """Map candidate file names to the phrases that identified them."""
    spans = [(m.start(), m.end(), m["path"]) for m in _QUOTED_FILE.finditer(question)]
    paths = {str(hit["source_path"]) for hit in hits if hit.get("source_path")}
    for path in paths:
        for identifier in {path, Path(path).name}:
            pattern = r"(?<![\w./-])" + re.escape(identifier) + r"(?![\w/-]|\.\w)"
            spans.extend(
                (m.start(), m.end(), identifier) for m in re.finditer(pattern, question, re.I)
            )
    spans.extend((m.start(), m.end(), m[1]) for m in _FILE.finditer(question))
    names = {
        name: {name}
        for a, b, name in spans
        if not any(c <= a and b <= d and d - c > b - a for c, d, _ in spans)
    }
    # A multiword filename stem can be used in prose, as in "the field recorder manual".
    # Require a source noun so a question about the device alone keeps ordinary retrieval.
    for path in paths:
        words = re.findall(r"[^\W_]+", Path(path).stem)
        if len(words) < 2:
            continue
        stem = r"[\s_-]+".join(map(re.escape, words))
        for match in re.finditer(
            rf"(?<!\w){stem}\s+(?:manual|report|paper|document|file)\b", question, re.I
        ):
            names.setdefault(Path(path).name, set()).add(match[0])
    return names


def _named_file(question: str, hits: list[dict[str, Any]]) -> str | None:
    names = file_mentions(question, hits)
    return next(iter(names)) if len(names) == 1 else None


def _document_size(db: sqlite3.Connection, pid: int) -> tuple[int, int, int]:
    cols = _table_columns(db, "chunks")
    abstract = []
    if "ord" in cols:
        abstract.append("ord < 0")
    if "section" in cols:
        abstract.append("lower(section) = 'abstract'")
    is_abstract = " OR ".join(abstract) or "0"
    count, chars, abstracts = db.execute(
        f"SELECT count(*), coalesce(sum(length(text)), 0), "
        f"sum(CASE WHEN {is_abstract} THEN 1 ELSE 0 END) FROM chunks WHERE paper_id = ? AND length(trim(text)) > 0",
        (pid,),
    ).fetchone()
    return count, chars, abstracts or 0


def _document_passages(db: sqlite3.Connection, pid: int, limit: int) -> list[PassageHit]:
    cols = _table_columns(db, "chunks")
    fields = _paper_select_sql(_table_columns(db, "papers"))
    order = "c.ord, c.id" if "ord" in cols else "c.id"
    rows = db.execute(
        f"SELECT {_chunk_select_sql(cols)}, {fields} FROM chunks c "
        f"JOIN papers p ON p.id=c.paper_id WHERE p.id=? AND length(trim(c.text)) > 0 ORDER BY {order} LIMIT ?",
        (pid, limit),
    )
    return [_exact_hit(item, 0) for item in rows]


@dataclass
class NamedFile:
    record: dict[str, Any]
    passages: list[dict[str, Any]] | None
    coverage: DocumentCoverage


def compact_file(workspace: Path, name: str, max_chars: int) -> NamedFile | None:
    """Resolve against the entire index, reading all passages only for a small file."""
    with closing(open_readonly_db(_require_db(workspace))) as db:
        db.execute("BEGIN")
        if "source_path" not in _table_columns(db, "papers"):
            return None
        # Match the case-insensitive source scope even when discovery missed
        # a second spelling. Prefer the longest mounted path over a suffix.
        candidates = [name]
        if name.startswith("/"):
            candidates.extend(name[i + 1 :] for i, char in enumerate(name) if char == "/")

        # SQLite NOCASE is ASCII-only. Use the same Unicode matching as
        # _Paper.mentions, limiting Python calls to plausible path lengths.
        def owners_of(candidate: str, *, basename: bool = False) -> list[sqlite3.Row]:
            pattern = re.compile(re.escape(candidate), re.I)
            db.create_function(
                "matches_path", 1, lambda value: bool(pattern.fullmatch(value)), deterministic=True
            )
            field = "substr(source_path, -?)" if basename else "source_path"
            condition = "length(source_path) = ?" if not basename else "source_path IS NOT NULL"
            return db.execute(
                f"SELECT id FROM papers WHERE {condition} AND matches_path({field}) LIMIT 2",
                (len(candidate),),
            ).fetchall()

        for candidate in candidates:
            owners = owners_of(candidate)
            if owners:
                break
        if not owners and "/" not in name:
            owners = owners_of("/" + name, basename=True)
        if len(owners) != 1:
            return None
        pid = owners[0]["id"]
        record = _row_to_paper_dict(_resolve_paper_row(db, f"paper:{pid}"))
        count, chars, abstracts = _document_size(db, pid)
        coverage = DocumentCoverage(
            record["source_path"], count, bool(count and abstracts == count), {}
        )
        if chars > max_chars or count > max_chars:
            return NamedFile(record, None, coverage)
        passages, clipped = _budgeted_passages(db, _document_passages(db, pid, count), max_chars)
        return NamedFile(record, None if clipped else passages, coverage)


def expand_named_file(
    workspace: Path, question: str, hits: list[dict[str, Any]], max_chars: int
) -> tuple[list[dict[str, Any]], DocumentCoverage | None]:
    name = _named_file(question, hits)
    if name is None:
        return hits, None
    directive = SOURCE_ONLY.search(question)
    exclusive = bool(
        directive
        and _named_file(included_sources(directive), hits) == name
        and not re.search(r"[?;]", question[: directive.start()])
    )
    with closing(open_readonly_db(_require_db(workspace))) as db:
        db.execute("BEGIN")
        try:
            row = _resolve_paper_row(db, name)
        except RetrievalError as exc:
            if not exclusive and exc.code in {"not_found", "ambiguous_identifier"}:
                return hits, None
            raise
        pid = row["paper_id"]
        count, chars, abstracts = _document_size(db, pid)
        named = [h for h in hits if h.get("paper_id") == pid]
        if exclusive:
            hits = named
        others = [h for h in hits if h.get("paper_id") != pid]
        available = max_chars - sum(len(h["text"]) for h in others)
        # A compact named file gets space even when discovery filled the character
        # limit. Keep at least half of the budget for other ranked evidence.
        complete = count <= max_chars and chars <= max(available, max_chars // 2)
        if complete and chars > available:
            others, _, _ = _bound_chunk_dicts(others, max_chars - chars)
            available = max_chars - sum(len(h["text"]) for h in others)
        if count and available > 0 and (complete or not named):
            ranked: list[PassageHit] = []
            if not complete:
                ranked, _ = _exact_search_chunks(
                    db, question, section=None, limit=1, paper_ids=[pid], indexed_only=False
                )
            if not ranked:
                ranked = _document_passages(db, pid, count if complete else 1)
            named, _ = _budgeted_passages(db, ranked, available)
            hits = named + others
    coverage = DocumentCoverage(
        row["source_path"] or name, count, bool(count and abstracts == count), {}
    )
    for hit in named:
        # -1 records a passage clipped by retrieval even if the entire prefix fits the model.
        coverage.lengths[passage_id(hit)] = -1 if hit["text_truncated"] else len(hit["text"])
    return hits, coverage
