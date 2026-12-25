"""Progressive-disclosure retrieval operations over LitKit SQLite & FAISS indices (ADR 0006)."""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import subprocess
import sys
import time
import unicodedata
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from chatty.cli_json import (
    EXIT_CONFLICT,
    EXIT_ERROR,
    EXIT_INDEX_NOT_BUILT,
    EXIT_NOT_FOUND,
    EXIT_USAGE,
    StructuredCLIError,
    close_names,
)
from chatty.corpora.evidence import (
    StaleHandleError,
    check_passage,
    evidence_handle,
    parse_evidence_handle,
    source_digest,
)
from chatty.corpora.registry import open_readonly_db
from chatty.rag.background import read_job
from chatty.rag.litkit_provider import (
    DatabaseNotFoundError,
    FAISSIndexNotFoundError,
    LitkitError,
    LitkitNotInstalledError,
    LitkitProvider,
    RetrievedChunk,
    WorkspaceNotFoundError,
    database_path,
    missing_indices,
)
from chatty.rag.models import model_cache

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "did",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "with",
    }
)

_PHRASE_RE = re.compile(r'"([^"]+)"')
# Unicode-aware scientific token matcher preserving Greek letters, subscripts,
# hyphens, underscores, slashes, and dots (e.g., TNF-α, IL-1β, μM, ΔG, k_off, G12C).
# Keep internal decimal points (including signs, exponents and attached
# units) and dotted initialisms. Other dots still delimit e.g. filenames.
_TOKEN_RE = re.compile(r"(?:[^\W\d_]\.)+[^\W\d_]\b|(?:[^\s.,;:!?()\[\]{}\"']|(?<=\d)\.(?=\d))+")
_POSSESSIVE_RE = re.compile(r"(?<=\w)['’]s\b", re.IGNORECASE)
_HANDLE_FRAGMENT_RE = re.compile(r"#(?:chunk:-?\d+|(?:chunk_id|p):\d+)$")
_TABLE_LABEL_RE = re.compile(r"^\s*table\s+[A-Za-z0-9]+(?:\b|[:.\s])", re.IGNORECASE)
_PIPE_ROW_RE = re.compile(r"^\s*\|.+\|\s*$")
_PIPE_SEP_RE = re.compile(r"^\s*\|\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|\s*$")
_SQL_IN_BATCH = 500


class RetrievalError(StructuredCLIError):
    """Structured error raised by progressive retrieval operations."""


def _minimum_error(option: str, value: int, minimum: int, requirement: str) -> RetrievalError:
    return RetrievalError(
        "invalid_argument",
        f"{option} must be {requirement}.",
        exit_code=EXIT_USAGE,
        details={"option": option, "value": value, "minimum": minimum},
        remedies=[{"kind": "use_value", "option": option, "value": minimum}],
    )


class IndexNotBuiltError(RetrievalError):
    """Raised when required SQLite DB or FAISS indices have not been built."""

    def __init__(self, message: str, *, workspace: Path, missing: list[str] | None = None) -> None:
        details: dict[str, Any] = {"workspace": str(workspace)}
        if missing:
            details["missing"] = missing
        super().__init__(
            "index_not_built",
            message,
            exit_code=EXIT_INDEX_NOT_BUILT,
            details=details,
        )


class DependencyMissingError(RetrievalError):
    """A semantic search cannot run without LitKit."""

    def __init__(self) -> None:
        super().__init__(
            "dependency_missing",
            "Semantic search requires LitKit. Install Chatty Suite or use --mode exact.",
            exit_code=EXIT_ERROR,
            remedies=[{"kind": "use_value", "option": "--mode", "value": "exact"}],
        )


class ResourceNotFoundError(RetrievalError):
    """Raised when a requested paper or chunk does not exist in the corpus."""

    def __init__(
        self,
        message: str,
        *,
        details: dict[str, Any] | None = None,
        matches: list[str] | None = None,
        remedies: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(
            "not_found",
            message,
            exit_code=EXIT_NOT_FOUND,
            details={**(details or {}), "close_matches": matches or []},
            remedies=remedies,
        )


def paper_handle(
    paper_id: int | None,
    *,
    pmcid: str | None = None,
    pmid: str | None = None,
    doi: str | None = None,
    source_path: str | None = None,
    doc_id: str | None = None,
) -> str:
    """Build a stable, verifiable paper-level citation handle."""
    if pmcid:
        return f"pmcid:{pmcid}"
    if pmid:
        return f"pmid:{pmid}"
    if source_path:
        return f"file:{source_path}"
    if paper_id is not None:
        return f"paper:{paper_id}"
    # Older semantic providers may omit the numeric paper ID.
    if doi:
        return f"doi:{doi}"
    if doc_id:
        return f"doc:{doc_id}"
    return "paper:0"


def chunk_handle(
    paper_id: int | None,
    chunk_ord: int | None,
    *,
    chunk_id: int | None = None,
    pmcid: str | None = None,
    pmid: str | None = None,
    doi: str | None = None,
    source_path: str | None = None,
    doc_id: str | None = None,
    page: int | None = None,
) -> str:
    """Build a stable, verifiable passage citation handle.

    Examples:
        - pmcid:PMC1234567#chunk:14
        - file:paper.pdf#p:6
        - file:notes.md#chunk:2
    """
    base = paper_handle(
        paper_id,
        pmcid=pmcid,
        pmid=pmid,
        doi=doi,
        source_path=source_path,
        doc_id=doc_id,
    )
    if base.startswith("file:") and page is not None:
        return f"{base}#p:{page}"
    if chunk_ord is not None:
        return f"{base}#chunk:{chunk_ord}"
    if chunk_id is not None:
        return f"{base}#chunk_id:{chunk_id}"
    return base


def _clean_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _clean_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {str(row[1]) for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def _batched_in_rows(
    conn: sqlite3.Connection,
    sql_before: str,
    ids: list[int],
    sql_after: str = "",
    extra_params: list[Any] | None = None,
) -> list[sqlite3.Row]:
    """Execute an `IN (...)` query safely in chunks under SQLite's parameter limit."""
    if not ids:
        return []
    rows: list[sqlite3.Row] = []
    tail_params = list(extra_params or [])
    for offset in range(0, len(ids), _SQL_IN_BATCH):
        batch = ids[offset : offset + _SQL_IN_BATCH]
        marks = ",".join("?" for _ in batch)
        sql = f"{sql_before} ({marks}) {sql_after}"
        rows.extend(conn.execute(sql, [*batch, *tail_params]).fetchall())
    return rows


def _paper_select_sql(paper_cols: set[str], alias: str = "p") -> str:
    def opt(col: str) -> str:
        return f"{alias}.{col}" if col in paper_cols else f"NULL AS {col}"

    return ", ".join(
        [
            f"{alias}.id AS paper_id",
            opt("doc_id"),
            opt("pmid"),
            opt("pmcid"),
            opt("title"),
            opt("abstract"),
            opt("source_path"),
            opt("doi"),
            opt("year"),
            opt("authors"),
            opt("journal"),
            opt("retracted"),
        ]
    )


def _chunk_select_sql(chunk_cols: set[str], alias: str = "c") -> str:
    def opt(col: str) -> str:
        return f"{alias}.{col}" if col in chunk_cols else f"NULL AS {col}"

    return ", ".join(
        [
            f"{alias}.id AS chunk_id",
            f"{alias}.paper_id AS paper_id",
            opt("ord"),
            f"{alias}.text AS text",
            opt("page"),
            opt("section"),
        ]
    )


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _parse_query(query: str) -> tuple[list[str], list[str]]:
    """Extract quoted phrases and search tokens while preserving Unicode scientific tokens."""
    phrases = [m.strip() for m in _PHRASE_RE.findall(query) if m.strip()]
    remainder = _POSSESSIVE_RE.sub("", _PHRASE_RE.sub(" ", query))
    raw_tokens = [tok.strip(".,;:!?()[]{}\"'") for tok in _TOKEN_RE.findall(remainder)]
    raw_tokens = [tok for tok in raw_tokens if tok]

    # Drop stopwords written in lower or sentence case ("the", "How", "I"), but keep
    # all-caps forms such as "OR" or "AT", which can be gene or protein symbols.
    filtered = [
        tok
        for tok in raw_tokens
        if not (tok.lower() in _STOPWORDS and tok in (tok.lower(), tok.capitalize()))
    ]

    tokens = filtered or raw_tokens
    deduped = list(dict.fromkeys(tokens))
    return phrases, deduped


def _word_boundary_count(text: str, token: str, *, case_sensitive: bool) -> int:
    flags = 0 if case_sensitive else re.IGNORECASE
    pattern = re.compile(rf"(?<!\w){re.escape(token)}(?!\w)", flags)
    return len(pattern.findall(text))


def _score_text_match(text: str, phrases: list[str], tokens: list[str]) -> float:
    """Compute a deterministic lexical match score prioritizing exact scientific tokens."""
    if not text:
        return 0.0
    lowered = text.lower()
    score = 0.0

    for phrase in phrases:
        p_low = phrase.lower()
        if p_low in lowered:
            score += 4.0
            if phrase in text:
                score += 1.5

    matched_tokens = 0
    for token in tokens:
        t_low = token.lower()
        if t_low not in lowered:
            continue
        matched_tokens += 1
        wb_ci = _word_boundary_count(text, token, case_sensitive=False)
        wb_cs = _word_boundary_count(text, token, case_sensitive=True)
        if wb_cs > 0:
            score += 2.5 + 0.5 * math.log1p(wb_cs)
        elif wb_ci > 0:
            score += 1.8 + 0.4 * math.log1p(wb_ci)
        else:
            count = lowered.count(t_low)
            score += 0.9 + 0.25 * math.log1p(count)

    if tokens and matched_tokens:
        score += 2.0 * (matched_tokens / len(tokens))

    return round(score, 6)


def _section_matches(
    section_filter: str,
    section_value: str | None,
    text: str,
    *,
    has_section_col: bool,
) -> bool:
    needle = section_filter.strip().lower()
    if not needle:
        return True
    if section_value:
        return needle in section_value.lower()
    if has_section_col:
        return False
    # Legacy DB without chunks.section: check the leading heading line conservatively.
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    heading = re.sub(r"^[#\s\d.:\-)]+", "", first_line).strip().lower()
    return bool(heading) and (
        heading == needle
        or heading.startswith(f"{needle} ")
        or heading.startswith(f"{needle}:")
        or needle in heading[:60]
    )


def is_table_chunk(section_value: str | None, text: str) -> bool:
    """Detect whether a chunk represents an extracted table (ADR 0003 / ADR 0006)."""
    if section_value and "table" in section_value.lower():
        return True
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return False
    if _TABLE_LABEL_RE.match(lines[0]):
        return True
    if any(_PIPE_SEP_RE.match(line) for line in lines):
        return True
    pipe_rows = sum(1 for line in lines if _PIPE_ROW_RE.match(line))
    return pipe_rows >= 2


def _require_db(workspace: Path) -> Path:
    db_path = database_path(workspace)
    if not workspace.is_dir() or not db_path.is_file():
        raise IndexNotBuiltError(
            f"SQLite index not found at {db_path}. Build the corpus with `chatty index` first.",
            workspace=workspace,
            missing=[str(db_path.name)],
        )
    return db_path


def _stage1_semantic_paper_ids(workspace: Path, query: str, top_k: int) -> list[int] | None:
    """Run LitKit Stage-1 paper shortlist if litkit and papers.faiss are available."""
    if not (workspace / "indices" / "papers.faiss").is_file():
        return None
    try:
        import litkit  # noqa: F401
    except ImportError:
        return None

    from chatty.rag.local_service import query_worker

    db = database_path(workspace)
    env = {**os.environ, "HF_HOME": str(model_cache(workspace)), "PYTHONIOENCODING": "utf-8"}
    request = {"queries": [query], "papers_only": True}
    cmd = [
        sys.executable,
        str(Path(__file__).with_name("semantic_engine.py")),
        str(workspace),
        str(db),
        str(top_k),
        "0",
    ]
    try:
        deadline = time.monotonic() + 120
        result = query_worker(workspace, db, top_k, 0, request, 120, env)
        if result is None:
            result = subprocess.run(
                cmd,
                input=json.dumps(request),
                capture_output=True,
                encoding="utf-8",
                env=env,
                close_fds=True,
                timeout=max(0.0, deadline - time.monotonic()),
            )
    except subprocess.TimeoutExpired as exc:
        raise RetrievalError(
            "internal_error",
            "Stage-1 paper search timed out after 120 seconds.",
            exit_code=EXIT_ERROR,
        ) from exc
    except OSError as exc:
        raise RetrievalError(
            "internal_error",
            f"Stage-1 paper search could not start: {exc}",
            exit_code=EXIT_ERROR,
        ) from exc

    if result.returncode != 0:
        detail = result.stderr.strip()
        try:
            err_json = json.loads(detail)
            detail = str(err_json.get("error", detail))
        except ValueError:
            pass
        raise RetrievalError(
            "internal_error",
            f"Stage-1 paper search failed: {detail or 'unknown error'}",
            exit_code=EXIT_ERROR,
        )
    try:
        data = json.loads(result.stdout or "{}")
        return [int(pid) for pid in data.get("paper_ids", [])]
    except (ValueError, TypeError) as exc:
        raise RetrievalError(
            "internal_error",
            f"Failed to parse Stage-1 paper search output: {exc}",
            exit_code=EXIT_ERROR,
        ) from exc


def _disambiguate_file_handles(conn: sqlite3.Connection, rows: list[dict[str, Any]]) -> None:
    """Keep filenames as metadata when a file handle cannot identify one record."""
    files = [
        row for row in rows if row["handle"].startswith("file:") and row["paper_id"] is not None
    ]
    if not files:
        return
    # Older suite releases truncate filenames at a literal '#'.
    paths = sorted({row["source_path"] for row in files if "#" not in row["source_path"]})
    owners: dict[str, int] = {}
    if "source_path" in _table_columns(conn, "papers"):
        for i in range(0, len(paths), 500):
            batch = paths[i : i + 500]
            marks = ",".join("?" for _ in batch)
            owners.update(
                conn.execute(
                    f"SELECT source_path, MIN(id) FROM papers WHERE source_path IN ({marks}) "
                    "GROUP BY source_path HAVING count(*) = 1",
                    batch,
                )
            )
    for row in files:
        if owners.get(row["source_path"]) != row["paper_id"]:
            handle = f"paper:{row['paper_id']}"
            if row.get("chunk_ord") is not None:
                handle += f"#chunk:{row['chunk_ord']}"
            row["handle"] = handle


def _row_to_paper_dict(row: sqlite3.Row, *, chunk_count: int = 0) -> dict[str, Any]:
    paper_id = int(row["paper_id"])
    pmcid = _clean_str(row["pmcid"])
    pmid = _clean_str(row["pmid"])
    doi = _clean_str(row["doi"])
    source_path = _clean_str(row["source_path"])
    doc_id = _clean_str(row["doc_id"])
    info: dict[str, Any] = {
        "paper_id": paper_id,
        "handle": paper_handle(
            paper_id,
            pmcid=pmcid,
            pmid=pmid,
            doi=doi,
            source_path=source_path,
            doc_id=doc_id,
        ),
        "doc_id": doc_id,
        "pmcid": pmcid,
        "pmid": pmid,
        "doi": doi,
        "title": _clean_str(row["title"]) or "",
        "abstract": _clean_str(row["abstract"]) or "",
        "year": _clean_int(row["year"]),
        "authors": _clean_str(row["authors"]),
        "journal": _clean_str(row["journal"]),
        "source_path": source_path,
        "chunk_count": chunk_count,
    }
    if row["retracted"]:
        info["retracted"] = True
    return info


def _apply_paper_char_budget(
    papers: list[dict[str, Any]], max_chars: int | None
) -> tuple[list[dict[str, Any]], bool]:
    if max_chars is None:
        return papers, False
    bounded: list[dict[str, Any]] = []
    used = 0
    truncated = False
    for paper in papers:
        item = dict(paper)
        cost = len(item["title"]) + len(item["abstract"])
        if bounded and used + cost > max_chars:
            truncated = True
            break
        if not bounded and cost > max_chars:
            truncated = True
            if len(item["title"]) > max_chars:
                item["title"] = (
                    item["title"][: max_chars - 3].rstrip() + "..."
                    if max_chars >= 4
                    else item["title"][:max_chars]
                )
            remaining = max(0, max_chars - len(item["title"]))
            if item["abstract"]:
                item["abstract"] = (
                    item["abstract"][: max(0, remaining - 3)].rstrip() + "..."
                    if remaining >= 4
                    else ""
                )
            bounded.append(item)
            break
        bounded.append(item)
        used += cost
    return bounded, truncated


def search_papers(
    workspace: Path,
    query: str,
    *,
    corpus: str | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
    limit: int = 20,
    mode: str = "hybrid",
    max_chars: int | None = None,
) -> dict[str, Any]:
    """Stage-1 and metadata paper search returning ranked titles, abstracts, IDs, and chunk counts."""
    if limit <= 0:
        raise _minimum_error("--limit", limit, 1, "a positive integer")
    if max_chars is not None and max_chars <= 0:
        raise _minimum_error("--max-chars", max_chars, 1, "a positive integer")
    if mode not in {"hybrid", "semantic", "exact"}:
        raise RetrievalError(
            "invalid_argument",
            f"Unsupported search mode {mode!r}; expected hybrid, semantic, or exact.",
            exit_code=EXIT_USAGE,
        )

    db_path = _require_db(workspace)
    warnings: list[str] = []

    semantic_ids: list[int] | None = None
    effective_mode = mode
    job = read_job(workspace)
    if (
        job.get("exact_ready")
        and job.get("state") in {"building", "failed", "interrupted"}
        and mode != "exact"
    ):
        if mode == "semantic":
            raise IndexNotBuiltError(
                "Vector indexing has not finished. Use --mode exact.", workspace=workspace
            )
        warnings.append("Vector indexing has not finished; returning exact metadata matches.")
        effective_mode = "exact"
    if effective_mode in {"hybrid", "semantic"}:
        if not (workspace / "indices" / "papers.faiss").is_file():
            if mode == "semantic":
                raise IndexNotBuiltError(
                    f"FAISS paper index not found in {workspace / 'indices'}. "
                    "Build the index with `chatty index` or use `--mode exact`.",
                    workspace=workspace,
                    missing=["papers.faiss"],
                )
            warnings.append("papers.faiss not found; falling back to exact metadata search.")
            effective_mode = "exact"
        else:
            stage1_k = min(5000, max(limit * 5, 100))
            semantic_ids = _stage1_semantic_paper_ids(workspace, query, stage1_k)
            if semantic_ids is None:
                if mode == "semantic":
                    raise DependencyMissingError()
                warnings.append("litkit not installed; falling back to exact metadata search.")
                effective_mode = "exact"

    phrases, tokens = _parse_query(query)
    with closing(open_readonly_db(db_path)) as conn:
        paper_cols = _table_columns(conn, "papers")
        select_sql = _paper_select_sql(paper_cols, "p")
        has_year = "year" in paper_cols

        where_clauses: list[str] = []
        params: list[Any] = []
        if effective_mode != "exact" and "in_index" in paper_cols:
            where_clauses.append("COALESCE(p.in_index, 1) = 1")
        if year_from is not None:
            if has_year:
                where_clauses.append("p.year >= ?")
                params.append(year_from)
            else:
                warnings.append(
                    "Corpus database does not include a 'year' column; --year-from matched 0 papers."
                )
                return {
                    "corpus": corpus,
                    "workspace": str(workspace),
                    "query": query,
                    "mode": mode,
                    "effective_mode": effective_mode,
                    "year_from": year_from,
                    "year_to": year_to,
                    "limit": limit,
                    "total_returned": 0,
                    "truncated": False,
                    "warnings": warnings,
                    "papers": [],
                }
        if year_to is not None:
            if has_year:
                where_clauses.append("p.year <= ?")
                params.append(year_to)
            else:
                warnings.append(
                    "Corpus database does not include a 'year' column; --year-to matched 0 papers."
                )
                return {
                    "corpus": corpus,
                    "workspace": str(workspace),
                    "query": query,
                    "mode": mode,
                    "effective_mode": effective_mode,
                    "year_from": year_from,
                    "year_to": year_to,
                    "limit": limit,
                    "total_returned": 0,
                    "truncated": False,
                    "warnings": warnings,
                    "papers": [],
                }

        # Lexical candidate selection ordered by SQL term coverage before LIMIT
        # so multi-term exact matches are never truncated on large corpora.
        lexical_scores: dict[int, float] = {}
        rows_by_id: dict[int, sqlite3.Row] = {}
        if effective_mode in {"exact", "hybrid"}:
            search_terms = [*phrases, *tokens][:12]
            searchable_cols = [
                col
                for col in ("title", "abstract", "pmcid", "pmid", "doi", "authors", "source_path")
                if col in paper_cols
            ]
            lex_where = list(where_clauses)
            lex_params: list[Any] = []
            term_score_exprs: list[str] = []
            term_score_params: list[Any] = []
            or_parts: list[str] = []
            or_params: list[Any] = []

            if search_terms and searchable_cols:
                combined_col = (
                    "py_lower("
                    + " || ' ' || ".join(f"COALESCE(p.{col}, '')" for col in searchable_cols)
                    + ")"
                )
                for term in search_terms:
                    like_pat = f"%{_escape_like(term.lower())}%"
                    cond = f"{combined_col} LIKE ? ESCAPE '\\'"
                    or_parts.append(cond)
                    or_params.append(like_pat)
                    term_score_exprs.append(f"(CASE WHEN {cond} THEN 1 ELSE 0 END)")
                    term_score_params.append(like_pat)
                lex_where.append("(" + " OR ".join(or_parts) + ")")

            score_sql = " + ".join(term_score_exprs) if term_score_exprs else "0"
            sql = f"SELECT {select_sql}, ({score_sql}) AS _match_terms FROM papers p"
            lex_params.extend(term_score_params)
            if lex_where:
                sql += " WHERE " + " AND ".join(lex_where)
                lex_params.extend(params)
                lex_params.extend(or_params)
            sql += " ORDER BY _match_terms DESC, p.id ASC LIMIT ?"
            lex_params.append(max(limit * 20, 500))

            for row in conn.execute(sql, lex_params).fetchall():
                pid = int(row["paper_id"])
                rows_by_id[pid] = row
                title_text = _clean_str(row["title"]) or ""
                abstract_text = _clean_str(row["abstract"]) or ""
                meta_text = " ".join(
                    filter(
                        None,
                        [
                            _clean_str(row["pmcid"]),
                            _clean_str(row["pmid"]),
                            _clean_str(row["doi"]),
                            _clean_str(row["authors"]),
                            _clean_str(row["source_path"]),
                        ],
                    )
                )
                score = (
                    2.0 * _score_text_match(title_text, phrases, tokens)
                    + _score_text_match(abstract_text, phrases, tokens)
                    + 1.5 * _score_text_match(meta_text, phrases, tokens)
                )
                if score > 0 or not search_terms:
                    lexical_scores[pid] = score

        # Fetch rows for semantic shortlist IDs not already loaded (batched).
        if semantic_ids:
            missing_ids = [pid for pid in semantic_ids if pid not in rows_by_id]
            if missing_ids:
                extra_where = (" AND " + " AND ".join(where_clauses)) if where_clauses else ""
                for row in _batched_in_rows(
                    conn,
                    f"SELECT {select_sql} FROM papers p WHERE p.id IN",
                    missing_ids,
                    extra_where,
                    params,
                ):
                    rows_by_id[int(row["paper_id"])] = row

        # Combine rankings via RRF (hybrid), semantic order, or lexical score.
        rrf_k = 60.0
        combined_scores: dict[int, float] = {}
        in_semantic: set[int] = set()
        in_exact: set[int] = set()
        if effective_mode == "semantic" and semantic_ids is not None:
            for rank, pid in enumerate(semantic_ids, start=1):
                if pid in rows_by_id:
                    combined_scores[pid] = round(1.0 / (rrf_k + rank), 6)
                    in_semantic.add(pid)
        elif effective_mode == "exact":
            for pid, score in lexical_scores.items():
                combined_scores[pid] = round(score, 6)
                in_exact.add(pid)
        else:
            if semantic_ids:
                for rank, pid in enumerate(semantic_ids, start=1):
                    if pid in rows_by_id:
                        combined_scores[pid] = combined_scores.get(pid, 0.0) + 1.0 / (rrf_k + rank)
                        in_semantic.add(pid)
            lex_ranked = sorted(lexical_scores.items(), key=lambda kv: (-kv[1], kv[0]))
            for rank, (pid, _s) in enumerate(lex_ranked, start=1):
                combined_scores[pid] = combined_scores.get(pid, 0.0) + 1.0 / (rrf_k + rank)
                in_exact.add(pid)

        def _paper_tie_key(pid: int) -> tuple[float, int, float, int]:
            if pid in in_semantic and pid in in_exact:
                priority = 0
            elif pid in in_semantic:
                priority = 1
            else:
                priority = 2
            return (-combined_scores[pid], priority, -lexical_scores.get(pid, 0.0), pid)

        ordered_ids = sorted(combined_scores.keys(), key=_paper_tie_key)[:limit]

        # Count chunks per paper in batched queries.
        chunk_counts: dict[int, int] = {}
        for c_row in _batched_in_rows(
            conn,
            "SELECT paper_id, count(*) FROM chunks WHERE paper_id IN",
            ordered_ids,
            "GROUP BY paper_id",
        ):
            chunk_counts[int(c_row[0])] = int(c_row[1])

        papers = [
            {
                **_row_to_paper_dict(rows_by_id[pid], chunk_count=chunk_counts.get(pid, 0)),
                "score": round(combined_scores[pid], 6),
            }
            for pid in ordered_ids
        ]

        _disambiguate_file_handles(conn, papers)

    bounded, truncated = _apply_paper_char_budget(papers, max_chars)
    payload: dict[str, Any] = {
        "corpus": corpus,
        "workspace": str(workspace),
        "query": query,
        "mode": mode,
        "effective_mode": effective_mode,
        "year_from": year_from,
        "year_to": year_to,
        "limit": limit,
        "total_returned": len(bounded),
        "truncated": truncated,
        "papers": bounded,
    }
    if warnings:
        payload["warnings"] = warnings
    return payload


@dataclass
class PassageHit:
    """Internal representation of a retrieved passage before final JSON serialization."""

    chunk_id: int
    paper_id: int | None
    chunk_ord: int | None
    text: str
    paper_title: str
    pmcid: str | None
    pmid: str | None
    doi: str | None
    year: int | None
    source_path: str | None
    page: int | None
    section: str | None
    doc_id: str | None
    score: float
    match_type: str
    retracted: bool = False

    def to_dict(
        self, *, rank: int, text: str | None = None, text_truncated: bool = False
    ) -> dict[str, Any]:
        result: dict[str, Any] = {
            "rank": rank,
            "handle": chunk_handle(
                self.paper_id,
                self.chunk_ord,
                chunk_id=self.chunk_id,
                pmcid=self.pmcid,
                pmid=self.pmid,
                doi=self.doi,
                source_path=self.source_path,
                doc_id=self.doc_id,
                page=self.page,
            ),
            "paper_id": self.paper_id,
            "chunk_id": self.chunk_id,
            "chunk_ord": self.chunk_ord,
            "score": round(self.score, 6),
            "match_type": self.match_type,
            "paper_title": self.paper_title,
            "pmcid": self.pmcid,
            "pmid": self.pmid,
            "doi": self.doi,
            "year": self.year,
            "source_path": self.source_path,
            "page": self.page,
            "section": self.section,
            "text": self.text if text is None else text,
            "text_truncated": text_truncated,
        }
        if self.retracted:
            result["retracted"] = True
        return result


def _enrich_semantic_chunks(
    conn: sqlite3.Connection, chunks: list[RetrievedChunk]
) -> list[PassageHit]:
    """Attach paper_id, chunk_ord, section, and optional paper metadata from SQLite."""
    if not chunks:
        return []
    paper_cols = _table_columns(conn, "papers")
    chunk_cols = _table_columns(conn, "chunks")
    ids = [c.chunk_id for c in chunks if c.chunk_id]
    meta_by_id: dict[int, sqlite3.Row] = {}
    if ids:
        sql_before = (
            f"SELECT {_chunk_select_sql(chunk_cols, 'c')}, {_paper_select_sql(paper_cols, 'p')} "
            "FROM chunks c JOIN papers p ON p.id = c.paper_id WHERE c.id IN"
        )
        for db_row in _batched_in_rows(conn, sql_before, ids):
            meta_by_id[int(db_row["chunk_id"])] = db_row

    hits: list[PassageHit] = []
    for rank, chunk in enumerate(chunks, start=1):
        row = meta_by_id.get(chunk.chunk_id)
        hits.append(
            PassageHit(
                chunk_id=chunk.chunk_id,
                paper_id=chunk.paper_id
                if chunk.paper_id is not None
                else (_clean_int(row["paper_id"]) if row else None),
                chunk_ord=chunk.chunk_ord
                if chunk.chunk_ord is not None
                else (_clean_int(row["ord"]) if row else None),
                text=chunk.text,
                paper_title=_clean_str(chunk.paper_title)
                or (_clean_str(row["title"]) if row else None)
                or "",
                pmcid=_clean_str(chunk.pmcid) or (_clean_str(row["pmcid"]) if row else None),
                pmid=_clean_str(chunk.pmid) or (_clean_str(row["pmid"]) if row else None),
                doi=_clean_str(chunk.doi) or (_clean_str(row["doi"]) if row else None),
                year=chunk.year
                if chunk.year is not None
                else (_clean_int(row["year"]) if row else None),
                source_path=_clean_str(chunk.source_path)
                or (_clean_str(row["source_path"]) if row else None),
                page=chunk.page
                if chunk.page is not None
                else (_clean_int(row["page"]) if row else None),
                section=_clean_str(chunk.section) or (_clean_str(row["section"]) if row else None),
                doc_id=_clean_str(chunk.doc_id) or (_clean_str(row["doc_id"]) if row else None),
                score=chunk.score if chunk.score is not None else (1.0 / (60.0 + rank)),
                match_type="semantic",
                retracted=bool(row["retracted"]) if row else False,
            )
        )
    return hits


def _exact_hit(row: sqlite3.Row, score: float) -> PassageHit:
    return PassageHit(
        chunk_id=int(row["chunk_id"]),
        paper_id=_clean_int(row["paper_id"]),
        chunk_ord=_clean_int(row["ord"]),
        text=str(row["text"] or ""),
        paper_title=_clean_str(row["title"]) or "",
        pmcid=_clean_str(row["pmcid"]),
        pmid=_clean_str(row["pmid"]),
        doi=_clean_str(row["doi"]),
        year=_clean_int(row["year"]),
        source_path=_clean_str(row["source_path"]),
        page=_clean_int(row["page"]),
        section=_clean_str(row["section"]),
        doc_id=_clean_str(row["doc_id"]),
        score=score,
        match_type="exact",
        retracted=bool(row["retracted"]),
    )


def _exact_search_chunks(
    conn: sqlite3.Connection,
    query: str,
    *,
    section: str | None,
    limit: int,
    paper_ids: list[int] | None = None,
    indexed_only: bool = True,
) -> tuple[list[PassageHit], list[str]]:
    """Run exact lexical token/phrase search directly against LitKit SQLite chunks.

    Orders candidates in SQL by matched term count before applying LIMIT so
    multi-term exact matches are never crowded out on large corpora. With
    paper_ids, only chunks of those papers are scanned (the hybrid Stage-1
    shortlist), so the scan stays bounded on very large corpora.
    """
    warnings: list[str] = []
    paper_cols = _table_columns(conn, "papers")
    chunk_cols = _table_columns(conn, "chunks")
    has_section_col = "section" in chunk_cols
    if section and not has_section_col:
        warnings.append(
            "Corpus database has no 'chunks.section' column; using leading-heading heuristic for --section."
        )

    phrases, tokens = _parse_query(query)
    search_terms = [*phrases, *tokens][:12]
    if not search_terms:
        return [], warnings

    filter_parts: list[str] = []
    filter_params: list[Any] = []
    if paper_ids is not None and indexed_only and "in_index" in chunk_cols:
        filter_parts.append("COALESCE(c.in_index, 1) = 1")
    if section and has_section_col:
        filter_parts.append("py_lower(COALESCE(c.section, '')) LIKE ? ESCAPE '\\'")
        filter_params.append(f"%{_escape_like(section.strip().lower())}%")

    or_clauses: list[str] = []
    or_params: list[Any] = []
    score_exprs: list[str] = []
    score_params: list[Any] = []
    for term in search_terms:
        like_pat = f"%{_escape_like(term.lower())}%"
        cond = "py_lower(c.text) LIKE ? ESCAPE '\\'"
        or_clauses.append(cond)
        or_params.append(like_pat)
        score_exprs.append(f"(CASE WHEN {cond} THEN 1 ELSE 0 END)")
        score_params.append(like_pat)
    match_clause = "(" + " OR ".join(or_clauses) + ")"

    # Use a wider pool when filtering legacy DB sections in Python.
    candidate_limit = (
        max(limit * 40, 2000) if (section and not has_section_col) else max(limit * 30, 500)
    )
    paper_batches: list[list[int] | None] = (
        [None]
        if paper_ids is None
        else [
            paper_ids[offset : offset + _SQL_IN_BATCH]
            for offset in range(0, len(paper_ids), _SQL_IN_BATCH)
        ]
    )
    rows: list[sqlite3.Row] = []
    for batch in paper_batches:
        where_parts = list(filter_parts)
        where_params = list(filter_params)
        if batch is not None:
            where_parts.append(f"c.paper_id IN ({','.join('?' for _ in batch)})")
            where_params.extend(batch)
        where_parts.append(match_clause)
        sql = (
            f"SELECT {_chunk_select_sql(chunk_cols, 'c')}, {_paper_select_sql(paper_cols, 'p')}, "
            f"({' + '.join(score_exprs)}) AS _match_terms "
            f"FROM chunks c JOIN papers p ON p.id = c.paper_id "
            f"WHERE {' AND '.join(where_parts)} "
            "ORDER BY _match_terms DESC, c.id ASC LIMIT ?"
        )
        params = [*score_params, *where_params, *or_params, candidate_limit]
        rows.extend(conn.execute(sql, params).fetchall())

    scored: list[PassageHit] = []
    for row in rows:
        sec_val = _clean_str(row["section"])
        text = str(row["text"] or "")
        if section and not _section_matches(
            section, sec_val, text, has_section_col=has_section_col
        ):
            continue
        score = _score_text_match(text, phrases, tokens)
        if score <= 0:
            continue
        scored.append(_exact_hit(row, score))

    scored.sort(key=lambda h: (-h.score, h.chunk_id))
    return scored[:limit], warnings


def _exact_page(
    conn: sqlite3.Connection, query: str, section: str | None, limit: int, offset: int
) -> tuple[list[PassageHit], list[str], int]:
    """Count every lexical match, then reopen just the full rows for this page."""
    paper_cols = _table_columns(conn, "papers")
    chunk_cols = _table_columns(conn, "chunks")
    warnings: list[str] = []
    if section and "section" not in chunk_cols:
        warnings.append(
            "Corpus database has no 'chunks.section' column; using leading-heading heuristic for --section."
        )

    phrases, tokens = _parse_query(query)
    terms = [term.lower() for term in (*phrases, *tokens)]
    if not terms:
        return [], warnings, 0

    def matches(text: str | None) -> bool:
        lowered = (text or "").lower()
        return any(term in lowered for term in terms)

    def score(text: str) -> float:
        return _score_text_match(text, phrases, tokens)

    conn.create_function("matches_query", 1, matches, deterministic=True)
    conn.create_function("exact_score", 1, score, deterministic=True)
    filters = ["matches_query(c.text)"]
    if section:
        has_section = "section" in chunk_cols

        def matches_section(value: str | None, text: str | None) -> bool:
            return _section_matches(section or "", value, text or "", has_section_col=has_section)

        conn.create_function("matches_section", 2, matches_section, deterministic=True)
        column = "c.section" if has_section else "NULL"
        filters.append(f"matches_section({column}, c.text)")

    # Only IDs and scores for matching rows enter the sort. The count comes from
    # the same read snapshot even when an offset past the end gives an empty page.
    sql = f"""
        WITH matches AS MATERIALIZED (
            SELECT c.id, exact_score(c.text) AS score FROM chunks c
            JOIN papers p ON p.id = c.paper_id WHERE {" AND ".join(filters)}
        ), page AS (
            SELECT id, score FROM matches ORDER BY score DESC, id LIMIT ? OFFSET ?
        )
        SELECT totals.n, page.score, {_chunk_select_sql(chunk_cols)}, {_paper_select_sql(paper_cols)}
        FROM (SELECT count(*) AS n FROM matches) totals
        LEFT JOIN page ON 1 = 1
        LEFT JOIN chunks c ON c.id = page.id LEFT JOIN papers p ON p.id = c.paper_id
        ORDER BY page.score DESC, page.id
    """
    rows = conn.execute(sql, (min(limit, 2**63 - 1), min(offset, 2**63 - 1))).fetchall()
    hits = [_exact_hit(row, row["score"]) for row in rows if row["chunk_id"] is not None]
    return hits, warnings, int(rows[0]["n"])


def _budgeted_passages(
    conn: sqlite3.Connection,
    hits: list[PassageHit],
    max_chars: int | None,
    *,
    contiguous: bool = False,
) -> tuple[list[dict[str, Any]], bool]:
    lengths = [len(hit.text) for hit in hits]
    truncated = max_chars is not None and sum(lengths) > max_chars
    if max_chars is not None and truncated:
        # Reserve up to half for whole complementary passages, in rank order.
        # Spend everything left on the highest ranks, including one prefix.
        reserved = 0 if contiguous else max_chars // 2
        limits = [0] * len(hits)
        for i in range(1, len(hits)):
            if lengths[i] <= reserved:
                limits[i] = lengths[i]
                reserved -= lengths[i]
        remaining = max_chars - sum(limits)
        for i, length in enumerate(lengths):
            extra = min(length - limits[i], remaining)
            limits[i] += extra
            remaining -= extra
    else:
        limits = lengths

    results = []
    selected_hits = []
    for rank, (hit, limit) in enumerate(zip(hits, limits, strict=True), 1):
        if limit == 0 and hit.text:
            continue
        if limit < len(hit.text):
            prefix = hit.text[: limit - 3] + "..." if limit >= 4 else hit.text[:limit]
            result = hit.to_dict(rank=rank, text=prefix, text_truncated=True)
        else:
            result = hit.to_dict(rank=rank)
        results.append(result)
        selected_hits.append(hit)

    _disambiguate_file_handles(conn, results)
    for result, hit in zip(results, selected_hits, strict=True):
        if hit.chunk_ord is not None:
            result["evidence_handle"] = evidence_handle(
                result["handle"],
                hit.chunk_ord,
                hit.text,
                source_digest(hit.doc_id, hit.doi, hit.source_path, hit.paper_title),
            )
    return results, truncated


def get_paper_metadata(workspace: Path, handle: str) -> dict[str, Any]:
    """Resolve the metadata for one discovery hit without reading the entire report."""
    with closing(open_readonly_db(_require_db(workspace))) as conn:
        return _row_to_paper_dict(_checked_paper_row(conn, handle))


def search_within_paper(
    workspace: Path, paper: str, query: str, limit: int, *, allow_opening: bool
) -> list[dict[str, Any]]:
    """Rank full SQLite passages within one resolved report, including exact-only indexes."""
    with closing(open_readonly_db(_require_db(workspace))) as conn:
        row = _checked_paper_row(conn, paper)
        hits, _ = _exact_search_chunks(
            conn,
            query,
            section=None,
            limit=limit,
            paper_ids=[int(row["paper_id"])],
            indexed_only=False,
        )
        if allow_opening and not hits and "ord" in _table_columns(conn, "chunks"):
            # The title or abstract can identify a report even when its passages
            # use other vocabulary. In that case offer its opening passages.
            info = _row_to_paper_dict(row)
            _disambiguate_file_handles(conn, [info])
            source = source_digest(info["doc_id"], info["doi"], info["source_path"], info["title"])
            chunks = conn.execute(
                "SELECT ord,text FROM chunks WHERE paper_id=? AND ord IS NOT NULL "
                "AND text IS NOT NULL AND text <> '' ORDER BY ord,id LIMIT ?",
                (row["paper_id"], limit),
            )
            return [
                {
                    "text": chunk["text"],
                    "evidence_handle": evidence_handle(
                        info["handle"] + "#chunk:" + str(chunk["ord"]),
                        chunk["ord"],
                        chunk["text"],
                        source,
                    ),
                }
                for chunk in chunks
            ]
        results, _ = _budgeted_passages(conn, hits, None)
        return results


def retrieve_passages(
    workspace: Path,
    query: str,
    *,
    corpus: str | None = None,
    mode: str = "hybrid",
    section: str | None = None,
    limit: int = 30,
    offset: int = 0,
    for_prompt: bool = False,
    top_papers: int = 500,
    max_chars: int | None = None,
) -> dict[str, Any]:
    """Retrieve a single query using the same ranking and budgets as batch retrieval."""
    return retrieve_passage_batch(
        workspace,
        [query],
        corpus=corpus,
        mode=mode,
        section=section,
        limit=limit,
        top_papers=top_papers,
        offset=offset,
        for_prompt=for_prompt,
        max_chars=max_chars,
    )[0]


def retrieve_passage_batch(
    workspace: Path,
    queries: list[str],
    *,
    corpus: str | None = None,
    mode: str = "hybrid",
    section: str | None = None,
    limit: int = 30,
    offset: int = 0,
    fallback_if_missing: bool = False,
    for_prompt: bool = False,
    top_papers: int = 500,
    max_chars: int | None = None,
) -> list[dict[str, Any]]:
    """Retrieve ordered, independent query results using one model load per stage."""
    if limit <= 0:
        raise _minimum_error("--limit", limit, 1, "a positive integer")
    if offset < 0:
        raise _minimum_error("--offset", offset, 0, "non-negative")
    if offset and mode != "exact":
        raise RetrievalError(
            "invalid_argument",
            "Use --mode exact to page through all matches.",
            exit_code=EXIT_USAGE,
        )
    if max_chars is not None and max_chars <= 0:
        raise _minimum_error("--max-chars", max_chars, 1, "a positive integer")
    if mode not in {"hybrid", "semantic", "exact"}:
        raise RetrievalError(
            "invalid_argument",
            f"Unsupported retrieval mode {mode!r}; expected hybrid, semantic, or exact.",
            exit_code=EXIT_USAGE,
        )

    if not queries:
        return []
    db_path = _require_db(workspace)
    job = read_job(workspace) if mode != "exact" else {}
    vectors_pending = job.get("exact_ready") and job.get("state") in {
        "building",
        "failed",
        "interrupted",
    }
    if mode == "semantic" and vectors_pending:
        raise IndexNotBuiltError(
            "Vector indexing has not finished. Use --mode exact.", workspace=workspace
        )

    def exact_results(fallback: str | None = None) -> list[dict[str, Any]]:
        with closing(open_readonly_db(db_path)) as conn:
            payloads = []
            for query in queries:
                total = None
                if for_prompt:
                    hits, warnings = _exact_search_chunks(conn, query, section=section, limit=limit)
                else:
                    hits, warnings, total = _exact_page(conn, query, section, limit, offset)
                if fallback:
                    warnings.append(
                        f"{fallback} Returning exact passage matches. Use --mode exact to continue paging."
                    )
                payload = _passage_payload(
                    conn,
                    workspace,
                    corpus,
                    query,
                    mode,
                    section,
                    limit,
                    max_chars,
                    hits,
                    warnings,
                    total=total,
                    offset=offset,
                )
                if fallback:
                    payload["effective_mode"] = "exact"
                payloads.append(payload)
            return payloads

    if mode == "exact":
        return exact_results()
    if vectors_pending:
        return exact_results("Vector indexing has not finished.")

    # Semantic and hybrid modes require FAISS indices + LitKitProvider.
    missing = missing_indices(workspace)
    if missing:
        raise IndexNotBuiltError(
            f"FAISS indices missing in {workspace / 'indices'}: {', '.join(missing)}. "
            "Build the corpus with `chatty index` or run `chatty retrieve --mode exact`.",
            workspace=workspace,
            missing=missing,
        )

    fetch_limit = min(max(limit * 4, 30), max(limit, 100)) if section else limit
    try:
        provider = LitkitProvider(workspace, top_papers=top_papers, top_chunks=fetch_limit)
        groups = (
            [provider.retrieve_with_shortlist(queries[0])]
            if len(queries) == 1
            else provider.retrieve_batch_with_shortlists(queries)
        )
    except LitkitNotInstalledError as exc:
        if mode == "hybrid" and fallback_if_missing:
            return exact_results("LitKit is not installed.")
        raise DependencyMissingError() from exc
    except (WorkspaceNotFoundError, FAISSIndexNotFoundError, DatabaseNotFoundError) as exc:
        raise IndexNotBuiltError(str(exc), workspace=workspace) from exc
    except LitkitError as exc:
        raise RetrievalError("internal_error", str(exc), exit_code=EXIT_ERROR) from exc

    with closing(open_readonly_db(db_path)) as conn:
        return [
            _passage_payload(
                conn,
                workspace,
                corpus,
                query,
                mode,
                section,
                limit,
                max_chars,
                *_rank_passages(conn, query, mode, section, limit, hits, shortlist),
            )
            for query, (hits, shortlist) in zip(queries, groups, strict=True)
        ]


def _rank_passages(
    conn: sqlite3.Connection,
    query: str,
    mode: str,
    section: str | None,
    limit: int,
    raw_semantic: list[RetrievedChunk],
    shortlist: list[int],
) -> tuple[list[PassageHit], list[str]]:
    warnings: list[str] = []
    has_section_col = "section" in _table_columns(conn, "chunks")
    semantic_hits = _enrich_semantic_chunks(conn, raw_semantic)
    if section:
        if not has_section_col:
            warnings.append(
                "Corpus database has no 'chunks.section' column; using leading-heading heuristic for --section."
            )
        semantic_hits = [
            h
            for h in semantic_hits
            if _section_matches(section, h.section, h.text, has_section_col=has_section_col)
        ]

    if mode == "semantic":
        final_hits = semantic_hits[:limit]
    else:
        # Rank exact matches within the Stage-1 paper shortlist, as the semantic
        # stage does, so hybrid never scans every chunk of a very large corpus.
        exact_hits, exact_warnings = _exact_search_chunks(
            conn,
            query,
            section=section,
            limit=max(limit * 2, 30),
            paper_ids=[int(pid) for pid in shortlist],
        )
        for w in exact_warnings:
            if w not in warnings:
                warnings.append(w)

        # Reciprocal Rank Fusion combining semantic and exact rankings.
        rrf_k = 60.0
        by_id: dict[int, PassageHit] = {}
        rrf_scores: dict[int, float] = {}
        raw_exact_scores: dict[int, float] = {}
        in_semantic: set[int] = set()
        in_exact: set[int] = set()

        for rank, hit in enumerate(semantic_hits, start=1):
            by_id[hit.chunk_id] = hit
            rrf_scores[hit.chunk_id] = rrf_scores.get(hit.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            in_semantic.add(hit.chunk_id)
        for rank, hit in enumerate(exact_hits, start=1):
            by_id.setdefault(hit.chunk_id, hit)
            rrf_scores[hit.chunk_id] = rrf_scores.get(hit.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            raw_exact_scores[hit.chunk_id] = hit.score
            in_exact.add(hit.chunk_id)

        def _hit_tie_key(cid: int) -> tuple[float, int, float, int]:
            if cid in in_semantic and cid in in_exact:
                priority = 0
            elif cid in in_semantic:
                priority = 1
            else:
                priority = 2
            return (-rrf_scores[cid], priority, -raw_exact_scores.get(cid, 0.0), cid)

        ordered_ids = sorted(rrf_scores.keys(), key=_hit_tie_key)[:limit]

        final_hits = []
        for cid in ordered_ids:
            base = by_id[cid]
            if cid in in_semantic and cid in in_exact:
                match_type = "hybrid"
            elif cid in in_semantic:
                match_type = "semantic"
            else:
                match_type = "exact"
            final_hits.append(
                PassageHit(
                    chunk_id=base.chunk_id,
                    paper_id=base.paper_id,
                    chunk_ord=base.chunk_ord,
                    text=base.text,
                    paper_title=base.paper_title,
                    pmcid=base.pmcid,
                    pmid=base.pmid,
                    doi=base.doi,
                    year=base.year,
                    source_path=base.source_path,
                    page=base.page,
                    section=base.section,
                    doc_id=base.doc_id,
                    score=rrf_scores[cid],
                    match_type=match_type,
                    retracted=base.retracted,
                )
            )

    return final_hits, warnings


def _passage_payload(
    conn: sqlite3.Connection,
    workspace: Path,
    corpus: str | None,
    query: str,
    mode: str,
    section: str | None,
    limit: int,
    max_chars: int | None,
    final_hits: list[PassageHit],
    warnings: list[str],
    *,
    total: int | None = None,
    offset: int = 0,
) -> dict[str, Any]:
    results, truncated = _budgeted_passages(
        conn, final_hits, max_chars, contiguous=total is not None
    )
    payload: dict[str, Any] = {
        "corpus": corpus,
        "workspace": str(workspace),
        "query": query,
        "mode": mode,
        "section": section,
        "limit": limit,
        "max_chars": max_chars,
        "total_returned": len(results),
        "truncated": truncated,
        "results": results,
    }
    if total is None:
        if mode != "exact":
            payload["result_scope"] = "ranked_shortlist"
    else:
        following = offset + len(results)
        payload.update(
            total_matches=total, offset=offset, next_offset=following if following < total else None
        )
        payload["truncated"] = truncated or following < total
    if warnings:
        payload["warnings"] = warnings
    return payload


def _resolve_paper_row(
    conn: sqlite3.Connection, identifier: str, *, strip_fragment: bool = True
) -> sqlite3.Row:
    """Resolve a paper by numeric ID, PMCID, PMID, DOI, source_path, doc_id, or citation handle."""
    raw = identifier.strip()
    if not raw:
        raise RetrievalError(
            "invalid_argument", "Paper identifier cannot be empty.", exit_code=EXIT_USAGE
        )
    # Strip only known citation handle suffixes so filenames containing '#' stay intact.
    base = _HANDLE_FRAGMENT_RE.sub("", raw).strip() if strip_fragment else raw

    paper_cols = _table_columns(conn, "papers")
    select_sql = _paper_select_sql(paper_cols, "p")

    def query_one(where: str, value: Any) -> sqlite3.Row | None:
        rows = conn.execute(
            f"SELECT {select_sql} FROM papers p WHERE {where} ORDER BY p.id LIMIT 2", (value,)
        ).fetchall()
        if len(rows) > 1:
            candidates = [f"paper:{row['paper_id']}" for row in rows]
            raise RetrievalError(
                "ambiguous_identifier",
                f"{identifier!r} matches multiple papers. Select a numeric paper handle.",
                exit_code=EXIT_CONFLICT,
                details={"identifier": identifier, "candidates": candidates},
            )
        return rows[0] if rows else None

    def decimal_id(value: str) -> str:
        # SQLite accepts ASCII decimal text, including IDs too large to bind as int.
        return value if value.isascii() else "".join(str(unicodedata.decimal(c)) for c in value)

    lower = base.lower()
    prefix_map: list[tuple[str, str, bool]] = [
        ("pmcid:", "pmcid", True),
        ("pmid:", "pmid", False),
        ("doi:", "doi", True),
        ("file:", "source_path", False),
        ("doc:", "doc_id", False),
        ("paper:", "id", False),
    ]

    def missing_paper(value: str, prefixes: list[tuple[str, str, bool]]) -> ResourceNotFoundError:
        # A small sample covers legacy and unindexed identifiers without sorting
        # millions of rows on a miss. Seek around the typo in LitKit's known indexes.
        candidates: dict[str, str] = {}
        fields = [(prefix, col) for prefix, col, _ in prefixes if col in paper_cols]
        if fields:
            cols = ", ".join(col for _, col in fields)
            for row in conn.execute(f"SELECT {cols} FROM papers LIMIT 128"):
                for prefix, col in fields:
                    if row[col] is not None and str(row[col]):
                        candidates.setdefault(str(row[col]), f"{prefix}{row[col]}")
        indexes = {row[1] for row in conn.execute("PRAGMA index_list(papers)")}
        indexed = {
            "pmcid": "papers_pmcid_uq",
            "pmid": "papers_pmid_uq",
            "doi": "papers_doi_lower",
            "doc_id": "papers_doc_id_uq",
        }
        for prefix, col in fields:
            if col != "id" and indexed.get(col) not in indexes:
                continue
            expression = "lower(doi)" if col == "doi" else col
            key = value.lower() if col == "doi" else value.upper() if col == "pmcid" else value
            predicate = "" if col == "id" else f"{col} <> '' AND "
            for comparison, order in ((">=", "ASC"), ("<", "DESC")):
                for row in conn.execute(
                    f"SELECT {col} FROM papers WHERE {predicate}{expression} {comparison} ? "
                    f"ORDER BY {expression} {order} LIMIT 8",
                    (key,),
                ):
                    candidates.setdefault(str(row[0]), f"{prefix}{row[0]}")
        matches = [candidates[name] for name in close_names(value, candidates)]
        return ResourceNotFoundError(
            f"Paper {identifier!r} not found.",
            details={"paper": identifier},
            matches=matches,
            remedies=[{"kind": "use_handle", "handle": handle} for handle in matches],
        )

    for prefix, column, case_insensitive in prefix_map:
        if lower.startswith(prefix):
            val = base[len(prefix) :].strip()
            if column == "id":
                row = query_one("p.id = ?", decimal_id(val)) if val.isdecimal() else None
            elif column in paper_cols and val:
                where = f"LOWER(p.{column}) = LOWER(?)" if case_insensitive else f"p.{column} = ?"
                row = query_one(f"p.{column} <> '' AND {where}", val)
            else:
                row = None
            if row is None:
                raise missing_paper(val, [(prefix, column, case_insensitive)])
            return row

    # Unprefixed lookup: integer paper.id -> pmid -> pmcid -> doi -> doc_id -> source_path.
    if base.isdecimal():
        row = query_one("p.id = ?", decimal_id(base))
        if row is not None:
            return row
        if "pmid" in paper_cols:
            row = query_one("p.pmid = ?", base)
            if row is not None:
                return row

    for col, ci in (("pmcid", True), ("doi", True), ("doc_id", False), ("source_path", False)):
        if col not in paper_cols:
            continue
        where = f"LOWER(p.{col}) = LOWER(?)" if ci else f"p.{col} = ?"
        row = query_one(where, base)
        if row is not None:
            return row

    # Basename match on source_path (e.g. "gauge.pdf" -> "manuals/gauge.pdf").
    if "source_path" in paper_cols and "/" not in base and "\\" not in base:
        row = query_one(
            "p.source_path LIKE ? ESCAPE '\\'",
            f"%/{_escape_like(base)}",
        )
        if row is not None:
            return row

    raise missing_paper(base, prefix_map)


def _checked_paper_row(
    conn: sqlite3.Connection,
    identifier: str,
    requested_ord: int | None = None,
) -> sqlite3.Row:
    try:
        parsed = parse_evidence_handle(identifier)
        if parsed is None:
            return _resolve_paper_row(conn, identifier)
        base, ordinal, _ = parsed
        if requested_ord is not None and requested_ord != ordinal:
            raise RetrievalError(
                "invalid_argument",
                f"The evidence handle names ordinal {ordinal}.",
                exit_code=EXIT_USAGE,
                details={"handle": identifier, "ordinal": ordinal},
            )
        if not conn.in_transaction:
            conn.execute("BEGIN")
        try:
            row = _resolve_paper_row(conn, base, strip_fragment=False)
        except RetrievalError as exc:
            if exc.code in {"not_found", "ambiguous_identifier"}:
                raise StaleHandleError(identifier) from exc
            raise
        check_passage(conn, int(row["paper_id"]), identifier, parsed)
        return row
    except StaleHandleError as exc:
        remedies = [{"kind": "use_handle", "handle": exc.replacement}] if exc.replacement else []
        raise RetrievalError(
            "stale_handle",
            str(exc),
            exit_code=EXIT_CONFLICT,
            details={"handle": identifier},
            remedies=remedies,
        ) from exc


def is_retracted(conn: sqlite3.Connection, paper_id: int) -> bool:
    if "retracted" not in _table_columns(conn, "papers"):
        return False
    row = conn.execute("SELECT retracted FROM papers WHERE id=?", (paper_id,)).fetchone()
    return bool(row and row[0])


def cited_passages(conn: sqlite3.Connection, handle: str) -> list[sqlite3.Row]:
    """Resolve only chunks at a citation's location inside the caller's read snapshot."""
    if handle.startswith("evidence:"):
        row = _checked_paper_row(conn, handle)
        parsed = parse_evidence_handle(handle)
        if parsed is None:
            raise ResourceNotFoundError("Unrecognized evidence handle.")
        field, number = "ord", parsed[1]
    else:
        match = re.search(r"#(chunk|chunk_id|p):(-?[0-9]{1,19})$", handle)
        if match is None:
            raise RetrievalError(
                "invalid_argument",
                "Supply a passage or physical page handle.",
                exit_code=EXIT_USAGE,
            )
        field = {"chunk": "ord", "chunk_id": "id", "p": "page"}[match[1]]
        number = int(match[2])
        if not -(2**63) <= number < 2**63 or (field != "ord" and number < 0):
            raise ResourceNotFoundError("The passage identifier is out of range.")
        row = _resolve_paper_row(conn, handle[: match.start()], strip_fragment=False)
    if field == "page" and "page" not in _table_columns(conn, "chunks"):
        raise ResourceNotFoundError("This index has no physical page locations.")
    rows = conn.execute(
        f"SELECT id, paper_id, ord, text FROM chunks WHERE paper_id=? AND {field}=? ORDER BY ord, id",
        (row["paper_id"], number),
    ).fetchall()
    if not rows:
        raise ResourceNotFoundError(f"No passage at {handle!r}.")
    if field != "page" and len(rows) != 1:
        raise RetrievalError(
            "ambiguous_identifier", "Several passages share this ordinal.", exit_code=EXIT_CONFLICT
        )
    return rows


def _context_rows(
    conn: sqlite3.Connection,
    paper: dict[str, Any],
    identifier: str,
    chunk_ord: int | None,
    window: int,
) -> tuple[list[sqlite3.Row], int | None]:
    """Select the physical page or ordinal window named by a context request."""
    paper_id = paper["paper_id"]
    columns = _table_columns(conn, "chunks")
    select_chunk = _chunk_select_sql(columns, "c")
    page = None
    center_id = None
    # _checked_paper_row already verified an evidence handle in this snapshot.
    evidence = parse_evidence_handle(identifier)
    fragment = _HANDLE_FRAGMENT_RE.search(identifier.strip())
    if evidence:
        chunk_ord = evidence[1]
    elif fragment:
        kind, digits = fragment[0][1:].split(":")
        if len(digits.lstrip("-")) > 19 or not -(2**63) <= int(digits) < 2**63:
            raise ResourceNotFoundError("The passage identifier is out of range.")
        number = int(digits)
        if kind == "p":
            page = number
            if "page" not in columns:
                raise ResourceNotFoundError("This index has no physical page locations.")
            if chunk_ord is None:
                rows = conn.execute(
                    f"SELECT {select_chunk} FROM chunks c WHERE c.paper_id=? AND c.page=? "
                    "ORDER BY c.ord, c.id",
                    (paper_id, page),
                ).fetchall()
                if not rows:
                    raise ResourceNotFoundError(f"No passages on page {page} of {paper['handle']}.")
                return rows, None
        else:
            if kind == "chunk_id":
                center_id = number
                row = conn.execute(
                    f"SELECT {select_chunk} FROM chunks c WHERE c.paper_id=? AND c.id=?",
                    (paper_id, number),
                ).fetchone()
                if row is None:
                    raise ResourceNotFoundError(f"No passage at {identifier!r}.")
                number = row["ord"]
                if number is None and chunk_ord is None:
                    return [row], None
            if chunk_ord is not None and chunk_ord != number:
                raise RetrievalError(
                    "invalid_argument",
                    f"The passage handle names ordinal {number}, but {chunk_ord} was requested.",
                    exit_code=EXIT_USAGE,
                )
            chunk_ord = number
    if chunk_ord is None:
        raise RetrievalError(
            "invalid_argument",
            "Supply a chunk ordinal for a paper handle, or use a passage or page handle.",
            exit_code=EXIT_USAGE,
        )
    return _ordinal_window(
        conn, paper, identifier, select_chunk, chunk_ord, window, page, center_id
    ), chunk_ord


def _ordinal_window(
    conn: sqlite3.Connection,
    paper: dict[str, Any],
    identifier: str,
    select_chunk: str,
    chunk_ord: int,
    window: int,
    page: int | None,
    center_id: int | None,
) -> list[sqlite3.Row]:
    paper_id = paper["paper_id"]
    if not -(2**63) <= chunk_ord < 2**63:
        raise RetrievalError(
            "invalid_argument",
            "Chunk ordinal exceeds the SQLite integer range.",
            exit_code=EXIT_USAGE,
            details={
                "option": "chunk_ord",
                "value": chunk_ord,
                "minimum": -(2**63),
                "maximum": 2**63 - 1,
            },
        )
    # A row ID or a page can distinguish records in legacy data with repeated ordinals.
    order = "(c.page = ?) DESC, c.id" if page is not None else "c.id"
    params = [paper_id, chunk_ord, center_id, center_id]
    if page is not None:
        params.append(page)
    centers = conn.execute(
        f"SELECT {select_chunk} FROM chunks c WHERE c.paper_id=? AND c.ord=? "
        f"AND (? IS NULL OR c.id=?) ORDER BY {order} LIMIT 2",
        params,
    ).fetchall()
    if not centers:
        nearby: list[sqlite3.Row] = []
        for comparison, order in (("<", "DESC"), (">", "ASC")):
            nearby.extend(
                conn.execute(
                    f"SELECT {select_chunk} FROM chunks c WHERE c.paper_id = ? "
                    f"AND c.ord >= 0 AND c.ord {comparison} ? ORDER BY c.ord {order} LIMIT 3",
                    (paper_id, chunk_ord),
                )
            )
        nearest = sorted(nearby, key=lambda r: (abs(int(r["ord"]) - chunk_ord), r["ord"]))[:3]
        matches = [
            chunk_handle(
                paper_id,
                row["ord"],
                chunk_id=row["chunk_id"],
                pmcid=paper["pmcid"],
                pmid=paper["pmid"],
                doi=paper["doi"],
                source_path=paper["source_path"],
                doc_id=paper["doc_id"],
                page=row["page"],
            )
            for row in nearest
        ]
        raise ResourceNotFoundError(
            f"Chunk ord {chunk_ord} not found for paper {identifier!r} (paper_id={paper_id}).",
            details={"paper_id": paper_id, "chunk_ord": chunk_ord},
            matches=list(dict.fromkeys(matches)),
            remedies=[
                {"kind": "use_chunk", "paper": handle, "chunk_ord": row["ord"]}
                for handle, row in zip(matches, nearest, strict=True)
            ],
        )

    if page is not None and centers[0]["page"] != page:
        actual = centers[0]["page"]
        location = f"on page {actual}" if actual is not None else "without a recorded page"
        raise RetrievalError(
            "invalid_argument",
            f"Ordinal {chunk_ord} is {location}. The handle names page {page}.",
            exit_code=EXIT_USAGE,
            details={"chunk_ord": chunk_ord, "actual_page": actual, "requested_page": page},
        )
    if len(centers) > 1 and (page is None or centers[1]["page"] == page):
        raise RetrievalError(
            "ambiguous_identifier", "Several passages share this ordinal.", exit_code=EXIT_CONFLICT
        )
    lo = max(-(2**63), chunk_ord - window)
    hi = min(2**63 - 1, chunk_ord + window)
    rows = conn.execute(
        f"SELECT {select_chunk} FROM chunks c "
        "WHERE c.paper_id = ? AND c.ord BETWEEN ? AND ? AND (c.ord != ? OR c.id = ?) "
        "ORDER BY c.ord, c.id",
        (paper_id, lo, hi, chunk_ord, centers[0]["chunk_id"]),
    ).fetchall()

    return rows


def get_chunk_context(
    workspace: Path,
    paper_identifier: str,
    chunk_ord: int | None = None,
    *,
    include_abstract: bool = False,
    window: int = 2,
    corpus: str | None = None,
    max_chars: int | None = None,
) -> dict[str, Any]:
    """Read a page or the ordinal window around a single cited passage."""
    if window < 0:
        raise _minimum_error("--window", window, 0, "non-negative")
    if max_chars is not None and max_chars <= 0:
        raise _minimum_error("--max-chars", max_chars, 1, "a positive integer")

    db_path = _require_db(workspace)
    with closing(open_readonly_db(db_path)) as conn:
        conn.execute("BEGIN")
        paper_row = _checked_paper_row(conn, paper_identifier, chunk_ord)
        paper_id = int(paper_row["paper_id"])

        total_chunks = int(
            conn.execute("SELECT count(*) FROM chunks WHERE paper_id = ?", (paper_id,)).fetchone()[
                0
            ]
        )
        paper_dict = _row_to_paper_dict(paper_row, chunk_count=total_chunks)
        if not include_abstract:
            paper_dict.pop("abstract")
        _disambiguate_file_handles(conn, [paper_dict])
        rows, chunk_ord = _context_rows(conn, paper_dict, paper_identifier, chunk_ord, window)
        ordinals = list(dict.fromkeys(int(row["ord"]) for row in rows if row["ord"] is not None))
        repeated = {
            r["ord"]
            for r in _batched_in_rows(
                conn,
                "SELECT ord FROM chunks WHERE ord IN",
                ordinals,
                " AND paper_id=? GROUP BY ord HAVING count(*) > 1",
                [paper_id],
            )
        }
        file_handle_path = (
            paper_dict["source_path"] if paper_dict["handle"].startswith("file:") else None
        )
        chunk_items: list[dict[str, Any]] = []
        for row in rows:
            ord_val = _clean_int(row["ord"])
            page_val = _clean_int(row["page"])
            chunk_items.append(
                {
                    "chunk_id": int(row["chunk_id"]),
                    "chunk_ord": ord_val,
                    "is_center": chunk_ord is not None and ord_val == chunk_ord,
                    "handle": chunk_handle(
                        paper_id,
                        ord_val,
                        chunk_id=int(row["chunk_id"]),
                        pmcid=paper_dict["pmcid"],
                        pmid=paper_dict["pmid"],
                        doi=paper_dict["doi"],
                        source_path=file_handle_path,
                        doc_id=paper_dict["doc_id"],
                        page=page_val,
                    ),
                    "section": _clean_str(row["section"]),
                    "page": page_val,
                    "text": str(row["text"] or ""),
                    "text_truncated": False,
                }
            )

    source = source_digest(
        paper_dict["doc_id"], paper_dict["doi"], paper_dict["source_path"], paper_dict["title"]
    )
    for item in chunk_items:
        if item["chunk_ord"] is None or item["chunk_ord"] in repeated:
            item["handle"] = f"{paper_dict['handle']}#chunk_id:{item['chunk_id']}"
        else:
            item["evidence_handle"] = evidence_handle(
                item["handle"], item["chunk_ord"], item["text"], source
            )

    truncated = False
    if chunk_ord is None:
        chunk_items, truncated, _ = _bound_chunk_dicts(chunk_items, max_chars)
    elif max_chars is not None and chunk_items:
        # Keep the center chunk and expand contiguously outward so ord_range has no gaps.
        center_idx = next(i for i, item in enumerate(chunk_items) if item["is_center"])
        center_item = chunk_items[center_idx]
        if len(center_item["text"]) > max_chars:
            clipped = (
                center_item["text"][: max(0, max_chars - 3)].rstrip() + "..."
                if max_chars >= 4
                else center_item["text"][:max_chars]
            )
            chunk_items = [{**center_item, "text": clipped, "text_truncated": True}]
            truncated = True
        else:
            left = center_idx
            right = center_idx
            used = len(center_item["text"])
            left_open = left > 0
            right_open = right < len(chunk_items) - 1
            while left_open or right_open:
                progressed = False
                if left_open:
                    cand = chunk_items[left - 1]
                    if used + len(cand["text"]) <= max_chars:
                        left -= 1
                        used += len(cand["text"])
                        left_open = left > 0
                        progressed = True
                    else:
                        left_open = False
                        truncated = True
                if right_open:
                    cand = chunk_items[right + 1]
                    if used + len(cand["text"]) <= max_chars:
                        right += 1
                        used += len(cand["text"])
                        right_open = right < len(chunk_items) - 1
                        progressed = True
                    else:
                        right_open = False
                        truncated = True
                if not progressed:
                    break
            if left > 0 or right < len(chunk_items) - 1:
                truncated = True
            chunk_items = chunk_items[left : right + 1]

    ord_range = (
        [chunk_items[0]["chunk_ord"], chunk_items[-1]["chunk_ord"]]
        if chunk_items
        else [chunk_ord, chunk_ord]
    )
    return {
        "corpus": corpus,
        "workspace": str(workspace),
        "paper": paper_dict,
        "center_ord": chunk_ord,
        "window": window if chunk_ord is not None else None,
        "ord_range": ord_range,
        "truncated": truncated,
        "chunks": chunk_items,
    }


def _bound_chunk_dicts(
    items: list[dict[str, Any]],
    budget: int | None,
    *,
    allow_empty_first: bool = False,
) -> tuple[list[dict[str, Any]], bool, int]:
    """Bound a list of chunk dicts to a total text character budget.

    Returns (bounded_items, was_truncated, chars_used).
    """
    if budget is None:
        return items, False, sum(len(item["text"]) for item in items)
    if budget <= 0:
        return [], bool(items), 0

    out: list[dict[str, Any]] = []
    used = 0
    was_truncated = False
    for item in items:
        text_len = len(item["text"])
        if out and used + text_len > budget:
            was_truncated = True
            break
        if not out and text_len > budget:
            if allow_empty_first:
                was_truncated = True
                break
            clipped = (
                item["text"][: max(0, budget - 3)].rstrip() + "..."
                if budget >= 4
                else item["text"][:budget]
            )
            out.append({**item, "text": clipped, "text_truncated": True})
            used += len(clipped)
            was_truncated = True
            break
        out.append(item)
        used += text_len
    return out, was_truncated, used


def get_paper(
    workspace: Path,
    identifier: str,
    *,
    corpus: str | None = None,
    section: str | None = None,
    tables_only: bool = False,
    max_chars: int | None = None,
) -> dict[str, Any]:
    """Retrieve full paper metadata, abstract, requested sections, and extracted tables."""
    if max_chars is not None and max_chars <= 0:
        raise _minimum_error("--max-chars", max_chars, 1, "a positive integer")

    db_path = _require_db(workspace)
    warnings: list[str] = []
    with closing(open_readonly_db(db_path)) as conn:
        paper_row = _checked_paper_row(conn, identifier)
        paper_id = int(paper_row["paper_id"])
        chunk_cols = _table_columns(conn, "chunks")
        has_section_col = "section" in chunk_cols
        select_chunk = _chunk_select_sql(chunk_cols, "c")

        rows = conn.execute(
            f"SELECT {select_chunk} FROM chunks c WHERE c.paper_id = ? ORDER BY c.ord ASC",
            (paper_id,),
        ).fetchall()

        paper_dict = _row_to_paper_dict(paper_row, chunk_count=len(rows))
        _disambiguate_file_handles(conn, [paper_dict])
        file_handle_path = (
            paper_dict["source_path"] if paper_dict["handle"].startswith("file:") else None
        )
        source = source_digest(
            paper_dict["doc_id"], paper_dict["doi"], paper_dict["source_path"], paper_dict["title"]
        )
        available_sections: list[str] = []
        seen_sections: set[str] = set()
        all_chunks: list[dict[str, Any]] = []
        table_chunks: list[dict[str, Any]] = []

        for row in rows:
            ord_val = _clean_int(row["ord"])
            page_val = _clean_int(row["page"])
            sec_val = _clean_str(row["section"])
            text = str(row["text"] or "")
            if sec_val and sec_val not in seen_sections:
                seen_sections.add(sec_val)
                available_sections.append(sec_val)

            item: dict[str, Any] = {
                "chunk_id": int(row["chunk_id"]),
                "chunk_ord": ord_val,
                "handle": chunk_handle(
                    paper_id,
                    ord_val,
                    chunk_id=int(row["chunk_id"]),
                    pmcid=paper_dict["pmcid"],
                    pmid=paper_dict["pmid"],
                    doi=paper_dict["doi"],
                    source_path=file_handle_path,
                    doc_id=paper_dict["doc_id"],
                    page=page_val,
                ),
                "section": sec_val,
                "page": page_val,
                "is_table": is_table_chunk(sec_val, text),
                "text": text,
                "text_truncated": False,
            }
            if ord_val is not None:
                item["evidence_handle"] = evidence_handle(item["handle"], ord_val, text, source)
            all_chunks.append(item)
            if item["is_table"]:
                table_chunks.append(item)

    if section and not has_section_col:
        warnings.append(
            "Corpus database has no 'chunks.section' column; using leading-heading heuristic for --section."
        )

    if section:
        filtered_chunks = [
            c
            for c in all_chunks
            if _section_matches(section, c["section"], c["text"], has_section_col=has_section_col)
        ]
        if not filtered_chunks:
            warnings.append(
                f"No passages matched section {section!r}. "
                + (
                    "Available sections include " + ", ".join(available_sections[:5]) + "."
                    if available_sections
                    else "Try omitting --section."
                )
            )
    elif tables_only:
        filtered_chunks = list(table_chunks)
    else:
        filtered_chunks = all_chunks

    bounded_chunks, truncated, used_chars = _bound_chunk_dicts(filtered_chunks, max_chars)
    payload: dict[str, Any] = {
        "corpus": corpus,
        "workspace": str(workspace),
        "paper": {
            **paper_dict,
            "available_sections": available_sections,
        },
        "section": section,
        "tables_included": tables_only,
        "total_chunks_returned": len(bounded_chunks),
        "truncated": truncated,
        "chunks": bounded_chunks,
    }
    if tables_only:
        if section is None:
            # Avoid duplicating the table budget or returning divergent lists.
            payload["tables"] = bounded_chunks
        else:
            included_ids = {c["chunk_id"] for c in bounded_chunks}
            extra_tables = [t for t in table_chunks if t["chunk_id"] not in included_ids]
            remaining = None if max_chars is None else max(0, max_chars - used_chars)
            bounded_extra, tables_truncated, _ = _bound_chunk_dicts(
                extra_tables,
                remaining,
                allow_empty_first=bool(bounded_chunks),
            )
            already_tables = [c for c in bounded_chunks if c["is_table"]]
            payload["tables"] = sorted(
                [*already_tables, *bounded_extra],
                key=lambda item: item["chunk_ord"] or 0,
            )
            payload["truncated"] = truncated or tables_truncated
    if warnings:
        payload["warnings"] = warnings
    return payload
