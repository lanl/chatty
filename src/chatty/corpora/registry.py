"""Named corpora registry with strict on-disk isolation (ADR 0006)."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import sqlite3
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, Any

from chatty.cli_json import (
    EXIT_CONFLICT,
    EXIT_ERROR,
    EXIT_NOT_FOUND,
    EXIT_USAGE,
    StructuredCLIError,
    close_names,
)
from chatty.rag.litkit_provider import database_path, missing_indices
from chatty.rag.models import model_cache, required_models

if TYPE_CHECKING:
    from chatty.config import Config

CORPUS_SCHEMA_VERSION = 1
REGISTRY_SCHEMA_VERSION = 1
CORPUS_SUBDIRS: tuple[str, ...] = ("sources", "tars", "sqlite", "indices")
CORPUS_MANIFEST_FILE = "corpus.json"
REGISTRY_FILE = "registry.json"
REGISTRY_LOCK_FILE = ".registry.lock"
CORPUS_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
RESERVED_CORPUS_NAMES = frozenset({".", "..", REGISTRY_FILE, CORPUS_MANIFEST_FILE})
OPTIONAL_PAPER_COLUMNS: tuple[str, ...] = ("doi", "year", "authors", "journal")
OPTIONAL_CHUNK_COLUMNS: tuple[str, ...] = ("section",)


class CorpusMode(StrEnum):
    """Defaults available when creating a named corpus."""

    research = "research"


class CorpusError(StructuredCLIError):
    """Base exception for corpus registry errors."""


class InvalidCorpusNameError(CorpusError):
    """Raised when a corpus name is invalid or unsafe."""

    def __init__(self, name: str, reason: str) -> None:
        super().__init__(
            "invalid_argument",
            f"Invalid corpus name {name!r}: {reason}",
            exit_code=EXIT_USAGE,
            details={"corpus": name},
        )


class CorpusNotFoundError(CorpusError):
    """Raised when a requested corpus or external path does not exist."""

    def __init__(
        self,
        message: str,
        *,
        corpus: str | None = None,
        path: Path | None = None,
        close_matches: list[str] | None = None,
    ) -> None:
        details: dict[str, Any] = {}
        if corpus is not None:
            details["corpus"] = corpus
        if path is not None:
            details["path"] = str(path)
        details["close_matches"] = close_matches or []
        super().__init__(
            "not_found",
            message,
            exit_code=EXIT_NOT_FOUND,
            details=details,
            remedies=[{"kind": "use_name", "name": name} for name in close_matches or ()],
        )


class CorpusAlreadyExistsError(CorpusError):
    """Raised when creating or attaching a corpus with a duplicate name."""

    def __init__(self, name: str) -> None:
        super().__init__(
            "already_exists",
            f"Corpus {name!r} already exists.",
            exit_code=EXIT_CONFLICT,
            details={"corpus": name},
        )


class CorpusReadOnlyError(CorpusError):
    """Raised when a write operation targets a read-only corpus."""

    def __init__(self, name: str) -> None:
        super().__init__(
            "read_only",
            f"Corpus {name!r} is read-only and cannot be modified.",
            exit_code=EXIT_CONFLICT,
            details={"corpus": name},
        )


class CorpusCorruptError(CorpusError):
    """Raised when a corpus manifest or registry file cannot be parsed."""

    def __init__(self, message: str, *, path: Path) -> None:
        super().__init__(
            "corrupt_corpus",
            message,
            exit_code=EXIT_ERROR,
            details={"path": str(path)},
        )


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _chmod_private(path: Path, mode: int) -> None:
    if os.name != "nt":
        with suppress(OSError):
            path.chmod(mode)


def _mkdir_private(path: Path) -> None:
    """Create a directory tree and restrict newly created corpus dirs to 0700 on POSIX."""
    missing: list[Path] = []
    cur = path
    while not cur.exists():
        missing.append(cur)
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    for created in reversed(missing):
        _chmod_private(created, 0o700)


@contextmanager
def _registry_lock(corpora_dir: Path) -> Iterator[None]:
    """Serialize registry mutations on a persistent lock file shared by all writers."""
    _mkdir_private(corpora_dir)
    lock_path = corpora_dir / REGISTRY_LOCK_FILE
    with lock_path.open("a+b") as handle:
        _chmod_private(lock_path, 0o600)
        if sys.platform == "win32":
            import msvcrt

            # Windows byte-range locks can extend past EOF. Every writer locks
            # byte zero of the same file, including when the file is empty.
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    _mkdir_private(path.parent)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        _chmod_private(tmp_path, 0o600)
        # A Windows reader can briefly deny replacement of an open file.
        # Retry the same complete temp file, never unlinking the old record.
        for delay in (0.01, 0.02, 0.04, 0.08, 0.16, None):
            try:
                os.replace(tmp_path, path)
                break
            except PermissionError as exc:
                if delay is None or getattr(exc, "winerror", None) not in (5, 32):
                    raise
                time.sleep(delay)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _py_lower(value: object) -> str:
    return value.lower() if isinstance(value, str) else ""


def _connect_checked(uri: str) -> sqlite3.Connection:
    conn = sqlite3.connect(uri, uri=True)
    try:
        conn.row_factory = sqlite3.Row
        conn.create_function("py_lower", 1, _py_lower)
        conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
    except BaseException:
        # Windows cannot delete or replace a database file that is still open.
        conn.close()
        raise
    return conn


def open_readonly_db(db_path: Path) -> sqlite3.Connection:
    """Open a LitKit SQLite database strictly read-only.

    Falls back to immutable=1 when reading a database on a read-only filesystem
    or directory where SQLite cannot create WAL shared-memory files. A connection
    that fails, for example on a file that is not a database, is closed.
    """
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    try:
        return _connect_checked(uri)
    except sqlite3.OperationalError:
        return _connect_checked(f"{uri}&immutable=1")


def check_retrieval_tables(conn: sqlite3.Connection) -> None:
    """Read the columns required by passage retrieval, including legacy databases."""
    conn.execute("SELECT id FROM papers LIMIT 1").fetchone()
    conn.execute("SELECT id, paper_id, ord, text FROM chunks LIMIT 1").fetchone()


@dataclass(frozen=True)
class CorpusRecord:
    """Metadata describing a managed or attached named corpus."""

    name: str
    path: Path
    description: str = ""
    managed: bool = True
    read_only: bool = False
    schema_version: int = CORPUS_SCHEMA_VERSION
    created_at: str = ""
    provenance: dict[str, Any] = field(default_factory=dict)

    mode: str = CorpusMode.research

    def to_dict(self, *, full_provenance: bool = True) -> dict[str, Any]:
        provenance = self.provenance
        documents = provenance.get("documents")
        if not full_provenance and isinstance(documents, list):
            provenance = {key: value for key, value in provenance.items() if key != "documents"}
            provenance["document_count"] = len(documents)
        return {
            "name": self.name,
            "mode": self.mode,
            "path": str(self.path),
            "description": self.description,
            "managed": self.managed,
            "read_only": self.read_only,
            "schema_version": self.schema_version,
            "created_at": self.created_at,
            "provenance": provenance,
        }


@dataclass(frozen=True)
class CorpusStatus:
    """Read-only diagnostic status of a named corpus."""

    corpus: CorpusRecord
    exists: bool
    database_path: Path
    database_present: bool
    missing_indices: list[str]
    index_ready: bool
    papers_indexed: int
    papers_total: int
    chunks_indexed: int
    chunks_total: int
    tar_count: int
    metadata_columns: dict[str, list[str]]
    hf_cache: Path
    models_ready: bool
    modes: dict[str, dict[str, Any]]
    job: dict[str, Any]

    def to_dict(self, *, full_provenance: bool = True) -> dict[str, Any]:
        return {
            **self.corpus.to_dict(full_provenance=full_provenance),
            "exists": self.exists,
            "database_path": str(self.database_path),
            "database_present": self.database_present,
            "missing_indices": self.missing_indices,
            "index_ready": self.index_ready,
            "papers_indexed": self.papers_indexed,
            "papers_total": self.papers_total,
            "chunks_indexed": self.chunks_indexed,
            "chunks_total": self.chunks_total,
            "tar_count": self.tar_count,
            "metadata_columns": self.metadata_columns,
            "hf_cache": str(self.hf_cache),
            "models_ready": self.models_ready,
            "modes": self.modes,
            "job": self.job or None,
        }


def validate_corpus_name(name: str) -> str:
    """Validate a corpus name as a safe single-segment identifier."""
    cleaned = name.strip()
    if not cleaned:
        raise InvalidCorpusNameError(name, "name cannot be empty.")
    if cleaned != name:
        raise InvalidCorpusNameError(name, "name must not have leading or trailing whitespace.")
    if (
        cleaned.lower() in RESERVED_CORPUS_NAMES
        or ".." in cleaned
        or "/" in cleaned
        or "\\" in cleaned
    ):
        raise InvalidCorpusNameError(name, "reserved or unsafe path sequence.")
    if not CORPUS_NAME_RE.match(cleaned):
        raise InvalidCorpusNameError(
            name,
            "use 1-64 characters starting with an alphanumeric, containing only letters, digits, '.', '_', or '-'.",
        )
    return cleaned


def _matches_directory_name(entry: Path, manifest_name: object) -> bool:
    """Check the stored spelling without requiring a listing of the registry."""
    if sys.platform == "darwin":
        # realpath preserves the caller's case on APFS. Ask the kernel for
        # the directory's name. Search access suffices for a known path.
        import fcntl

        # Darwin's <sys/fcntl.h> defines O_SEARCH as O_EXEC | O_DIRECTORY.
        # Python built against an older SDK may omit both O_SEARCH and O_EXEC.
        search = getattr(os, "O_SEARCH", 0x40000000 | os.O_DIRECTORY)
        fd = os.open(entry, search)
        try:
            path = fcntl.fcntl(fd, fcntl.F_GETPATH, bytes(1024))
            return os.fsdecode(os.path.basename(path.partition(b"\0")[0])) == entry.name
        finally:
            os.close(fd)
    if sys.platform == "win32":
        return entry.resolve().name == entry.name
    if sys.platform == "linux" and hasattr(os, "O_PATH"):
        # Case-folded Linux directories also preserve spelling in the dentry.
        fd = os.open(entry, os.O_PATH)
        try:
            with suppress(OSError):  # procfs may be unavailable.
                return os.path.basename(os.readlink(f"/proc/self/fd/{fd}")) == entry.name
        finally:
            os.close(fd)
    # Without a canonical name API, keep the manifest fast path and only
    # enumerate the parent to disambiguate mismatches.
    return manifest_name == entry.name or entry.name in os.listdir(entry.parent)


def _read_manifest(manifest_path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CorpusCorruptError(
            f"Could not read corpus manifest {manifest_path}: {exc}",
            path=manifest_path,
        ) from exc
    if not isinstance(raw, dict):
        raise CorpusCorruptError(
            f"Corpus manifest {manifest_path} must be a JSON object.",
            path=manifest_path,
        )
    return raw


def _manifest_mode(data: dict[str, Any], path: Path) -> str:
    mode = data.get("mode", CorpusMode.research)
    if not isinstance(mode, str) or not mode.strip():
        raise CorpusCorruptError(f"Invalid corpus mode in {path}: {mode!r}.", path=path)
    return mode


def _parse_schema_version(data: dict[str, Any], path: Path) -> int:
    raw = data.get("schema_version", CORPUS_SCHEMA_VERSION)
    if isinstance(raw, bool):
        raise CorpusCorruptError(f"Invalid schema_version in {path}.", path=path)
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise CorpusCorruptError(
            f"Invalid schema_version in {path}: {raw!r}.",
            path=path,
        ) from exc


def _count_tars(workspace: Path) -> int:
    tars_dir = workspace / "tars"
    if not tars_dir.is_dir():
        return 0
    count = 0
    for path in tars_dir.rglob("*"):
        if path.is_file() and (
            path.name.endswith(".tar")
            or path.name.endswith(".tar.gz")
            or path.name.endswith(".tgz")
        ):
            count += 1
    return count


def _inspect_sqlite(
    db_path: Path,
) -> tuple[bool, int, int, int, int, dict[str, list[str]]]:
    if not db_path.is_file():
        return False, 0, 0, 0, 0, {"papers": [], "chunks": []}
    try:
        with closing(open_readonly_db(db_path)) as conn:
            check_retrieval_tables(conn)
            paper_cols = {
                str(row[1]) for row in conn.execute("PRAGMA table_info(papers)").fetchall()
            }
            chunk_cols = {
                str(row[1]) for row in conn.execute("PRAGMA table_info(chunks)").fetchall()
            }
            if "in_index" in paper_cols:
                p_row = conn.execute(
                    "SELECT count(*), COALESCE(sum(CASE WHEN in_index=1 THEN 1 ELSE 0 END), 0) "
                    "FROM papers"
                ).fetchone()
                papers_total, papers_indexed = int(p_row[0]), int(p_row[1])
            else:
                papers_total = int(conn.execute("SELECT count(*) FROM papers").fetchone()[0])
                papers_indexed = papers_total

            if "in_index" in chunk_cols:
                c_row = conn.execute(
                    "SELECT count(*), COALESCE(sum(CASE WHEN in_index=1 THEN 1 ELSE 0 END), 0) "
                    "FROM chunks"
                ).fetchone()
                chunks_total, chunks_indexed = int(c_row[0]), int(c_row[1])
            else:
                chunks_total = int(conn.execute("SELECT count(*) FROM chunks").fetchone()[0])
                chunks_indexed = chunks_total

            optional_present = {
                "papers": [col for col in OPTIONAL_PAPER_COLUMNS if col in paper_cols],
                "chunks": [col for col in OPTIONAL_CHUNK_COLUMNS if col in chunk_cols],
            }
            return (
                True,
                papers_indexed,
                papers_total,
                chunks_indexed,
                chunks_total,
                optional_present,
            )
    except sqlite3.Error:
        return False, 0, 0, 0, 0, {"papers": [], "chunks": []}


def _with_local_documents(record: CorpusRecord, db_path: Path) -> CorpusRecord:
    """Read imported names from committed papers, even if the originals have moved."""
    if not record.managed or "documents" in record.provenance:
        # Attached and bundled corpora can carry their own attributed manifests.
        return record
    with closing(open_readonly_db(db_path)) as db:
        if "source_path" not in {row[1] for row in db.execute("PRAGMA table_info(papers)")}:
            return record
        documents = []
        for paper_id, name in db.execute(
            "SELECT id, source_path FROM papers WHERE source_path IS NOT NULL ORDER BY id"
        ):
            if not isinstance(name, str) or not name:
                continue
            # Never resolve a link or expose an absolute path from an older index.
            path = PureWindowsPath(name)
            if path.root or ".." in path.parts or re.match(r"[A-Za-z][A-Za-z0-9+.-]*:[/\\]", name):
                continue
            documents.append({"file": name, "paper_id": paper_id})
    if not documents:
        return record
    return replace(record, provenance={**record.provenance, "documents": documents})


def _models_ready(cache: Path) -> bool:
    try:
        return all(model.ready(cache) for model in required_models(with_pdf=False))
    except (ImportError, OSError, ValueError):
        return False


class CorpusRegistry:
    """Manages isolated local corpora under corpora_dir and attached external corpora."""

    def __init__(self, corpora_dir: Path) -> None:
        root = corpora_dir.expanduser()
        if not root.is_absolute():
            # A shell can enter a corpus via a symlink or a Windows junction.
            # Resolve the working directory before '..' selects its physical parent.
            root = Path.cwd().resolve() / root
        self.corpora_dir = root.resolve()

    @property
    def registry_path(self) -> Path:
        return self.corpora_dir / REGISTRY_FILE

    def _load_attached(self) -> dict[str, dict[str, Any]]:
        if not self.registry_path.is_file():
            return {}
        raw = _read_manifest(self.registry_path)
        attached = raw.get("attached", {})
        if not isinstance(attached, dict):
            raise CorpusCorruptError(
                f"Invalid 'attached' mapping in {self.registry_path}.",
                path=self.registry_path,
            )
        return {str(k): v for k, v in attached.items() if isinstance(v, dict)}

    def _save_attached(self, attached: dict[str, dict[str, Any]]) -> None:
        _write_json_atomic(
            self.registry_path,
            {
                "schema_version": REGISTRY_SCHEMA_VERSION,
                "attached": attached,
            },
        )

    def _managed_record_from_dir(self, entry: Path, *, lookup: bool = False) -> CorpusRecord:
        manifest_path = entry / CORPUS_MANIFEST_FILE
        data = _read_manifest(manifest_path)
        # Even a matching manifest can be stale after a case-only rename.
        if lookup and not _matches_directory_name(entry, data.get("name")):
            raise self._unknown_name(entry.name)
        raw_name = str(data.get("name") or entry.name)
        if raw_name != entry.name:
            raise CorpusCorruptError(
                f"Manifest name {raw_name!r} does not match directory {entry.name!r}.",
                path=manifest_path,
            )
        return CorpusRecord(
            name=entry.name,
            mode=_manifest_mode(data, manifest_path),
            path=entry.resolve(),
            description=str(data.get("description") or ""),
            managed=True,
            read_only=bool(data.get("read_only", False)),
            schema_version=_parse_schema_version(data, manifest_path),
            created_at=str(data.get("created_at") or ""),
            provenance=dict(data.get("provenance") or {})
            if isinstance(data.get("provenance"), dict)
            else {},
        )

    def _load_managed(self, *, skip_corrupt: bool = True) -> dict[str, CorpusRecord]:
        if not self.corpora_dir.is_dir():
            return {}
        managed: dict[str, CorpusRecord] = {}
        for entry in sorted(self.corpora_dir.iterdir(), key=lambda p: p.name):
            if entry.is_symlink() or not entry.is_dir():
                continue
            manifest_path = entry / CORPUS_MANIFEST_FILE
            if not manifest_path.is_file():
                continue
            try:
                record = self._managed_record_from_dir(entry)
            except CorpusCorruptError:
                if skip_corrupt:
                    continue
                raise
            managed[record.name] = record
        return managed

    def _attached_record(self, name: str, data: dict[str, Any]) -> CorpusRecord:
        raw_path = str(data.get("path") or "").strip()
        if not raw_path:
            raise CorpusCorruptError(
                f"Attached corpus {name!r} is missing a valid path in {self.registry_path}.",
                path=self.registry_path,
            )
        target = Path(raw_path).expanduser()
        return CorpusRecord(
            name=name,
            mode=_manifest_mode(data, self.registry_path),
            path=target,
            description=str(data.get("description") or ""),
            managed=False,
            read_only=bool(data.get("read_only", False)),
            schema_version=_parse_schema_version(data, self.registry_path),
            created_at=str(data.get("created_at") or ""),
            provenance=dict(data.get("provenance") or {})
            if isinstance(data.get("provenance"), dict)
            else {},
        )

    def list_corpora(self, *, only: list[str] | None = None) -> list[CorpusRecord]:
        """Return all valid managed and attached corpora sorted by name."""
        records: dict[str, CorpusRecord] = {}
        if only:
            for name in only:
                with suppress(CorpusNotFoundError, CorpusCorruptError):
                    records[name] = self.get(name)
            return sorted(records.values(), key=lambda r: r.name.lower())
        for name, data in self._load_attached().items():
            with suppress(CorpusCorruptError):
                records[name] = self._attached_record(name, data)
        records.update(self._load_managed(skip_corrupt=True))
        return sorted(records.values(), key=lambda r: r.name.lower())

    def _unknown_name(self, name: str) -> CorpusNotFoundError:
        # A search-only registry permits direct lookups but no suggestions.
        matches: list[str] = []
        with suppress(PermissionError):
            matches = close_names(name, (record.name for record in self.list_corpora()))
        return CorpusNotFoundError(
            f"Corpus {name!r} not found. Run `chatty corpus list` to see available corpora. "
            f"To build a new corpus from local files, run `chatty corpus create {name} "
            "--from-folder FOLDER`. Use the directory containing "
            "the files for FOLDER.",
            corpus=name,
            close_matches=matches,
        )

    def _is_managed(self, name: str) -> bool:
        candidate = self.corpora_dir / name
        return (
            not candidate.is_symlink()
            and candidate.is_dir()
            and (candidate / CORPUS_MANIFEST_FILE).is_file()
        )

    def get(self, name: str) -> CorpusRecord:
        """Resolve a corpus by name directly without failing on unrelated corrupt corpora."""
        validated = validate_corpus_name(name)
        if self._is_managed(validated):
            return self._managed_record_from_dir(self.corpora_dir / validated, lookup=True)
        attached = self._load_attached()
        if validated in attached:
            return self._attached_record(validated, attached[validated])
        raise self._unknown_name(validated)

    def _assert_not_duplicate(self, name: str) -> None:
        lower = name.lower()
        for existing_name in self._load_attached():
            if existing_name.lower() == lower:
                raise CorpusAlreadyExistsError(name)
        if self.corpora_dir.is_dir():
            for entry in self.corpora_dir.iterdir():
                if entry.name.lower() == lower:
                    raise CorpusAlreadyExistsError(name)

    def preview_create(self, name: str, description: str) -> dict[str, Any]:
        validated = validate_corpus_name(name)
        self._assert_not_duplicate(validated)
        return {
            "action": "create",
            "corpus": validated,
            "path": str(self.corpora_dir / validated),
            "description": description,
            "dry_run": True,
        }

    def create(
        self,
        name: str,
        *,
        description: str = "",
        mode: CorpusMode = CorpusMode.research,
        provenance: dict[str, Any] | None = None,
        example: bool = False,
    ) -> CorpusRecord:
        """Create a new isolated local corpus under corpora_dir/<name>/."""
        validated = validate_corpus_name(name)
        mode = CorpusMode(mode)
        with _registry_lock(self.corpora_dir):
            self._assert_not_duplicate(validated)
            corpus_dir = self.corpora_dir / validated
            created_at = _utc_now_iso()
            prov = dict(provenance or {})
            with tempfile.TemporaryDirectory(dir=self.corpora_dir, prefix=".create-") as tmp:
                staged = Path(tmp) / validated
                staged.mkdir(mode=0o700)
                for subdir in CORPUS_SUBDIRS:
                    _mkdir_private(staged / subdir)
                if example:
                    from chatty.corpora.example import install_example_corpus

                    prov.update(install_example_corpus(staged, corpus_dir.resolve()))
                manifest = {
                    "schema_version": CORPUS_SCHEMA_VERSION,
                    "name": validated,
                    "mode": mode.value,
                    "description": description,
                    "read_only": False,
                    "created_at": created_at,
                    "provenance": prov,
                }
                _write_json_atomic(staged / CORPUS_MANIFEST_FILE, manifest)
                registry = str(self.corpora_dir)
                # PowerShell also treats typographic single quotes as delimiters.
                powershell_registry = re.sub(r"['‘’‚‛]", lambda m: m[0] * 2, registry)
                (staged / "AGENTS.md").write_text(
                    f"# Searching the {validated} corpus\n\n"
                    "For questions about these documents, search the indexed passages before "
                    "opening source files. Select this registry once per shell, even if "
                    "you change directories.\n\n"
                    f"- Bash or zsh: `export CHATTY_CORPORA_DIR={shlex.quote(registry)}`\n"
                    f"- PowerShell: `$env:CHATTY_CORPORA_DIR = '{powershell_registry}'`\n\n"
                    "Replace SEARCH_TERMS with words from the question.\n\n"
                    f'`chatty retrieve "SEARCH_TERMS" --corpus {validated} --mode exact --json`\n\n'
                    "Use the returned evidence_handle to cite a passage. Run `chatty skill` "
                    "for the guide to expanding context and verifying quotations.\n",
                    encoding="utf-8",
                )
                try:
                    staged.rename(corpus_dir)
                except OSError as exc:
                    if corpus_dir.exists():
                        raise CorpusAlreadyExistsError(validated) from exc
                    raise
        return CorpusRecord(
            name=validated,
            mode=mode.value,
            path=corpus_dir.resolve(),
            description=description,
            managed=True,
            read_only=False,
            schema_version=CORPUS_SCHEMA_VERSION,
            created_at=created_at,
            provenance=prov,
        )

    def attach(
        self,
        name: str,
        path: Path,
        *,
        read_only: bool = False,
        description: str | None = None,
    ) -> CorpusRecord:
        """Register an existing external corpus directory without modifying it."""
        validated = validate_corpus_name(name)
        resolved = path.expanduser().resolve()
        if not resolved.is_dir():
            raise CorpusNotFoundError(
                f"External corpus path does not exist or is not a directory: {resolved}",
                corpus=validated,
                path=resolved,
            )

        # Inherit metadata from an existing corpus.json if present (strictly read-only).
        inherited_mode: str = CorpusMode.research
        inherited_desc = ""
        inherited_prov: dict[str, Any] = {}
        inherited_read_only = False
        external_manifest = resolved / CORPUS_MANIFEST_FILE
        if external_manifest.is_file():
            raw: dict[str, Any] = {}
            with suppress(CorpusCorruptError):
                raw = _read_manifest(external_manifest)
            inherited_mode = _manifest_mode(raw, external_manifest)
            inherited_desc = str(raw.get("description") or "")
            inherited_read_only = bool(raw.get("read_only", False))
            if isinstance(raw.get("provenance"), dict):
                inherited_prov = dict(raw["provenance"])

        effective_desc = inherited_desc if description is None else description
        effective_read_only = read_only or inherited_read_only
        created_at = _utc_now_iso()
        entry: dict[str, Any] = {
            "schema_version": CORPUS_SCHEMA_VERSION,
            "name": validated,
            "path": str(resolved),
            "description": effective_desc,
            "mode": inherited_mode,
            "read_only": effective_read_only,
            "created_at": created_at,
            "provenance": inherited_prov,
        }
        with _registry_lock(self.corpora_dir):
            self._assert_not_duplicate(validated)
            attached = self._load_attached()
            attached[validated] = entry
            self._save_attached(attached)
        return self._attached_record(validated, entry)

    def status_for_record(
        self,
        record: CorpusRecord,
        *,
        hf_cache: Path | None = None,
        models_ready: bool | None = None,
        count_tars: bool = True,
        include_documents: bool = False,
    ) -> CorpusStatus:
        """Inspect a resolved CorpusRecord strictly read-only."""
        exists = record.path.is_dir()
        db_path = database_path(record.path)
        db_present = exists and db_path.is_file()
        missing = missing_indices(record.path) if exists else ["papers.faiss", "chunks.faiss"]
        db_valid, papers_idx, papers_tot, chunks_idx, chunks_tot, meta_cols = (
            _inspect_sqlite(db_path)
            if db_present
            else (False, 0, 0, 0, 0, {"papers": [], "chunks": []})
        )
        if include_documents and db_valid:
            record = _with_local_documents(record, db_path)
        cache = hf_cache if hf_cache is not None else model_cache(record.path)
        ready = _models_ready(cache) if models_ready is None else models_ready
        from chatty.rag.background import read_job

        job = read_job(record.path)
        exact = db_valid and bool(chunks_tot)
        semantic = "ready" if exact and not missing and ready else "unavailable"
        if (semantic != "ready" or job.get("exact_ready")) and job.get("state") in {
            "importing",
            "building",
            "interrupted",
            "failed",
        }:
            semantic = job["state"]
        fallback = (
            exact and job.get("exact_ready") and semantic in {"building", "failed", "interrupted"}
        )
        modes: dict[str, dict[str, Any]] = {
            "exact": {"state": "ready" if exact else "unavailable"},
            "semantic": {"state": semantic, "done": chunks_idx, "total": chunks_tot},
            "hybrid": {
                "state": "ready" if fallback else semantic,
                "effective_mode": "exact" if fallback else "hybrid",
            },
        }
        return CorpusStatus(
            corpus=record,
            exists=exists,
            database_path=db_path,
            database_present=db_present,
            missing_indices=missing,
            index_ready=bool(exists and db_valid and not missing),
            papers_indexed=papers_idx,
            papers_total=papers_tot,
            chunks_indexed=chunks_idx,
            chunks_total=chunks_tot,
            tar_count=_count_tars(record.path) if (exists and count_tars) else 0,
            metadata_columns=meta_cols,
            hf_cache=cache,
            models_ready=ready,
            modes=modes,
            job=job,
        )

    def status(self, name: str, *, include_documents: bool = False) -> CorpusStatus:
        """Inspect a named corpus strictly read-only."""
        return self.status_for_record(self.get(name), include_documents=include_documents)

    @contextmanager
    def collection_lock(self, name: str) -> Iterator[None]:
        """Keep a collection and a deletion of the same name mutually exclusive."""
        directory = self.corpora_dir / ".collection-locks"
        _mkdir_private(directory)
        path = directory / (validate_corpus_name(name).casefold() + ".lock")
        with path.open("a+b") as lock:
            if sys.platform == "win32":
                import msvcrt

                lock.seek(0)
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as exc:
                    raise CorpusError(
                        "collection_in_progress",
                        f"Corpus {name!r} is in use.",
                        exit_code=EXIT_CONFLICT,
                    ) from exc
            else:
                import fcntl

                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise CorpusError(
                        "collection_in_progress",
                        f"Corpus {name!r} is in use.",
                        exit_code=EXIT_CONFLICT,
                    ) from exc
            yield

    def delete(self, name: str) -> dict[str, Any]:
        """Delete a managed corpus directory or detach an attached external corpus."""
        validated = validate_corpus_name(name)
        if not self.corpora_dir.is_dir():
            raise self._unknown_name(validated)
        candidate = self.corpora_dir / validated
        with self.collection_lock(validated), _registry_lock(self.corpora_dir):
            attached = self._load_attached()
            # Check the real directory name even for a damaged or renamed
            # corpus. The filesystem may open it under a different spelling.
            if not self._is_managed(validated) or validated not in os.listdir(self.corpora_dir):
                if validated in attached:
                    raw_path = str(attached[validated].get("path") or "")
                    attached.pop(validated, None)
                    self._save_attached(attached)
                    return {
                        "name": validated,
                        "path": raw_path,
                        "managed": False,
                        "detached": True,
                        "deleted_files": False,
                    }
                raise self._unknown_name(validated)

            # Honor read_only independently of the name, mode and schema.
            # A malformed JSON file can be cleaned up, but a failed read
            # must not silently grant permission to delete the corpus.
            try:
                manifest = _read_manifest(candidate / CORPUS_MANIFEST_FILE)
            except CorpusCorruptError as exc:
                if isinstance(exc.__cause__, OSError):
                    raise
                manifest = {}
            if manifest.get("read_only"):
                raise CorpusReadOnlyError(validated)

            target = candidate.resolve()
            if target.parent != self.corpora_dir.resolve():
                raise CorpusError(
                    "corrupt_corpus",
                    f"Refusing to delete corpus outside corpora_dir: {target}",
                    exit_code=EXIT_ERROR,
                    details={"corpus": validated, "path": str(target)},
                )
            from chatty.rag.background import read_job

            if read_job(target).get("state") in {"importing", "building"}:
                raise CorpusError(
                    "index_in_progress",
                    "Wait for the active index job before deleting this corpus.",
                    exit_code=EXIT_CONFLICT,
                )
            shutil.rmtree(target)
            return {
                "name": validated,
                "path": str(target),
                "managed": True,
                "detached": False,
                "deleted_files": True,
            }


def resolve_workspace(
    config: Config,
    corpus_name: str | None = None,
    *,
    require_writable: bool = False,
) -> tuple[Path, CorpusRecord | None]:
    """Resolve either a named corpus or the default configured rag_workspace."""
    if corpus_name is None:
        return config.get_rag_workspace().resolve(), None

    registry = CorpusRegistry(config.get_corpora_dir())
    record = registry.get(corpus_name)
    if require_writable and record.read_only:
        raise CorpusReadOnlyError(record.name)
    if not record.path.is_dir():
        raise CorpusNotFoundError(
            f"Corpus {record.name!r} directory does not exist: {record.path}",
            corpus=record.name,
            path=record.path,
        )
    return record.path.resolve(), record
