"""Named corpora registry package (ADR 0006)."""

from chatty.corpora.registry import (
    CORPUS_MANIFEST_FILE,
    CORPUS_SCHEMA_VERSION,
    CORPUS_SUBDIRS,
    REGISTRY_FILE,
    CorpusAlreadyExistsError,
    CorpusCorruptError,
    CorpusError,
    CorpusNotFoundError,
    CorpusReadOnlyError,
    CorpusRecord,
    CorpusRegistry,
    CorpusStatus,
    InvalidCorpusNameError,
    open_readonly_db,
    resolve_workspace,
    validate_corpus_name,
)

__all__ = [
    "CORPUS_MANIFEST_FILE",
    "CORPUS_SCHEMA_VERSION",
    "CORPUS_SUBDIRS",
    "REGISTRY_FILE",
    "CorpusAlreadyExistsError",
    "CorpusCorruptError",
    "CorpusError",
    "CorpusNotFoundError",
    "CorpusReadOnlyError",
    "CorpusRecord",
    "CorpusRegistry",
    "CorpusStatus",
    "InvalidCorpusNameError",
    "open_readonly_db",
    "resolve_workspace",
    "validate_corpus_name",
]
