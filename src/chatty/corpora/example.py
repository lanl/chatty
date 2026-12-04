"""Install the packaged Los Alamos history example without network or models."""

from __future__ import annotations

import json
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any
from zipfile import ZipFile

from chatty.rag.indexing import HISTORY_EXAMPLE, _file_digest, _source_key

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / HISTORY_EXAMPLE.name
INDEX_FILES = ("sqlite/litkit.sqlite3", "indices/papers.faiss", "indices/chunks.faiss")
ARCHIVE_PATH = Path("tars/chatty/batch-00000000/documents.tar")


def relocate_example_database(db_path: Path, old_tar: str, new_tar: str) -> None:
    """LitKit records the originating tar URI for every article and local document."""
    with closing(sqlite3.connect(db_path)) as db, db:
        for table, column in (("files", "path"), ("papers", "doc_id")):
            db.execute(
                f"UPDATE {table} SET {column}=replace({column}, ?, ?) WHERE instr({column}, ?) = 1",
                (old_tar, new_tar, old_tar),
            )


def install_example_corpus(staging: Path, destination: Path) -> dict[str, Any]:
    documents = json.loads((EXAMPLE / "manifest.json").read_text(encoding="utf-8"))
    sources = {}
    for document in documents:
        name = document["file"]
        copied = staging / "sources" / name
        shutil.copyfile(EXAMPLE / name, copied)
        # Both 'corpus index' and 'index --example' address this same indexed PDF.
        digest = _file_digest(copied)
        for folder in (Path("sources"), HISTORY_EXAMPLE):
            sources[_source_key(destination / folder / name)] = digest
    archive = staging / ARCHIVE_PATH
    archive.parent.mkdir(parents=True)
    (archive.parent / "sources.json").write_text(json.dumps(sources), encoding="utf-8")
    with ZipFile(EXAMPLE / "index.zip") as seed:
        with seed.open("documents.tar") as source, archive.open("xb") as target:
            shutil.copyfileobj(source, target)
        for name in INDEX_FILES:
            with seed.open(name) as source, (staging / name).open("xb") as target:
                shutil.copyfileobj(source, target)
    relocate_example_database(
        staging / INDEX_FILES[0], "tar://example!/", f"tar://{destination / ARCHIVE_PATH}!/"
    )
    return {"example": "los-alamos-history", "documents": documents}
