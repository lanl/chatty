"""Install the packaged four-document retrieval example without network or models."""

from __future__ import annotations

import json
import shutil
import sqlite3
import tarfile
from contextlib import closing
from pathlib import Path
from typing import Any
from zipfile import ZipFile

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "research"
INDEX_FILES = ("sqlite/litkit.sqlite3", "indices/papers.faiss", "indices/chunks.faiss")
ARCHIVE_PATH = Path("tars/chatty/batch-00000000/documents.tar")


def write_example_archive(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w") as archive:
        for article in sorted(EXAMPLE.glob("*.xml")):
            member = tarfile.TarInfo(article.name)
            member.size = article.stat().st_size
            with article.open("rb") as stream:
                archive.addfile(member, stream)


def relocate_example_database(db_path: Path, old_tar: str, new_tar: str) -> None:
    """LitKit records the originating tar URI for every article and local document."""
    with closing(sqlite3.connect(db_path)) as db, db:
        for table, column in (("files", "path"), ("papers", "doc_id")):
            db.execute(
                f"UPDATE {table} SET {column}=replace({column}, ?, ?) "
                f"WHERE instr({column}, ?) = 1",
                (old_tar, new_tar, old_tar),
            )


def install_example_corpus(staging: Path, destination: Path) -> dict[str, Any]:
    documents = json.loads((EXAMPLE / "manifest.json").read_text(encoding="utf-8"))
    for document in documents:
        name = document["file"]
        shutil.copyfile(EXAMPLE / name, staging / "sources" / name)
    archive = staging / ARCHIVE_PATH
    write_example_archive(archive)
    (archive.parent / "sources.json").write_text("{}\n", encoding="utf-8")
    with ZipFile(EXAMPLE / "index.zip") as seed:
        for name in INDEX_FILES:
            with seed.open(name) as source, (staging / name).open("xb") as target:
                shutil.copyfileobj(source, target)
    relocate_example_database(
        staging / INDEX_FILES[0], "tar://example!/", f"tar://{destination / ARCHIVE_PATH}!/"
    )
    return {"example": "research-practices", "documents": documents}
