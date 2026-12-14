"""Run the JSON CLI with a pausable local converter and no model dependencies."""

import os
import sqlite3
import sys
import tarfile
import time
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from chatty.cli import app
from chatty.rag import indexing


def convert(source: Path, archive: Path, *_args: object) -> None:
    gate = Path(os.environ["IMPORT_GATE"])
    if os.environ.get("IMPORT_FAIL"):
        # A diagnostic mentioning a marker is not a progress event.
        raise RuntimeError("synthetic import failed for [chatty-import:INDEX].txt")
    deadline = time.monotonic() + 15
    while not gate.exists():
        if time.monotonic() > deadline:
            raise RuntimeError("timed out waiting for the client")
        time.sleep(0.02)
    with tarfile.open(archive, "w") as output:
        output.add(source / "manual.txt", arcname="manual.txt.xml")


def build(_command: list[str], env: dict[str, str], _report: object) -> None:
    root = Path(env["LITKIT_WORKSPACE"])
    for name in ("papers.faiss", "chunks.faiss"):
        (root / "indices" / name).touch()
    with closing(sqlite3.connect(root / "sqlite/litkit.sqlite3")) as db:
        db.executescript("""
            CREATE TABLE papers(id INTEGER, in_index INTEGER);
            CREATE TABLE chunks(id INTEGER, paper_id INTEGER, ord INTEGER, text TEXT, in_index INTEGER);
            INSERT INTO papers VALUES (1, 1);
            INSERT INTO chunks VALUES (1, 1, 0, 'Gauge', 1);
        """)


if __name__ == "__main__":
    config = SimpleNamespace(load_config=lambda: {}, get_pdf_backend=lambda **_: "fast")
    with (
        patch.dict(sys.modules, {"text_fetch.config": config}),
        patch.object(indexing, "_command", side_effect=str),
        patch.object(indexing, "prepare_models", return_value=[]),
        patch.object(indexing, "_import_local", convert),
        patch.object(indexing, "_build", build),
        patch("chatty.corpora.registry._models_ready", return_value=True),
    ):
        app()
