"""Rebuild the packaged SQLite and flat FAISS example with the locked index extra and cached models."""

import json
import os
import shutil
import sqlite3
import subprocess
import sysconfig
import tarfile
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from chatty.corpora.example import (
    ARCHIVE_PATH,
    EXAMPLE,
    INDEX_FILES,
    relocate_example_database,
)
from chatty.rag.indexing import import_history_example


def main() -> None:
    scripts = Path(sysconfig.get_path("scripts"))
    suffix = ".exe" if os.name == "nt" else ""
    litkit = scripts / f"litkit{suffix}"
    documents = json.loads((EXAMPLE / "manifest.json").read_text(encoding="utf-8"))
    with TemporaryDirectory() as tmp:
        workspace = Path(tmp).resolve()
        archive = workspace / ARCHIVE_PATH
        archive.parent.mkdir(parents=True)
        env = {
            **os.environ,
            "LITKIT_WORKSPACE": str(workspace),
            "HF_HUB_OFFLINE": "1",
            "LITKIT_INCLUDE_TABLES": "1",
            "LITKIT_FORCE_DEVICE": "cpu",
        }
        staged = workspace / "documents"
        staged.mkdir()
        for doc in documents:
            shutil.copyfile(EXAMPLE / doc["file"], staged / doc["file"])
        converted = workspace / "converted.tar"
        import_history_example(
            staged,
            converted,
            str(scripts / f"text-fetch{suffix}"),
            ["--pdf-backend", "fast", "--ocr-engine", "tesseract"],
            env,
            print,
        )
        # LitKit records member mtimes in SQLite. Give the shipped JATS stable
        # headers and member order before indexing it.
        with tarfile.open(converted, "r:") as source, tarfile.open(archive, "w:") as target:
            for name in sorted(source.getnames()):
                member = source.getmember(name)
                text = source.extractfile(member)
                assert text is not None
                header = tarfile.TarInfo(name)
                header.size = member.size
                with text:
                    target.addfile(header, text)
        subprocess.run(
            [
                litkit,
                "--build-only",
                "--faiss-writer",
                "--strict-ingest",
                "--tar-dir",
                str(archive.parent),
                "--papers-index",
                "flat",
                "--chunks-index",
                "flat",
                "--embed-devices",
                "cpu",
                "--chunk-embed-bs",
                "8",
                "--parse-workers",
                "1",
            ],
            env=env,
            check=True,
        )
        database = workspace / INDEX_FILES[0]
        relocate_example_database(database, f"tar://{archive}!/", "tar://example!/")
        with closing(sqlite3.connect(database)) as db:
            indexed = {
                row[0] for row in db.execute("SELECT source_path FROM papers WHERE in_index=1")
            }
            assert indexed == {doc["file"] for doc in documents}, indexed
            db.execute("VACUUM")
        with ZipFile(EXAMPLE / "index.zip", "w") as seed:
            seed.writestr(
                ZipInfo("documents.tar"), archive.read_bytes(), compress_type=ZIP_DEFLATED
            )
            for name in INDEX_FILES:
                seed.writestr(
                    ZipInfo(name), (workspace / name).read_bytes(), compress_type=ZIP_DEFLATED
                )


if __name__ == "__main__":
    main()
