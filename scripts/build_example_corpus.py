"""Rebuild the packaged SQLite and flat FAISS example with the locked index extra and cached models."""

import os
import sqlite3
import subprocess
import sysconfig
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from chatty.corpora.example import (
    ARCHIVE_PATH,
    EXAMPLE,
    INDEX_FILES,
    relocate_example_database,
    write_example_archive,
)


def main() -> None:
    litkit = Path(sysconfig.get_path("scripts")) / ("litkit.exe" if os.name == "nt" else "litkit")
    with TemporaryDirectory() as tmp:
        workspace = Path(tmp).resolve()
        archive = workspace / ARCHIVE_PATH
        write_example_archive(archive)
        env = {
            **os.environ,
            "LITKIT_WORKSPACE": str(workspace),
            "HF_HUB_OFFLINE": "1",
            "LITKIT_INCLUDE_TABLES": "1",
            "LITKIT_FORCE_DEVICE": "cpu",
        }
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
                "--parse-workers",
                "1",
            ],
            env=env,
            check=True,
        )
        database = workspace / INDEX_FILES[0]
        relocate_example_database(database, f"tar://{archive}!/", "tar://example!/")
        with closing(sqlite3.connect(database)) as db:
            assert db.execute("SELECT count(*) FROM papers WHERE in_index=1").fetchone() == (4,)
            db.execute("VACUUM")
        with ZipFile(EXAMPLE / "index.zip", "w") as seed:
            for name in INDEX_FILES:
                seed.writestr(
                    ZipInfo(name), (workspace / name).read_bytes(), compress_type=ZIP_DEFLATED
                )


if __name__ == "__main__":
    main()
