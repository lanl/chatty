"""Build the suite-arm index entirely offline from the public pilot originals."""

from __future__ import annotations

import argparse
import io
import json
import shutil
import sqlite3
import tarfile
import tempfile
import time
from contextlib import closing
from pathlib import Path

from lab import MODEL_DIRS, docker, mount
from validate_pack import load_pack


def build(image: str, index: Path, models: Path) -> dict[str, float | int]:
    start = time.monotonic()
    _, sources, _keys = load_pack()
    index.mkdir(parents=True, exist_ok=False)
    archives = index / "tars"
    archives.mkdir()
    with tempfile.TemporaryDirectory() as temp, tarfile.open(archives / "articles.tar", "w") as tar:
        documents = Path(temp)
        for row in sources.values():
            path = Path(row["path"])
            if path.suffix in (".xml", ".nxml"):
                data = path.read_bytes()
                member = tarfile.TarInfo(path.name)
                member.size = len(data)
                tar.addfile(member, io.BytesIO(data))
            else:
                shutil.copy(path, documents / path.name)
        docker(
            "run",
            "--rm",
            "--network",
            "none",
            *mount(documents, "/inputs"),
            "--mount",
            f"type=bind,src={archives.resolve()},dst=/archives",
            image,
            "text-fetch",
            "corpus",
            "import",
            "/inputs",
            "--out",
            "/archives/documents.tar",
            "--pdf-backend",
            "fast",
            "--ocr-engine",
            "off",
            timeout=600,
        )
    (archives / "archives.txt").write_text("articles.tar\ndocuments.tar\n")
    mounts = [a for name in MODEL_DIRS for a in mount(models / "hub" / name, "/models/hub/" + name)]
    docker(
        "run",
        "--rm",
        "--network",
        "none",
        *mounts,
        "--mount",
        f"type=bind,src={index.resolve()},dst=/index",
        "-e",
        "HF_HOME=/models",
        "-e",
        "HF_HUB_OFFLINE=1",
        "-e",
        "LITKIT_WORKSPACE=/index",
        "-e",
        "LITKIT_INCLUDE_TABLES=1",
        "-e",
        "LITKIT_FORCE_DEVICE=cpu",
        "-e",
        "OMP_NUM_THREADS=1",
        image,
        "litkit",
        "--build-only",
        "--faiss-writer",
        "--strict-ingest",
        "--embed-devices",
        "cpu",
        "--tar-dir",
        "/index/tars",
        "--tar-manifest",
        "/index/tars/archives.txt",
        "--papers-index",
        "flat",
        "--chunks-index",
        "flat",
        "--parse-workers",
        "1",
        timeout=1200,
    )
    with closing(
        sqlite3.connect(
            (index / "sqlite/litkit.sqlite3").resolve().as_uri() + "?mode=ro&immutable=1", uri=True
        )
    ) as conn:
        papers = conn.execute("SELECT count(*) FROM papers").fetchone()[0]
        chunks = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    if papers != len(sources) or not chunks:
        raise ValueError("Incomplete pilot index")
    return {"papers": papers, "chunks": chunks, "seconds": time.monotonic() - start}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.image, args.index, args.models)))
