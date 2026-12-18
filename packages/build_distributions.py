"""Build the four candidates without resolving their runtime dependencies."""

import re
import subprocess
import sys
import tomllib
from email.parser import BytesParser
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def build(source: Path, dist: Path) -> None:
    subprocess.run(["uv", "build", "--no-sources", "--out-dir", dist], cwd=source, check=True)


def build_all(dist: Path) -> None:
    dist.mkdir(parents=True, exist_ok=True)
    if any(dist.iterdir()):
        raise ValueError("Choose an empty output directory")
    with (ROOT / "pyproject.toml").open("rb") as stream:
        sources = tomllib.load(stream)["tool"]["uv"]["sources"]
    for repo in ("text-fetch", "litkit"):
        source = sources[f"chatty-{repo}"]
        url = f"https://github.com/lanl/{repo}.git"
        revision = source["rev"]
        if source["git"] != url or not re.fullmatch("[0-9a-f]{40}", revision):
            raise ValueError(f"Expected a full source pin for {repo}")
        with TemporaryDirectory() as tmp:
            checkout = Path(tmp)
            subprocess.run(["git", "init", "-q"], cwd=checkout, check=True)
            subprocess.run(["git", "fetch", "--depth=1", url, revision], cwd=checkout, check=True)
            subprocess.run(["git", "checkout", "--detach", revision], cwd=checkout, check=True)
            build(checkout, dist)
    build(ROOT, dist)
    build(ROOT / "packages/chatty-suite", dist)
    wheels = sorted(dist.glob("*.whl"))
    archives = sorted(dist.glob("*.tar.gz"))
    assert len(wheels) == len(archives) == 4
    for wheel in wheels:
        with ZipFile(wheel) as archive:
            (metadata,) = (p for p in archive.namelist() if p.endswith(".dist-info/METADATA"))
            message = BytesParser().parsebytes(archive.read(metadata))
            assert all("@" not in dep for dep in message.get_all("Requires-Dist", [])), wheel
            assert any(p.endswith("/LICENSE") for p in archive.namelist()), wheel
    subprocess.run(["uvx", "twine", "check", "--strict", *wheels, *archives], check=True)


if __name__ == "__main__":
    build_all(Path(sys.argv[1]).resolve())
