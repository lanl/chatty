"""Stage the reviewed first PyPI releases and check public file hashes."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen
from zipfile import ZipFile

# Python distributions run 50342630772, reviewed in #261. Pin the entire
# archive before opening it. A new build needs a new review and digest.
ARCHIVE_SHA256 = "b3c39de2fe45ed8ee41a11a9548f20710f1d4d84f9582570be57aae8b68acbe5"
LIBRARIES = ("chatty-text-fetch", "chatty-litkit")
APP = "chatty-cli"
SUITE = "chatty-suite"
COMPONENTS = (*LIBRARIES, APP)
VERSIONS = {"chatty-text-fetch": "0.6.0", "chatty-litkit": "0.6.0", APP: "0.10.0", SUITE: "1.0.0"}


def candidates(archive: Path) -> dict[str, dict[str, bytes]]:
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Candidate archive differs from the reviewed SHA-256")
        with ZipFile(stream) as bundle:
            result = {}
            for name, version in VERSIONS.items():
                stem = f"{name.replace('-', '_')}-{version}"
                files = (f"{stem}-py3-none-any.whl", f"{stem}.tar.gz")
                result[name] = {file: bundle.read(file) for file in files}
            return result


def published(name: str) -> dict[str, str]:
    """Fail closed on an unrelated project or a yanked first release."""
    try:
        with urlopen(f"https://pypi.org/pypi/{name}/json", timeout=30) as response:
            releases = json.load(response)["releases"]
    except HTTPError as error:
        if error.code == 404:
            return {}
        raise
    if set(releases) != {VERSIONS[name]} or not releases[VERSIONS[name]]:
        raise ValueError(f"Unexpected releases on PyPI for {name}")
    files = releases[VERSIONS[name]]
    if any(row["yanked"] for row in files):
        raise ValueError(f"Yanked release on PyPI for {name}")
    return {row["filename"]: row["digests"]["sha256"] for row in files}


def missing(name: str, files: dict[str, bytes]) -> set[str]:
    existing = published(name)
    for file, digest in existing.items():
        if file not in files or hashlib.sha256(files[file]).hexdigest() != digest:
            raise ValueError(f"Unexpected file or digest on PyPI for {name}: {file}")
    return files.keys() - existing.keys()


def stage(target: str, packages: dict[str, dict[str, bytes]], dest: Path) -> list[str]:
    """Only stage missing files. The suite requires all six component files."""
    if target not in ("rehearse", "components", "suite"):
        raise ValueError("Unknown publication target")
    ready = []
    for name in (*COMPONENTS, SUITE):
        if target == "components" and name == SUITE:
            continue
        files = packages[name]
        pending = missing(name, files)
        if target == "suite" and name != SUITE:
            if pending:
                raise ValueError(f"Publish and verify {name} before the suite")
            continue
        if target == "rehearse":
            pending = set(files)
        if pending:
            ready.append(name)
            directory = dest / name
            directory.mkdir(parents=True)
            for file in sorted(pending):
                (directory / file).write_bytes(files[file])
    return ready


def verify(target: str, packages: dict[str, dict[str, bytes]]) -> None:
    names = COMPONENTS if target == "components" else (*COMPONENTS, SUITE)
    for attempt in range(12):
        pending = [name for name in names if missing(name, packages[name])]
        if not pending:
            print("Verified PyPI files for", *names)
            return
        if attempt < 11:
            time.sleep(10)
    raise ValueError(f"Missing PyPI files for {pending}")


def main(command: str, target: str) -> None:
    packages = candidates(Path("candidates.zip"))
    if command == "verify":
        verify(target, packages)
        return
    if command != "stage":
        raise ValueError("Unknown command")
    dest = Path("staged")
    ready = stage(target, packages, dest)
    uploads = [] if target == "rehearse" else ready
    libraries = [name for name in LIBRARIES if name in uploads]
    last = SUITE if target == "suite" else APP
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        print(f"libraries={json.dumps(libraries)}", file=output)
        print(f"last={last if last in uploads else ''}", file=output)
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as summary:
        print(f"## PyPI {target}\n", file=summary)
        if not ready:
            print("All requested files already match PyPI.", file=summary)
        for path in sorted(dest.glob("*/*")):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            print(f"- `{path.name}` · SHA-256 `{digest}`", file=summary)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
