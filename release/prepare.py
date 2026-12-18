"""Build the suite wheels, resolve each native environment, and assemble release assets."""

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import zipfile
from email.parser import BytesParser
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import unquote, urlsplit

from suite_version import PREFIX, check_manifest_version, suite_version

HERE = Path(__file__).resolve().parent
SOURCES = json.loads((HERE / "sources.json").read_text())
PYTHON = (HERE / ".python-version").read_text().strip()
BASE = f"https://github.com/lanl/chatty/releases/download/{SOURCES['tag']}"
PLATFORMS = {
    ("Darwin", "arm64"): "macos-arm64",
    ("Windows", "AMD64"): "windows-x64",
    ("Linux", "x86_64"): "linux-x86_64",
    ("Linux", "aarch64"): "linux-arm64",
}
# Requirements for installing the suite into an existing CPython 3.14 on Linux, such
# as a container image's system Python. The installers keep their private PYTHON.
# Resolve with the patch release Ubuntu 26.04 ships; the locks install on any 3.14.
SYSTEM_PYTHON = "3.14.4"
SYSTEM_SUFFIX = "-cp314"
SYSTEM_TARGETS = ("linux-x86_64", "linux-arm64")
# PyPI's Linux torch pulls in CUDA. Use the publisher's pinned CPU wheels.
TORCH_CPU = {
    "linux-x86_64": (
        "https://download-r2.pytorch.org/whl/cpu/torch-2.6.0%2Bcpu-cp312-cp312-linux_x86_64.whl",
        "59e78aa0c690f70734e42670036d6b541930b8eabbaa18d94e090abf14cc4d91",
    ),
    "linux-arm64": (
        "https://download-r2.pytorch.org/whl/cpu/torch-2.6.0%2Bcpu-cp312-cp312-manylinux_2_28_aarch64.whl",
        "318290e8924353c61b125cdc8768d15208704e279e7757c113b9620740deca98",
    ),
    "linux-x86_64-cp314": (
        "https://download-r2.pytorch.org/whl/cpu/torch-2.15.0%2Bcpu-cp314-cp314-manylinux_2_28_x86_64.whl",
        "f089c94912c955269a20e5fee6b6a371209b610849c9ece26e908a748d87a723",
    ),
    "linux-arm64-cp314": (
        "https://download-r2.pytorch.org/whl/cpu/torch-2.15.0%2Bcpu-cp314-cp314-manylinux_2_28_aarch64.whl",
        "01bdc7d291e3f6b5c03cf72d8a1718a5012d9fad5f380e67b563b0a76592055a",
    ),
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")


def distribution_name(project: str) -> str:
    """The GitHub repositories and the original suite wheels share names."""
    return str(SOURCES["projects"][project].get("distribution", project))


def wheel_path(directory: Path, project: str) -> Path:
    version = SOURCES["projects"][project]["version"]
    return directory / f"{distribution_name(project).replace('-', '_')}-{version}-py3-none-any.whl"


def build(out: Path) -> None:
    for project, source in SOURCES["projects"].items():
        with TemporaryDirectory() as tmp:
            checkout = Path(tmp) / "source"
            built = Path(tmp) / "wheels"
            repo = f"https://github.com/lanl/{project}.git"
            subprocess.run(["git", "init", "-q", str(checkout)], check=True)
            subprocess.run(
                ["git", "fetch", "--depth=1", repo, source["revision"]], cwd=checkout, check=True
            )
            subprocess.run(
                ["git", "-c", "core.autocrlf=false", "checkout", "--detach", "FETCH_HEAD"],
                cwd=checkout,
                check=True,
            )
            revision = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=checkout, text=True
            ).strip()
            if revision != source["revision"]:
                raise ValueError(f"Unexpected {project} revision {revision}")
            epoch = subprocess.check_output(
                ["git", "show", "-s", "--format=%ct"], cwd=checkout, text=True
            ).strip()
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "wheel",
                    "--no-build-isolation",
                    "--no-deps",
                    "--no-index",
                    "-w",
                    str(built),
                    ".",
                ],
                cwd=checkout,
                env={**os.environ, "SOURCE_DATE_EPOCH": epoch, "PYTHONHASHSEED": "0", "TZ": "UTC"},
                check=True,
            )
            wheel = wheel_path(built, project)
            if list(built.glob("*.whl")) != [wheel]:
                raise ValueError(f"{project}@{revision} did not produce {wheel.name}")
            destination = out / wheel.name
            shutil.copyfile(wheel, destination)
            print(project, revision, digest(destination), flush=True)


def reproduce(out: Path) -> None:
    manifest_path = out / "manifest.json"
    if digest(manifest_path) != (HERE / "manifest.sha256").read_text().split()[0]:
        raise ValueError("Downloaded manifest differs from the reviewed digest")
    manifest = json.loads(manifest_path.read_bytes())
    check_manifest_version(manifest, SOURCES["tag"])
    build(out)
    for name, source in SOURCES["projects"].items():
        published = manifest["projects"][name]
        if (
            source["revision"] != published["revision"]
            or digest(wheel_path(out, name)) != published["sha256"]
        ):
            raise ValueError(f"Rebuild differs from published {name} wheel")


def wheel_extras(wheel: Path) -> set[str]:
    with zipfile.ZipFile(wheel) as archive:
        (metadata,) = (name for name in archive.namelist() if name.endswith(".dist-info/METADATA"))
        return set(BytesParser().parsebytes(archive.read(metadata)).get_all("Provides-Extra", []))


def suite_roots(out: Path) -> list[str]:
    # Resolve all three local wheels directly. The original indexing extra contains
    # Git requirements that must never replace the suite's verified wheels.
    offered = wheel_extras(wheel_path(out, "chatty"))
    extras = {"chatty": "[rag,mcp]" if "mcp" in offered else "[rag]"}
    if "index" in offered:
        if not {"docling", "ocr-macos"}.issubset(wheel_extras(wheel_path(out, "text-fetch"))):
            raise ValueError("Select a text-fetch revision with Docling and OCR support.")
        extras["text-fetch"] = "[docling,ocr-macos]"
    return [
        f"{distribution_name(project)}{extras.get(project, '')} @ {wheel_path(out, project).as_uri()}"
        for project in SOURCES["projects"]
    ]


def lock_name() -> str:
    """Name this interpreter's resolution: the installer target, or a system-Python lock."""
    target = PLATFORMS[platform.system(), platform.machine()]
    if platform.python_version() == PYTHON:
        return target
    if platform.python_version() == SYSTEM_PYTHON and target in SYSTEM_TARGETS:
        return target + SYSTEM_SUFFIX
    raise ValueError(f"No release lock for Python {platform.python_version()} on {target}")


def resolve(out: Path) -> None:
    target = lock_name()
    repositories = {distribution_name(repo): repo for repo in SOURCES["projects"]}
    roots = suite_roots(out)
    if target in TORCH_CPU:
        url, sha = TORCH_CPU[target]
        roots.append(f"torch @ {url}#sha256={sha}")
    with TemporaryDirectory() as tmp:
        report = Path(tmp) / "report.json"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "--isolated",
                "install",
                "--dry-run",
                "--ignore-installed",
                "--only-binary=:all:",
                "--index-url",
                "https://pypi.org/simple",
                "-c",
                str(HERE / "constraints.txt"),
                "--report",
                str(report),
                *roots,
            ],
            check=True,
        )
        installs = json.loads(report.read_text(encoding="utf-8"))["install"]
    packages = {}
    for item in installs:
        metadata, download = item["metadata"], item["download_info"]
        name = re.sub(r"[-_.]+", "-", metadata["name"]).lower()
        url = download["url"]
        sha = download["archive_info"]["hashes"]["sha256"]
        if name in repositories:
            repo = repositories[name]
            wheel = wheel_path(out, repo)
            if (
                url != wheel.as_uri()
                or sha != digest(wheel)
                or metadata["version"] != SOURCES["projects"][repo]["version"]
            ):
                raise ValueError(f"Unexpected release wheel for {name}")
            url = f"{BASE}/{wheel.name}"
        elif name == "torch" and target in TORCH_CPU:
            if (url, sha) != TORCH_CPU[target]:
                raise ValueError(f"Unexpected {target} CPU torch wheel")
        elif urlsplit(url).hostname != "files.pythonhosted.org" or not unquote(
            urlsplit(url).path
        ).endswith(".whl"):
            raise ValueError(f"Expected a PyPI wheel for {name}, got {url}")
        packages[name] = {"version": metadata["version"], "url": url, "sha256": sha}
    write_json(out / f"{target}.json", dict(sorted(packages.items())))


def write_lock(out: Path, name: str, projects: dict[str, dict[str, str]]) -> dict[str, object]:
    packages = json.loads((out / f"{name}.json").read_text())
    for project, source in projects.items():
        resolved = packages[source.get("distribution", project)]
        if any(source[key] != resolved[key] for key in ("url", "sha256", "version")):
            raise ValueError(f"{name} resolved a different {project} wheel")
    lock = out / f"{name}.txt"
    if SOURCES["tag"].startswith(PREFIX) and "mcp" not in packages:
        raise ValueError(f"{name} is missing MCP")
    chatty = distribution_name("chatty")
    chatty_extras = "[rag,mcp]" if "mcp" in packages else "[rag]"
    lock.write_text(
        "".join(
            f"{package}{chatty_extras if package == chatty else ''} @ {row['url']} --hash=sha256:{row['sha256']}\n"
            for package, row in sorted(packages.items())
        ),
        encoding="utf-8",
        newline="\n",
    )
    return {
        "requirements": {"url": f"{BASE}/{lock.name}", "sha256": digest(lock)},
        "packages": packages,
    }


def assemble(out: Path) -> None:
    version = suite_version(SOURCES["tag"])
    manifest: dict[str, Any] = {
        "tag": SOURCES["tag"],
        "python": PYTHON,
        "projects": {},
        "platforms": {},
    }
    if SOURCES["tag"].startswith(PREFIX):
        manifest["version"] = version
    for name, source in SOURCES["projects"].items():
        wheel = wheel_path(out, name)
        manifest["projects"][name] = {
            **source,
            "repository": f"https://github.com/lanl/{name}",
            "url": f"{BASE}/{wheel.name}",
            "sha256": digest(wheel),
        }
    for target in PLATFORMS.values():
        manifest["platforms"][target] = write_lock(out, target, manifest["projects"])
    manifest["system_python"] = {
        "python": SYSTEM_PYTHON,
        "platforms": {
            target: write_lock(out, target + SYSTEM_SUFFIX, manifest["projects"])
            for target in SYSTEM_TARGETS
        },
    }
    write_json(out / "manifest.json", manifest)


if __name__ == "__main__":
    commands = {"build": build, "resolve": resolve, "assemble": assemble, "reproduce": reproduce}
    if len(sys.argv) != 3 or sys.argv[1] not in commands:
        sys.exit("Usage: prepare.py {build|resolve|assemble|reproduce} ASSET_DIRECTORY")
    pythons = (PYTHON, SYSTEM_PYTHON) if sys.argv[1] == "resolve" else (PYTHON,)
    if platform.python_version() not in pythons:
        sys.exit(f"Use Python {' or '.join(pythons)}")
    output = Path(sys.argv[2]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    commands[sys.argv[1]](output)
