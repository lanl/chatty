"""Install standalone wheels and the suite against verified CPU dependencies."""

import hashlib
import json
import os
import platform
import subprocess
import sys
import tomllib
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "release"
PLATFORMS = {
    ("Darwin", "arm64"): "macos-arm64",
    ("Windows", "AMD64"): "windows-x64",
    ("Linux", "x86_64"): "linux-x86_64",
    ("Linux", "aarch64"): "linux-arm64",
}
COMMANDS = {"chatty-cli": "chatty", "chatty-text-fetch": "text-fetch", "chatty-litkit": "litkit"}


def check_install(dist: Path, manifest: Path) -> None:
    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != (RELEASE / "manifest.sha256").read_text().split()[0]:
        raise ValueError("Unrecognized GitHub release manifest")
    release = json.loads(raw)
    target = PLATFORMS[platform.system(), platform.machine()]
    assert platform.python_version() == release["python"]
    packages = release["platforms"][target]["packages"]
    # Offer only third-party wheels from the manifest. pip must discover all
    # first-party dependencies and extras from the candidate wheels themselves.
    projects = {p.get("distribution", name) for name, p in release["projects"].items()}
    links = [
        f'<a href="{escape(row["url"])}#sha256={row["sha256"]}">{name}</a>'
        for name, row in packages.items()
        if name not in projects
    ]
    with (ROOT / "packages/chatty-suite/pyproject.toml").open("rb") as stream:
        suite = tomllib.load(stream)["project"]
    versions = {"chatty-suite": suite["version"]}
    for dependency in suite["dependencies"]:
        requirement, version = dependency.split("==")
        versions[requirement.split("[")[0]] = version
    wheels = {
        name: dist / f"{name.replace('-', '_')}-{v}-py3-none-any.whl"
        for name, v in versions.items()
    }
    assert set(dist.glob("*.whl")) == set(wheels.values())
    with ZipFile(wheels["chatty-suite"]) as archive:
        assert all(".dist-info/" in path for path in archive.namelist())

    for name in [*COMMANDS, "chatty-suite"]:
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            listing = work / "wheels.html"
            listing.write_text("\n".join(links), encoding="utf-8")
            subprocess.run([sys.executable, "-I", "-m", "venv", "env"], cwd=work, check=True)
            scripts = work / "env" / ("Scripts" if os.name == "nt" else "bin")
            python = scripts / ("python.exe" if os.name == "nt" else "python")
            pip = [str(python), "-I", "-m", "pip", "--isolated", "--disable-pip-version-check"]
            print(f"Installing {name} on {target}", flush=True)
            subprocess.run(
                [
                    *pip,
                    "install",
                    "--no-index",
                    "--only-binary=:all:",
                    "--find-links",
                    str(dist),
                    "--find-links",
                    listing.as_uri(),
                    f"{name}=={versions[name]}",
                ],
                cwd=work,
                check=True,
            )
            subprocess.run([*pip, "check"], cwd=work, check=True)
            env = {
                **os.environ,
                "HOME": tmp,
                "USERPROFILE": tmp,
                "HF_HUB_OFFLINE": "1",
                "CHATTY_CONFIG": str(work / "config.toml"),
                "CHATTY_CORPORA_DIR": str(work / "corpora"),
                "PATH": str(scripts) + os.pathsep + os.environ["PATH"],
            }
            Path(env["CHATTY_CONFIG"]).touch()
            for project, command in COMMANDS.items():
                exe = scripts / (command + (".exe" if os.name == "nt" else ""))
                if name not in (project, "chatty-suite"):
                    assert not exe.exists()
                    continue
                output = subprocess.check_output([exe, "--version"], cwd=work, env=env, text=True)
                assert output.split()[-1] == versions[project], output
                if command == "chatty":
                    guide = subprocess.check_output([exe, "skill"], cwd=work, env=env)
                    assert b"Guide for Chatty" in guide
            if name == "chatty-suite":
                subprocess.run(
                    [python, "-I", RELEASE / "probe.py", "--venv"], cwd=work, env=env, check=True
                )


if __name__ == "__main__":
    check_install(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
