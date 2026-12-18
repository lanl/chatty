"""Check installed package names independently from import and command names."""

import tomllib
from importlib.metadata import distribution
from pathlib import Path

import chatty

ROOT = Path(__file__).resolve().parents[1]


def test_chatty_distribution() -> None:
    package = distribution("chatty-cli")
    assert package.version == chatty.__version__
    scripts = package.entry_points.select(group="console_scripts")
    assert scripts["chatty"].value == "chatty.cli:app"
    assert all("@" not in dep for dep in package.requires or [])


def test_suite_pins_the_development_components() -> None:
    with (ROOT / "uv.lock").open("rb") as stream:
        versions = {p["name"]: p["version"] for p in tomllib.load(stream)["package"]}
    with (ROOT / "packages/chatty-suite/pyproject.toml").open("rb") as stream:
        suite = tomllib.load(stream)["project"]
    assert suite["name"] == "chatty-suite"
    assert sorted(suite["dependencies"]) == [
        f"chatty-cli[index,mcp]=={versions['chatty-cli']}",
        f"chatty-litkit=={versions['chatty-litkit']}",
        f"chatty-text-fetch[docling,ocr-macos]=={versions['chatty-text-fetch']}",
    ]
