"""Release identity shared by the standalone build, verification and promotion scripts."""

from __future__ import annotations

import re
from typing import Any

PREFIX = "chatty-suite-"
NUMBER = r"(?:0|[1-9][0-9]*)"


def suite_version(tag: str) -> str:
    """Return a display version for a historical tag or a stable SemVer tag."""
    if re.fullmatch(r"laptop-[0-9]{4}\.[0-9]{1,2}\.[0-9]+", tag):
        return tag.removeprefix("laptop-")
    if re.fullmatch(rf"{PREFIX}{NUMBER}\.{NUMBER}\.{NUMBER}", tag):
        return tag.removeprefix(PREFIX)
    raise ValueError(f"Invalid Chatty Suite tag: {tag}")


def check_manifest_version(manifest: dict[str, Any], tag: str) -> None:
    version = suite_version(tag)
    if manifest.get("tag") != tag or (
        tag.startswith(PREFIX) and manifest.get("version") != version
    ):
        raise ValueError(f"Manifest version mismatch for {tag}")
