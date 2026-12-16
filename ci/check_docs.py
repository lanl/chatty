"""Check that the site renders the same commands as the verified release instructions."""

import re
from html import unescape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "build/site"


def main() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for marker, page in (("install", "install"), ("system-python", "deployment")):
        commands = re.findall(rf"<!-- {marker}-[\w -]+ -->\n```\w+\n(.*?)\n```", readme, re.S)
        assert commands, f"No {marker} commands in README"
        html = (SITE / page / "index.html").read_text(encoding="utf-8")
        # Syntax highlighting splits PowerShell URLs across multiple spans.
        rendered = unescape(re.sub(r"<[^>]*>", "", html))
        for command in commands:
            assert command in rendered, f"Missing or altered command on {page}: {command}"


if __name__ == "__main__":
    main()
