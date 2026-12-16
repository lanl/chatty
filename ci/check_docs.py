"""Check published installer commands and copyable documentation examples."""

import re
from html import unescape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "build/site"


def check_examples() -> None:
    problems = []
    for page in SITE.rglob("index.html"):
        html = page.read_text(encoding="utf-8")
        for block in re.findall(r"<pre\b[^>]*>(.*?)</pre>", html, re.S):
            code = unescape(re.sub(r"<[^>]*>", "", block))
            if "chatty corpus delete" in code:
                problems.append(f"{page}: keep collection deletion out of copyable blocks")
            if re.search(
                r"(?im)^\s*(?:echo\b.*api-key|(?:export |\$env:)(?:OPENAI|CHATTY)_API_KEY\s*=)",
                code,
            ):
                problems.append(f"{page}: keep API keys out of shell history")
    assert not problems, "\n".join(problems)


def main() -> None:
    check_examples()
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
