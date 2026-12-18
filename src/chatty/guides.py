"""Read the guide and recipe files installed with this Chatty wheel."""

from importlib.metadata import distribution
from importlib.resources.abc import Traversable
from typing import cast

from chatty import __version__


def installed_guides(*, recipes: bool = False, research: bool = False) -> dict[str, bytes]:
    # Hatch copies these resources to site-packages even for editable installs.
    location = "chatty/recipes" if recipes else "chatty/agent_skill"
    folder = cast(Traversable, distribution("chatty-cli").locate_file(location))
    guide = (folder / "SKILL.md").read_bytes().replace(b"\r\n", b"\n")
    if research:
        guide = guide.split(b"## Local document examples", 1)[0].rstrip() + b"\n"
    # Leave the skill front matter first for clients that parse it.
    heading, separator, body = guide.partition(b"\n---\n")
    version = f"\nGuide for Chatty {__version__}. Check your installation with `chatty --version`.\n".encode()
    files = {"SKILL.md": heading + separator + version + body}
    if recipes:
        for entry in folder.iterdir():
            if entry.name.endswith(".md") and entry.name not in {"SKILL.md", "TEMPLATE.md"}:
                files[entry.name] = entry.read_bytes()
    return files
