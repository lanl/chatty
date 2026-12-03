"""Optional stdio tools for desktop clients. Each operation uses Chatty's JSON CLI."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
from contextlib import suppress
from importlib.metadata import distribution
from importlib.resources.abc import Traversable
from typing import Annotated, Any, Literal, cast

from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import Field, StrictBool

from chatty.corpora.registry import validate_corpus_name

Mode = Literal["exact", "hybrid", "semantic"]
Limit = Annotated[int, Field(ge=1, le=100)]
Budget = Annotated[int, Field(ge=1, le=64000)]


def _result(payload: dict[str, Any], *, failed: bool = False) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload))],
        structuredContent=payload,
        isError=failed,
    )


def _error(code: str, message: str) -> CallToolResult:
    return _result({"error": {"code": code, "message": message}}, failed=True)


async def _cli(args: list[str], timeout: int) -> CallToolResult:
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "chatty.cli",
        *args,
        stdin=subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        start_new_session=os.name != "nt",
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout)
    except (TimeoutError, asyncio.CancelledError) as exc:
        if process.returncode is None:
            if os.name == "nt":
                killer = await asyncio.create_subprocess_exec(
                    "taskkill",
                    "/T",
                    "/F",
                    "/PID",
                    str(process.pid),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                await killer.wait()
            else:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
            await process.wait()
        if isinstance(exc, asyncio.CancelledError):
            raise
        return _error("timeout", f"The command exceeded {timeout} seconds.")
    failed = process.returncode != 0
    try:
        data = json.loads(stderr if failed else stdout)
        if isinstance(data, dict):
            return _result(data, failed=failed)
    except (ValueError, UnicodeError):
        pass
    return _error(
        "command_failed", f"Chatty exited with status {process.returncode} without a JSON response."
    )


def serve(allowed: list[str], timeout: int, allow_writes: bool) -> None:
    names = {validate_corpus_name(name) for name in allowed}
    resource = distribution("chatty").locate_file("chatty/agent_skill/SKILL.md")
    guide = cast(Traversable, resource).read_text(encoding="utf-8")
    server = FastMCP("Chatty", instructions=guide)
    readonly = ToolAnnotations(readOnlyHint=True, openWorldHint=False)

    def permitted(corpus: str) -> bool:
        return not names or corpus in names

    async def run(
        corpus: str, cmd: list[str], options: list[str], *positional: str
    ) -> CallToolResult:
        if not permitted(corpus):
            return _error("corpus_not_allowed", "This corpus is outside the server's allow-list.")
        return await _cli([*cmd, "--json", *options, "--", *positional], timeout)

    async def list_corpora() -> CallToolResult:
        """List named corpora available to this client."""
        options = [arg for name in sorted(names) for arg in ("--only", name)]
        return await _cli(["corpus", "list", "--json", *options], timeout)

    async def corpus_status(corpus: str) -> CallToolResult:
        """Read the corpus paths, search readiness and index counts."""
        return await run(corpus, ["corpus", "status"], [], corpus)

    async def search_papers(
        corpus: str,
        query: str,
        mode: Mode = "hybrid",
        limit: Limit = 20,
        max_chars: Budget = 8000,
        year_from: int | None = None,
        year_to: int | None = None,
    ) -> CallToolResult:
        """Search titles and abstracts, optionally within a year range."""
        opts = [
            "--corpus",
            corpus,
            "--mode",
            mode,
            "--limit",
            str(limit),
            "--max-chars",
            str(max_chars),
        ]
        if year_from is not None:
            opts.extend(["--year-from", str(year_from)])
        if year_to is not None:
            opts.extend(["--year-to", str(year_to)])
        return await run(corpus, ["search", "papers"], opts, query)

    async def retrieve(
        corpus: str,
        query: str,
        mode: Mode = "hybrid",
        limit: Limit = 10,
        max_chars: Budget = 8000,
        section: str | None = None,
    ) -> CallToolResult:
        """Retrieve cited passages from the named corpus."""
        opts = [
            "--corpus",
            corpus,
            "--mode",
            mode,
            "--limit",
            str(limit),
            "--max-chars",
            str(max_chars),
        ]
        if section is not None:
            opts.extend(["--section", section])
        return await run(corpus, ["retrieve"], opts, query)

    async def context(
        corpus: str,
        handle: str,
        ordinal: int,
        window: Annotated[int, Field(ge=0, le=25)] = 2,
        max_chars: Budget = 8000,
    ) -> CallToolResult:
        """Read a passage and its neighbors by handle and chunk ordinal."""
        return await run(
            corpus,
            ["context"],
            ["--corpus", corpus, "--window", str(window), "--max-chars", str(max_chars)],
            handle,
            str(ordinal),
        )

    async def paper(
        corpus: str,
        handle: str,
        section: str | None = None,
        tables: bool = False,
        max_chars: Budget = 16000,
    ) -> CallToolResult:
        """Read a paper, its section headings and optionally its tables."""
        opts = ["--corpus", corpus, "--max-chars", str(max_chars)]
        if section is not None:
            opts.extend(["--section", section])
        if tables:
            opts.append("--tables")
        return await run(corpus, ["paper"], opts, handle)

    for tool in (list_corpora, corpus_status, search_papers, retrieve, context, paper):
        server.add_tool(tool, annotations=readonly)

    if allow_writes:

        async def create_corpus(
            corpus: str, description: str = "", yes: StrictBool = False
        ) -> CallToolResult:
            """Preview creation of an empty corpus. Set yes after confirming the preview."""
            opts = ["--description", description]
            if not yes:
                opts.append("--dry-run")
            return await run(corpus, ["corpus", "create"], opts, corpus)

        async def delete_corpus(corpus: str, yes: StrictBool = False) -> CallToolResult:
            """Preview removal of a managed corpus or detachment of an external corpus, then confirm."""
            if not yes:
                status = await corpus_status(corpus)
                if status.isError:
                    return status
                return _result(
                    {"action": "delete", "dry_run": True, "corpus": status.structuredContent}
                )
            return await run(corpus, ["corpus", "delete"], ["--yes"], corpus)

        server.add_tool(
            create_corpus, annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False)
        )
        server.add_tool(
            delete_corpus, annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True)
        )
    server.run(transport="stdio")
