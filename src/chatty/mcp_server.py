"""Optional stdio tools for desktop clients. Each operation uses Chatty's JSON CLI."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
from collections.abc import Awaitable, Callable
from contextlib import suppress
from importlib.resources import files
from pathlib import Path
from typing import Annotated, Any, Literal

from anyio import CancelScope
from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult, TextContent, Tool, ToolAnnotations
from pydantic import Field, StrictBool

from chatty import __version__
from chatty.cli_json import MCP_MAX_BYTES, versioned
from chatty.corpora.registry import validate_corpus_name
from chatty.guides import installed_guides
from chatty.rag.indexing import ImportPhase

Mode = Literal["exact", "hybrid", "semantic"]
Limit = Annotated[int, Field(ge=1, le=100)]
Budget = Annotated[int, Field(ge=1, le=64000)]
Progress = Callable[[float, float | None, str], Awaitable[None]]


def _result(payload: dict[str, Any], *, failed: bool = False) -> CallToolResult:
    payload = versioned(payload)
    return CallToolResult(
        content=[
            TextContent(
                type="text", text=json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            )
        ],
        structuredContent=payload,
        isError=failed,
    )


def _error(code: str, message: str) -> CallToolResult:
    return _result({"error": {"code": code, "message": message}}, failed=True)


class _OutputTooLarge(Exception):
    pass


async def _read_output(
    stream: asyncio.StreamReader, *, tail: bool, progress: Progress | None = None
) -> bytes:
    buffer = bytearray()
    reported = 0
    while block := await stream.read(16384):
        buffer.extend(block)
        if progress and b"\n" in block:
            # A marker can straddle reads. Match only complete lines, never
            # filenames or diagnostics that happen to contain the same text.
            lines = buffer[: buffer.rfind(b"\n") + 1].splitlines()
            for step, phase in enumerate(ImportPhase, start=1):
                if step > reported and phase.marker.encode() in lines:
                    await progress(step, None, phase.value)
                    reported = step
        if len(buffer) > MCP_MAX_BYTES:
            if not tail:
                raise _OutputTooLarge
            del buffer[:-MCP_MAX_BYTES]
    return bytes(buffer)


async def _cli(
    args: list[str], timeout: int | None, progress: Progress | None = None
) -> CallToolResult:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    env["CHATTY_MCP_PROGRESS"] = "1" if progress else ""
    env["CHATTY_MCP_ASK"] = "1" if args[:1] == ["ask"] else ""
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "chatty.cli",
        *args,
        stdin=subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
        start_new_session=os.name != "nt",
    )
    assert process.stdout is not None and process.stderr is not None
    readers = [
        asyncio.create_task(_read_output(process.stdout, tail=False)),
        asyncio.create_task(_read_output(process.stderr, tail=True, progress=progress)),
    ]
    try:
        async with asyncio.timeout(timeout):
            stdout, stderr = await asyncio.gather(*readers)
            await process.wait()
    except (Exception, asyncio.CancelledError) as exc:
        # A failed progress notification must also release the subprocess.
        # MCP cancels calls through AnyIO, which keeps cancelling at each await.
        with CancelScope(shield=True):
            for reader in readers:
                reader.cancel()
            await asyncio.gather(*readers, return_exceptions=True)
            running = process.returncode is None
            if os.name != "nt":
                # A child may keep the group's output pipe open after its leader exits.
                if running or not (process.stdout.at_eof() and process.stderr.at_eof()):
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
            elif running:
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
                running = killer.returncode == 0 or process.returncode is None
            # Reap a running leader. An already-exited leader needs no drain and
            # an inherited pipe can stay open outside its surviving process tree.
            if running:
                await process.communicate()
        if isinstance(exc, _OutputTooLarge):
            return _error(
                "output_too_large",
                "The result exceeds 64 KiB. Reduce the page size or use the CLI to export the full record.",
            )
        if isinstance(exc, TimeoutError):
            return _error("timeout", f"The command exceeded {timeout} seconds.")
        raise
    failed = process.returncode != 0
    # Verification returns its full claim report on stdout even with exit 7.
    # Collection may write progress to stderr before a terminal JSON error.
    streams = [stdout, *reversed(stderr.splitlines())] if failed else [stdout]
    for raw in streams:
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                return _result(data, failed=failed)
        except (ValueError, UnicodeError):
            continue
    return _error(
        "command_failed", f"Chatty exited with status {process.returncode} without a JSON response."
    )


def serve(
    allowed: list[str],
    timeout: int | None,
    allow_writes: bool,
    allow_ask: bool = False,
    folders: list[Path] | None = None,
) -> None:
    names = {validate_corpus_name(name) for name in allowed}
    sources = {str(folder) for folder in folders or []}
    guide = installed_guides()["SKILL.md"].decode("utf-8")
    server = FastMCP("Chatty", instructions=guide)
    # FastMCP 1.x otherwise advertises the SDK version during initialization.
    server._mcp_server.version = __version__
    # FastMCP cannot infer an output schema from CallToolResult. Keep its
    # annotations and input schemas and select just this tool's report or error.
    schema = json.loads((files("chatty") / "response-v1.schema.json").read_bytes())

    async def list_tools() -> list[Tool]:
        tools: list[Tool] = await server.list_tools()
        for tool in tools:
            name = "collect_papers" if tool.name == "fetch_references" else tool.name
            tool.outputSchema = {
                "type": "object",
                "required": schema["required"],
                "properties": schema["properties"],
                "anyOf": [{"required": ["error"]}, schema["$defs"][name]],
            }
        return tools

    # MCP 1.x leaves this low-level registration decorator untyped.
    register: Callable[[], Any] = server._mcp_server.list_tools
    register()(list_tools)
    readonly = ToolAnnotations(readOnlyHint=True, openWorldHint=False)

    operation_timeout = timeout or 120

    def permitted(corpus: str) -> bool:
        return not names or corpus in names

    async def run(
        corpus: str,
        cmd: list[str],
        options: list[str],
        *positional: str,
        progress: Progress | None = None,
    ) -> CallToolResult:
        if not permitted(corpus):
            return _error("corpus_not_allowed", "This corpus is outside the server's allow-list.")
        deadline = timeout if cmd == ["ask"] else operation_timeout
        return await _cli([*cmd, "--json", *options, "--", *positional], deadline, progress)

    async def list_corpora() -> CallToolResult:
        """List named corpora available to this client."""
        options = [arg for name in sorted(names) for arg in ("--only", name)]
        return await _cli(["corpus", "list", "--json", *options], operation_timeout)

    async def corpus_status(corpus: str, provenance: StrictBool = False) -> CallToolResult:
        """Read readiness and counts. Set provenance to list imported files and paper IDs."""
        result = await run(
            corpus, ["corpus", "status"], ["--provenance"] if provenance else [], corpus
        )
        if (
            provenance
            and result.isError
            and result.structuredContent
            and result.structuredContent.get("error", {}).get("code") == "output_too_large"
        ):
            return _error(
                "output_too_large",
                "The manifest exceeds 64 KiB. Request status without provenance for counts "
                f"or export the full list with chatty corpus status {corpus} --json --provenance.",
            )
        return result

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
        offset: Annotated[int, Field(ge=0)] = 0,
    ) -> CallToolResult:
        """Retrieve cited passages. Exact search pages every match. Other modes rank a shortlist."""
        opts = [
            "--corpus",
            corpus,
            "--mode",
            mode,
            "--limit",
            str(limit),
            "--offset",
            str(offset),
            "--max-chars",
            str(max_chars),
        ]
        if section is not None:
            opts.extend(["--section", section])
        return await run(corpus, ["retrieve"], opts, query)

    async def context(
        corpus: str,
        handle: str,
        ordinal: int | None = None,
        window: Annotated[int, Field(ge=0, le=25)] = 2,
        max_chars: Budget = 8000,
        abstract: StrictBool = False,
    ) -> CallToolResult:
        """Read a cited page or neighboring passages. A paper handle needs an ordinal."""
        opts = ["--corpus", corpus, "--window", str(window), "--max-chars", str(max_chars)]
        if abstract:
            opts.append("--abstract")
        return await run(
            corpus,
            ["context"],
            opts,
            handle,
            *([str(ordinal)] if ordinal is not None else []),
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

    async def verify(
        corpus: str,
        handle: str,
        quote: str,
        value: str | None = None,
        unit: str | None = None,
        table_row: str | None = None,
        table_column: str | None = None,
        conditions: list[str] | None = None,
    ) -> CallToolResult:
        """Check an exact quotation and optional measurement at a cited location."""
        opts = ["--corpus", corpus, "--quote", quote]
        if value is not None:
            opts.extend(["--value", value])
        if unit is not None:
            opts.extend(["--unit", unit])
        if table_row is not None:
            opts.extend(["--table-row", table_row])
        if table_column is not None:
            opts.extend(["--table-column", table_column])
        for condition in conditions or []:
            opts.extend(["--condition", condition])
        return await run(corpus, ["verify"], opts, handle)

    async def ask(
        corpus: str,
        question: str,
        mode: Mode = "hybrid",
        max_chars: Budget = 16000,
        extractive: StrictBool = False,
    ) -> CallToolResult:
        """Answer a question with Chatty's configured model and verify each cited quotation.

        Retrieved passage text is sent to that model endpoint. Set extractive to answer with
        verified source sentences or table cells and list unanswered parts separately. A
        result marked as an error can still carry the full report when a claim or part lacks
        evidence. Check its citations before relying on the answer. For extractive answers,
        coverage.status reports full, partial or unknown coverage of the indexed text
        offered as selectable excerpts from a named file. Check abstract_only when present.
        If coverage.visible_passages_omitted is true, use chatty ask --json for the full list.
        """
        opts = ["--corpus", corpus, "--mode", mode, "--max-chars", str(max_chars)]
        if extractive:
            opts.append("--extractive")
        return await run(corpus, ["ask"], opts, question)

    async def refs(
        corpus: str,
        handle: str,
        missing: StrictBool = False,
        limit: Limit = 20,
        offset: Annotated[int, Field(ge=0)] = 0,
    ) -> CallToolResult:
        """List references cited by a paper, passage, or page."""
        opts = ["--corpus", corpus, "--limit", str(limit), "--offset", str(offset)]
        if missing:
            opts.append("--missing")
        return await run(corpus, ["refs"], opts, handle)

    async def cited_by(
        corpus: str,
        handle: str,
        limit: Limit = 20,
        offset: Annotated[int, Field(ge=0)] = 0,
        passage_limit: Limit = 20,
        passage_offset: Annotated[int, Field(ge=0)] = 0,
    ) -> CallToolResult:
        """List papers citing this paper and their citing passage handles."""
        return await run(
            corpus,
            ["cited-by"],
            [
                "--corpus",
                corpus,
                "--limit",
                str(limit),
                "--offset",
                str(offset),
                "--passage-limit",
                str(passage_limit),
                "--passage-offset",
                str(passage_offset),
            ],
            handle,
        )

    async def citation_graph(
        corpus: str, limit: Limit = 100, offset: Annotated[int, Field(ge=0)] = 0
    ) -> CallToolResult:
        """Read a page of directed citation edges."""
        return await run(
            corpus, ["corpus", "graph"], ["--limit", str(limit), "--offset", str(offset)], corpus
        )

    for tool in (
        list_corpora,
        corpus_status,
        search_papers,
        retrieve,
        context,
        paper,
        verify,
        refs,
        cited_by,
        citation_graph,
    ):
        server.add_tool(tool, annotations=readonly)
    if allow_ask:
        # Asking reads the corpus but sends passages to the configured model endpoint.
        server.add_tool(ask, annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True))

    if allow_writes:

        async def create_corpus(
            corpus: str,
            description: str = "",
            yes: StrictBool = False,
            from_folder: str | None = None,
        ) -> CallToolResult:
            """Preview an empty corpus or import an entire folder authorized by --allow-folder.

            Use the exact absolute path as from_folder. A preview imports nothing. If the
            operator already authorized this folder and corpus, follow next_call to build
            the index. Otherwise obtain approval before setting yes to true.
            """
            opts = ["--description", description]
            if from_folder is not None:
                # Match the exact path first, then recheck it in case a link replaced it.
                try:
                    allowed_source = (
                        from_folder in sources
                        and str(Path(from_folder).resolve(strict=True)) == from_folder
                    )
                except (OSError, RuntimeError):
                    allowed_source = False
                if not allowed_source:
                    return _error("folder_not_allowed", "This folder is not enabled on the server.")
                opts.extend(["--from-folder", from_folder])
            if not yes:
                opts.append("--dry-run")
            progress = None
            if yes and from_folder is not None:
                # In-process tool calls may have no transport request context.
                context = server.get_context()
                with suppress(ValueError):
                    meta = context.request_context.meta
                    if meta and meta.progressToken is not None:
                        progress = context.report_progress
            result = await run(corpus, ["corpus", "create"], opts, corpus, progress=progress)
            if from_folder is None or result.isError:
                return result
            data = result.structuredContent
            if not data or data.get("source") != from_folder or data.get("corpus") != corpus:
                return _error("command_failed", "The import response did not match the request.")
            if yes:
                if data.get("state") == "submitted" and data.get("job_id"):
                    return _result({**data, "import_status": "submitted"})
                if data.get("modes", {}).get("hybrid", {}).get("state") == "ready":
                    return _result({**data, "import_status": "ready"})
                return result
            if data.get("dry_run") is not True or data.get("description") != description:
                return _error("command_failed", "The import preview did not match the request.")
            return _result(
                {
                    **data,
                    "import_status": "preview",
                    "message": (
                        "Nothing was imported. If the operator already authorized importing "
                        "this folder into this corpus, run next_call now. Otherwise ask for "
                        "approval first."
                    ),
                    "next_call": {
                        "name": "create_corpus",
                        "arguments": {
                            "corpus": corpus,
                            "from_folder": from_folder,
                            "description": description,
                            "yes": True,
                        },
                    },
                }
            )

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

        async def collect_papers(
            corpus: str,
            topic: str | None = None,
            seeds: list[str] | None = None,
            max_papers: Limit = 10,
            yes: StrictBool = False,
        ) -> CallToolResult:
            """Preview publications for an existing corpus, then confirm their acquisition and indexing."""
            opts = ["--max-papers", str(max_papers), "--yes" if yes else "--dry-run"]
            if topic is not None:
                opts.extend(["--topic", topic])
            for seed in seeds or []:
                opts.extend(["--seed", seed])
            return await run(corpus, ["corpus", "add"], opts, corpus)

        async def fetch_references(
            corpus: str, handle: str, max_papers: Limit = 10, yes: StrictBool = False
        ) -> CallToolResult:
            """Preview identifiable missing references, then confirm their acquisition and indexing."""
            opts = [
                "--corpus",
                corpus,
                "--missing",
                "--fetch",
                "--max-papers",
                str(max_papers),
                "--yes" if yes else "--dry-run",
            ]
            return await run(corpus, ["refs"], opts, handle)

        async def index_corpus(corpus: str, yes: StrictBool = False) -> CallToolResult:
            """Preview or index documents from the named corpus's own sources directory."""
            return await run(corpus, ["corpus", "index"], ["--yes" if yes else "--dry-run"], corpus)

        for write_tool in (collect_papers, fetch_references, index_corpus):
            server.add_tool(
                write_tool,
                annotations=ToolAnnotations(
                    readOnlyHint=False,
                    destructiveHint=False,
                    openWorldHint=write_tool != index_corpus,
                ),
            )
        server.add_tool(
            create_corpus, annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False)
        )
        server.add_tool(
            delete_corpus, annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True)
        )
    server.run(transport="stdio")
