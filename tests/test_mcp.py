"""Drive the public stdio server and compare its results with the JSON CLI."""

import asyncio
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from threading import Thread
from typing import Any
from zipfile import ZipFile

import pytest

pytest.importorskip("mcp")
from jsonschema import Draft202012Validator  # noqa: E402
from mcp import ClientSession, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402

from chatty import __version__  # noqa: E402


def test_published_response_schema_distinguishes_reports_from_errors() -> None:
    schema = json.loads((files("chatty") / "response-v1.schema.json").read_bytes())
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    report = cli("corpus", "list", "--json")
    validator.validate(report)
    assert not validator.is_valid({**report, "response_schema_version": 2})
    assert not validator.is_valid({**report, "corpora": "none"})
    cli("corpus", "create", "demo", "--example", "--json")
    single = cli("retrieve", "hotplates", "--corpus", "demo", "--mode", "exact", "--json")
    batch = {"response_schema_version": 1, "results": [single]}
    validator.validate(batch)
    unversioned = dict(single)
    unversioned.pop("response_schema_version")
    for bad in (34, unversioned, {**single, "response_schema_version": 2}):
        assert not validator.is_valid({**batch, "results": [bad]})
    error = subprocess.run(
        [sys.executable, "-m", "chatty.cli", "paper", "--json"], capture_output=True
    )
    assert error.returncode == 2
    validator.validate(json.loads(error.stderr))
    assert not validator.is_valid({"response_schema_version": 1, "error": {"code": "not_found"}})


def cli(*args: str) -> dict[str, Any]:
    output = subprocess.check_output([sys.executable, "-m", "chatty.cli", *args])
    data: dict[str, Any] = json.loads(output)
    return data


async def test_stdio_tools_match_cli_and_enforce_corpus_selection() -> None:
    name = "Manuals"
    row = cli("corpus", "create", name, "--json")
    cli("corpus", "create", "other", "--json")
    path = Path(row["path"]) / "sqlite/litkit.sqlite3"
    db = sqlite3.connect(path)
    try:
        db.executescript("""
            CREATE TABLE papers (id INTEGER PRIMARY KEY, title TEXT, abstract TEXT, pmcid TEXT, pmid TEXT, doc_id TEXT, source_path TEXT, in_index INTEGER);
            CREATE TABLE chunks (id INTEGER PRIMARY KEY, paper_id INTEGER, ord INTEGER, text TEXT, page INTEGER, in_index INTEGER);
            INSERT INTO papers VALUES (1, 'Gauge manual', 'Gauge setup', NULL, NULL, 'gauge', 'manual.pdf', 1);
            INSERT INTO chunks VALUES (1, 1, 0, 'Level the base.', 2, 1);
        """)
    finally:
        db.close()
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "chatty.cli", "mcp", "--corpus", name],
        env=dict(os.environ),
    )
    cases: list[tuple[str, dict[str, Any], list[str]]] = [
        ("list_corpora", {}, ["corpus", "list", "--only", name]),
        ("corpus_status", {"corpus": name}, ["corpus", "status", name]),
        (
            "corpus_status",
            {"corpus": name, "provenance": True},
            ["corpus", "status", name, "--provenance"],
        ),
        (
            "search_papers",
            {"corpus": name, "query": "gauge", "mode": "exact"},
            [
                "search",
                "papers",
                "--corpus",
                name,
                "--mode",
                "exact",
                "--limit",
                "20",
                "--max-chars",
                "8000",
                "gauge",
            ],
        ),
        (
            "retrieve",
            {"corpus": name, "query": "base", "mode": "exact", "offset": 1},
            [
                "retrieve",
                "--corpus",
                name,
                "--mode",
                "exact",
                "--limit",
                "10",
                "--offset",
                "1",
                "--max-chars",
                "8000",
                "base",
            ],
        ),
        (
            "context",
            {"corpus": name, "handle": "paper:1", "ordinal": 0},
            ["context", "--corpus", name, "--window", "2", "--max-chars", "8000", "paper:1", "0"],
        ),
        (
            "context",
            {"corpus": name, "handle": "file:manual.pdf#p:2"},
            [
                "context",
                "--corpus",
                name,
                "--window",
                "2",
                "--max-chars",
                "8000",
                "file:manual.pdf#p:2",
            ],
        ),
        (
            "context",
            {"corpus": name, "handle": "paper:1#chunk:0"},
            [
                "context",
                "--corpus",
                name,
                "--window",
                "2",
                "--max-chars",
                "8000",
                "paper:1#chunk:0",
            ],
        ),
        (
            "paper",
            {"corpus": name, "handle": "paper:1"},
            ["paper", "--corpus", name, "--max-chars", "16000", "paper:1"],
        ),
        (
            "verify",
            {"corpus": name, "handle": "paper:1#chunk:0", "quote": "Level the base."},
            ["verify", "--corpus", name, "--quote", "Level the base.", "paper:1#chunk:0"],
        ),
        (
            "refs",
            {"corpus": name, "handle": "paper:1"},
            ["refs", "--corpus", name, "--limit", "20", "--offset", "0", "paper:1"],
        ),
        (
            "cited_by",
            {"corpus": name, "handle": "paper:1"},
            [
                "cited-by",
                "--corpus",
                name,
                "--limit",
                "20",
                "--offset",
                "0",
                "--passage-limit",
                "20",
                "--passage-offset",
                "0",
                "paper:1",
            ],
        ),
        (
            "citation_graph",
            {"corpus": name},
            ["corpus", "graph", "--limit", "100", "--offset", "0", name],
        ),
    ]
    async with stdio_client(params) as (read, write), ClientSession(read, write) as client:
        info = await client.initialize()
        assert info.serverInfo.version == __version__
        assert info.instructions and "chatty retrieve" in info.instructions
        tools = await client.list_tools()
        assert {t.name for t in tools.tools} == {c[0] for c in cases}
        assert all(tool.outputSchema for tool in tools.tools)
        schemas = {tool.name: Draft202012Validator(tool.outputSchema) for tool in tools.tools}
        for tool, args, argv in cases:
            result = await client.call_tool(str(tool), args)
            assert not result.isError, result.content
            assert result.structuredContent == cli(*argv, "--json")
            schemas[tool].validate(result.structuredContent)
            if args.get("provenance"):
                data = result.structuredContent
                assert data["provenance"]["documents"] == [{"file": "manual.pdf", "paper_id": 1}]
                assert json.loads(result.content[0].text) == data
                assert not schemas[tool].is_valid({**data, "provenance": {"documents": "none"}})
        assert not schemas["retrieve"].is_valid(cli("corpus", "list", "--json"))
        unsupported = await client.call_tool(
            "verify", {"corpus": name, "handle": "paper:1#chunk:0", "quote": "Tilt the base."}
        )
        assert (
            unsupported.isError
            and unsupported.structuredContent
            and unsupported.structuredContent["code"] == "claim_not_supported"
        )
        denied = await client.call_tool("corpus_status", {"corpus": "other"})
        assert denied.structuredContent is not None
        assert denied.isError and denied.structuredContent["error"]["code"] == "corpus_not_allowed"
        assert denied.structuredContent["response_schema_version"] == 1
        schemas["corpus_status"].validate(denied.structuredContent)
        missing = await client.call_tool("paper", {"corpus": name, "handle": "paper:99"})
        assert missing.structuredContent is not None
        assert missing.isError and missing.structuredContent["error"]["code"] == "not_found"
        probe = await client.call_tool(
            "retrieve", {"corpus": name, "query": "--help", "mode": "exact"}
        )
        assert probe.structuredContent is not None
        assert not probe.isError and probe.structuredContent["query"] == "--help"


class _ModelStub(BaseHTTPRequestHandler):
    """Answer every chat completion with one claim citing the first source."""

    quote = "Black Beauties"

    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        payload = json.loads(request["messages"][-1]["content"])
        claim = {"statement": "Residents called them Black Beauties.", "handle": "S1"}
        content = json.dumps({"claims": [{**claim, "quote": self.quote}]})
        if "weather-log.txt" in payload.get("question", ""):
            content = '{"claims":[]}'
        if "parts" in payload:
            content = json.dumps({"selections": [[] for _ in payload["parts"]]})
        body = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        pass


async def test_ask_tool_matches_cli_and_reports_unsupported_claims(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = ThreadingHTTPServer(("127.0.0.1", 0), _ModelStub)
    Thread(target=model.serve_forever, daemon=True).start()
    for key, value in {
        "OPENAI_BASE_URL": f"http://127.0.0.1:{model.server_address[1]}/v1",
        "OPENAI_API_KEY": "unused-test-key",
        "CHATTY_MODEL": "test-model",
        "CHATTY_CONTEXT_WINDOW": "4096",
    }.items():
        monkeypatch.setenv(key, value)
    try:
        cli("corpus", "create", "demo", "--example", "--json")
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "chatty.cli", "mcp", "--allow-ask", "--corpus", "demo"],
            env=dict(os.environ),
        )
        async with stdio_client(params) as (read, write), ClientSession(read, write) as client:
            await client.initialize()
            tools = {t.name: t for t in (await client.list_tools()).tools}
            assert tools["ask"].outputSchema
            hints = tools["ask"].annotations
            assert hints and hints.readOnlyHint and hints.openWorldHint
            assert "extractive" in tools["ask"].inputSchema["properties"]
            question = '"Black Beauties"'
            args = {"corpus": "demo", "question": question, "mode": "exact"}
            result = await client.call_tool("ask", args)
            assert not result.isError, result.content
            expected = cli(
                "ask", "--corpus", "demo", "--mode", "exact", "--max-chars", "16000",
                "--json", "--", question,
            )  # fmt: skip
            assert result.structuredContent == expected
            assert expected["ok"] and expected["citations"][0]["handle"].startswith("evidence:")
            monkeypatch.setattr(_ModelStub, "quote", "invented quotation")
            wrong = await client.call_tool("ask", args)
            assert wrong.isError and wrong.structuredContent is not None
            Draft202012Validator(tools["ask"].outputSchema).validate(wrong.structuredContent)
            assert not wrong.structuredContent["verification"]["ok"]
            assert wrong.structuredContent["citations"][0]["quote"] == "invented quotation"

            question = "Which voltage does gosling-los-alamos-excerpt.pdf specify?"
            missing = await client.call_tool(
                "ask", {**args, "question": question, "extractive": True}
            )
            assert missing.isError and missing.structuredContent is not None
            command = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "chatty.cli",
                    "ask",
                    question,
                    "--corpus",
                    "demo",
                    "--mode",
                    "exact",
                    "--extractive",
                    "--json",
                ],
                capture_output=True,
            )
            assert command.returncode == 7
            report = json.loads(command.stdout)
            assert missing.structuredContent == report
            coverage = report["coverage"]
            assert coverage["document"] == "gosling-los-alamos-excerpt.pdf"
            assert coverage["status"] in {"full", "partial"}
            assert coverage["passages_shown"] > 0
            schema = json.loads((files("chatty") / "response-v1.schema.json").read_bytes())
            for spec in (schema, tools["ask"].outputSchema):
                validator = Draft202012Validator(spec)
                validator.validate(report)
                assert not validator.is_valid(
                    {**report, "coverage": {**coverage, "status": "invented"}}
                )
    finally:
        model.shutdown()
        model.server_close()


def test_ask_pipe_measures_utf8_and_preserves_essential_fields(
    capsysbinary: pytest.CaptureFixture[bytes],
) -> None:
    import typer

    from chatty.cli_json import emit_mcp_ask, versioned

    report = {
        "answer": "温",
        "ok": True,
        "citations": [{"handle": "S1", "quote": "温"}],
        "verification": {"ok": True, "claims": [{"supported": True}]},
        "coverage": {"visible_passages": [{"handle": "h" * 120, "characters": 1}]},
    }
    emit_mcp_ask(report)
    size = len(capsysbinary.readouterr().out)
    answer_at_limit = "温" + "a" * (65536 - size)
    report["answer"] = answer_at_limit
    emit_mcp_ask(report)
    at_limit = capsysbinary.readouterr().out
    assert len(at_limit) == 65536 and json.loads(at_limit) == versioned(report)
    report["answer"] = answer_at_limit + "é"
    emit_mcp_ask(report)
    compact = json.loads(capsysbinary.readouterr().out)
    assert compact.pop("coverage") == {"visible_passages": [], "visible_passages_omitted": True}
    report.pop("coverage")
    assert compact == versioned(report)
    report["answer"] = "温" * 24000
    with pytest.raises(typer.Exit):
        emit_mcp_ask(report)
    pipes = capsysbinary.readouterr()
    assert not pipes.out and len(pipes.err) < 65536
    assert json.loads(pipes.err)["error"]["code"] == "output_too_large"


async def test_ask_summarizes_only_oversized_passage_lists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chatty.rag.litkit_provider import database_path

    workspace = Path(cli("corpus", "create", "logs", "--json")["path"])
    with closing(sqlite3.connect(database_path(workspace))) as db:
        db.executescript("""
            CREATE TABLE papers(id INTEGER PRIMARY KEY, title TEXT, source_path TEXT);
            CREATE TABLE chunks(id INTEGER PRIMARY KEY, paper_id INTEGER, ord INTEGER, text TEXT);
            INSERT INTO papers VALUES(1,'Weather log','weather-log.txt');
        """)
        db.executemany(
            "INSERT INTO chunks VALUES(?,1,?,?)", [(n + 1, n, f"Log {n:05d}.") for n in range(700)]
        )
        db.commit()
    requests = []

    class WeatherStub(_ModelStub):
        def do_POST(self) -> None:
            requests.append(self.path)
            super().do_POST()

    with ThreadingHTTPServer(("127.0.0.1", 0), WeatherStub) as model:
        Thread(target=model.serve_forever, daemon=True).start()
        monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{model.server_port}/v1")
        monkeypatch.setenv("OPENAI_API_KEY", "unused-test-key")
        monkeypatch.setenv("CHATTY_CONTEXT_WINDOW", "131072")
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "chatty.cli", "mcp", "--allow-ask", "--corpus", "logs"],
            env=dict(os.environ),
        )
        try:
            async with stdio_client(params) as (read, write), ClientSession(read, write) as client:
                await client.initialize()
                tools = {t.name: t for t in (await client.list_tools()).tools}
                schema = json.loads((files("chatty") / "response-v1.schema.json").read_bytes())
                question = "What voltage does weather-log.txt specify?"
                for extractive in (False, True):
                    requests.clear()
                    full = subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "chatty.cli",
                            "ask",
                            question,
                            "--corpus",
                            "logs",
                            "--mode",
                            "exact",
                            "--json",
                            *(["--extractive"] if extractive else []),
                        ],
                        capture_output=True,
                    )
                    assert full.returncode == 7, full.stderr
                    expected = json.loads(full.stdout)
                    coverage = expected["coverage"]
                    assert len(coverage["visible_passages"]) == coverage["passages_shown"] == 700
                    assert len(full.stdout) > 65536
                    before = len(requests)
                    result = await client.call_tool(
                        "ask",
                        {
                            "corpus": "logs",
                            "question": question,
                            "mode": "exact",
                            "extractive": extractive,
                        },
                    )
                    # Extractive mode can split the question before selection.
                    assert before > 0 and requests[before:] == requests[:before]
                    assert result.isError
                    coverage.update(visible_passages=[], visible_passages_omitted=True)
                    assert result.structuredContent == expected
                    for spec in (schema, tools["ask"].outputSchema):
                        validator = Draft202012Validator(spec)
                        validator.validate(expected)
                        assert not validator.is_valid(
                            {
                                **expected,
                                "coverage": {**coverage, "visible_passages_omitted": "yes"},
                            }
                        )
        finally:
            model.shutdown()


@pytest.mark.parametrize("timeout", [None, 37, 120])
async def test_mcp_timeout_option_applies_to_ask_only_when_explicit(
    monkeypatch: pytest.MonkeyPatch, timeout: int | None
) -> None:
    from mcp.server.fastmcp import FastMCP
    from mcp.types import CallToolResult
    from typer.testing import CliRunner

    from chatty import mcp_server
    from chatty.cli import app

    servers = []
    calls = []

    def capture(server: FastMCP, *, transport: str) -> None:
        assert transport == "stdio"
        servers.append(server)

    async def record(args: list[str], seconds: int | None, _progress: Any = None) -> CallToolResult:
        calls.append((args[0], seconds))
        return mcp_server._result({})

    monkeypatch.setattr(FastMCP, "run", capture)
    monkeypatch.setattr(mcp_server, "_cli", record)
    flags = ["--timeout", str(timeout)] if timeout else []
    result = CliRunner().invoke(app, ["mcp", "--allow-ask", *flags])
    assert result.exit_code == 0, result.output
    await servers[0].call_tool("ask", {"corpus": "test", "question": "Which model?"})
    await servers[0].call_tool("retrieve", {"corpus": "test", "query": "model"})
    await servers[0].call_tool("list_corpora", {})
    assert calls == [("ask", timeout), ("retrieve", timeout or 120), ("corpus", timeout or 120)]


@pytest.mark.parametrize("case", ["success", "no_token", "failure", "cancel", "timeout"])
async def test_folder_import_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    from mcp import types
    from mcp.server.fastmcp import FastMCP
    from mcp.shared.memory import create_connected_server_and_client_session

    from chatty import mcp_server

    folder = tmp_path.resolve() / "inputs"
    folder.mkdir()
    (folder / "manual.txt").write_text("Gauge")
    gate = tmp_path / "release"
    monkeypatch.setenv("IMPORT_GATE", str(gate))
    if case == "failure":
        monkeypatch.setenv("IMPORT_FAIL", "1")
    if case == "no_token":
        gate.touch()
    servers = []
    children = []
    launch = asyncio.create_subprocess_exec

    async def launch_import(*args: str, **kwargs: Any) -> asyncio.subprocess.Process:
        if args[0] == "taskkill":
            return await launch(*args, **kwargs)
        assert args[1:3] == ("-m", "chatty.cli")
        child = await launch(
            sys.executable, str(Path(__file__).with_name("mcp_import.py")), *args[3:], **kwargs
        )
        children.append(child)
        return child

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch_import)
    monkeypatch.setattr(FastMCP, "run", lambda server, **_kw: servers.append(server))
    mcp_server.serve(["demo"], 3 if case == "timeout" else 30, True, folders=[folder])
    events = []
    importing = asyncio.Event()

    async def progress(value: float, total: float | None, message: str | None) -> None:
        events.append((value, total, message))
        if message == "Importing documents":
            importing.set()

    async with create_connected_server_and_client_session(servers[0]) as client:
        args = {"corpus": "demo", "from_folder": str(folder)}
        preview = await client.call_tool("create_corpus", args, progress_callback=progress)
        assert not preview.isError and events == []
        request_id = client._request_id
        task = asyncio.create_task(
            client.call_tool(
                "create_corpus",
                {**args, "yes": True},
                progress_callback=None if case == "no_token" else progress,
            )
        )
        try:
            if case in ("success", "cancel"):
                await asyncio.wait_for(importing.wait(), 6)
                assert not task.done() and children[-1].returncode is None
                if case == "cancel":
                    await client.send_notification(
                        types.ClientNotification(
                            root=types.CancelledNotification(
                                params=types.CancelledNotificationParams(requestId=request_id)
                            )
                        )
                    )
                    await asyncio.wait_for(children[-1].wait(), 5)
                    assert children[-1].returncode != 0
                    return
                gate.touch()
            result = await asyncio.wait_for(task, 10)
            data = result.structuredContent
            assert data and json.loads(result.content[0].text) == data
            assert children[-1].returncode is not None
            if case in ("timeout", "failure"):
                assert result.isError and importing.is_set()
                assert data["error"]["code"] == (
                    "timeout" if case == "timeout" else "internal_error"
                )
                assert all(message != "Building search indexes" for _, _, message in events)
            else:
                assert not result.isError and data["import_status"] == "ready"
                expected = [
                    (1, None, "Preparing local import"),
                    (2, None, "Importing documents"),
                    (3, None, "Building search indexes"),
                ]
                assert events == ([] if case == "no_token" else expected)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("stop", ["asyncio", "anyio", "timeout", "disconnected"])
async def test_mcp_reaps_running_model_process_on_cancellation_or_timeout(
    monkeypatch: pytest.MonkeyPatch, stop: str
) -> None:
    import anyio

    from chatty import mcp_server

    launch = asyncio.create_subprocess_exec
    started = asyncio.Event()
    drained = asyncio.Event()
    children = []

    async def launch_child(*args: str, **kwargs: Any) -> asyncio.subprocess.Process:
        if args[0] == "taskkill":
            return await launch(*args, **kwargs)
        script = "import time; time.sleep(60)"
        if stop == "disconnected":
            script = (
                "import sys; print('[chatty-import:PREPARE]', file=sys.stderr, flush=True); "
                + script
            )
        child = await launch(sys.executable, "-c", script, **kwargs)
        children.append(child)
        communicate = child.communicate

        async def observe_drain() -> tuple[bytes, bytes]:
            streams = await communicate()
            drained.set()
            return streams

        monkeypatch.setattr(child, "communicate", observe_drain)
        started.set()
        return child

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch_child)
    try:
        if stop == "disconnected":

            async def disconnect(_value: float, _total: float | None, _message: str) -> None:
                raise BrokenPipeError

            with pytest.raises(BrokenPipeError):
                await mcp_server._cli(["corpus", "create"], 5, disconnect)
        elif stop == "anyio":
            async with anyio.create_task_group() as group:
                group.start_soon(mcp_server._cli, ["ask"], None)
                await asyncio.wait_for(started.wait(), 5)
                group.cancel_scope.cancel()
        else:
            task = asyncio.create_task(mcp_server._cli(["ask"], 1 if stop == "timeout" else None))
            await asyncio.wait_for(started.wait(), 5)
            if stop == "asyncio":
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 5)
            else:
                result = await asyncio.wait_for(task, 5)
                assert result.isError and result.structuredContent
                assert result.structuredContent["error"]["code"] == "timeout"
        assert drained.is_set()
        assert len(children) == 1 and children[0].returncode is not None
    finally:
        for child in children:
            if child.returncode is None:
                child.kill()
                await child.communicate()


async def test_mcp_cancel_returns_when_a_descendant_holds_an_exited_leaders_pipes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from chatty import mcp_server

    child_pid = tmp_path / "descendant.pid"
    script = (
        "import pathlib, subprocess, sys; "
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid))"
    )
    launch = asyncio.create_subprocess_exec
    leaders = []

    async def launch_tree(*_args: str, **kwargs: Any) -> asyncio.subprocess.Process:
        leader = await launch(sys.executable, "-c", script, str(child_pid), **kwargs)
        leaders.append(leader)
        return leader

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch_tree)
    task = asyncio.create_task(mcp_server._cli(["ask"], None))
    try:
        async with asyncio.timeout(5):
            while not leaders or leaders[0].returncode is None:
                await asyncio.sleep(0.01)
        leader = leaders[0]
        assert leader.stdout is not None and not leader.stdout.at_eof()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 3)
        if os.name != "nt":
            # The descendant in the original process group closed both pipes.
            await asyncio.wait_for(leader.communicate(), 3)
    finally:
        if child_pid.exists() and leaders and leaders[0].stdout and not leaders[0].stdout.at_eof():
            os.kill(int(child_pid.read_text()), signal.SIGTERM)
            await asyncio.wait_for(leaders[0].communicate(), 3)


async def test_large_manifest_points_to_cli_and_leaves_compact_status_available() -> None:
    row = cli("corpus", "create", "manuals", "--json")
    db = sqlite3.connect(Path(row["path"]) / "sqlite/litkit.sqlite3")
    try:
        db.executescript("""
            CREATE TABLE papers (id INTEGER PRIMARY KEY, source_path TEXT);
            CREATE TABLE chunks (id INTEGER PRIMARY KEY, paper_id INTEGER, ord INTEGER, text TEXT);
        """)
        db.executemany(
            "INSERT INTO papers (source_path) VALUES (?)",
            [(f"directory/manual-{i}.txt",) for i in range(2000)],
        )
        db.commit()
    finally:
        db.close()
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "chatty.cli", "mcp"], env=dict(os.environ)
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as client:
        await client.initialize()
        args = {"corpus": "manuals"}
        oversized = await client.call_tool("corpus_status", {**args, "provenance": True})
        assert oversized.isError and oversized.structuredContent
        error = oversized.structuredContent["error"]
        assert error["code"] == "output_too_large"
        assert "chatty corpus status manuals --json --provenance" in error["message"]
        summary = await client.call_tool("corpus_status", args)
        assert not summary.isError and summary.structuredContent["papers_total"] == 2000
        assert "documents" not in summary.structuredContent["provenance"]
    report = cli("corpus", "status", "manuals", "--json", "--provenance")
    assert len(report["provenance"]["documents"]) == 2000


async def test_write_tools_preview_then_apply(tmp_path: Path) -> None:
    folder = tmp_path / "my documents"
    folder.mkdir()
    (folder / "manual.txt").write_text("Check the gauge.")
    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "chatty.cli",
            "mcp",
            "--allow-writes",
            "--corpus",
            "demo",
            "--allow-folder",
            str(folder),
        ],
        env=dict(os.environ),
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as client:
        await client.initialize()
        schemas = {}
        for tool in (await client.list_tools()).tools:
            assert tool.outputSchema
            schemas[tool.name] = Draft202012Validator(tool.outputSchema)
            Draft202012Validator.check_schema(tool.outputSchema)
        for source in (str(tmp_path), "", str(folder / "..")):
            denied = await client.call_tool(
                "create_corpus", {"corpus": "demo", "from_folder": source, "yes": True}
            )
            assert denied.isError and denied.structuredContent
            assert denied.structuredContent["error"]["code"] == "folder_not_allowed"
        request = {"corpus": "demo", "from_folder": str(folder), "description": 'Gauge "A"'}
        folder_plan = await client.call_tool("create_corpus", request)
        data = folder_plan.structuredContent
        assert not folder_plan.isError and data
        assert json.loads(folder_plan.content[0].text) == data
        plan_fields = cli(
            "corpus",
            "create",
            "demo",
            "--from-folder",
            str(folder),
            "--description",
            request["description"],
            "--dry-run",
            "--json",
        )
        assert plan_fields.items() <= data.items()
        assert data["import_status"] == "preview"
        assert "nothing was imported" in data["message"].lower()
        assert "operator" in data["message"] and "authorized" in data["message"]
        confirm = data["next_call"]
        assert confirm == {"name": "create_corpus", "arguments": {**request, "yes": True}}
        assert confirm["arguments"]["yes"] is True
        again = await client.call_tool("create_corpus", request)
        assert not again.isError and again.structuredContent == data
        assert not Path(data["path"]).exists()
        for change, code in (
            ({"from_folder": str(tmp_path)}, "folder_not_allowed"),
            ({"corpus": "other"}, "corpus_not_allowed"),
        ):
            for yes in (False, True):
                denied = await client.call_tool(
                    confirm["name"], {**confirm["arguments"], **change, "yes": yes}
                )
                assert denied.isError and denied.structuredContent
                assert denied.structuredContent["error"]["code"] == code
                assert "next_call" not in denied.structuredContent
        invalid = {**request, "yes": "true"}
        assert (await client.call_tool("create_corpus", invalid)).isError
        assert not schemas["create_corpus"].is_valid(
            {**data, "next_call": {**confirm, "arguments": invalid}}
        )
        preview = await client.call_tool("create_corpus", {"corpus": "demo"})
        assert preview.structuredContent is not None
        assert "next_call" not in preview.structuredContent
        assert (
            preview.structuredContent["dry_run"] and not cli("corpus", "list", "--json")["corpora"]
        )
        result = await client.call_tool("create_corpus", {"corpus": "demo", "yes": True})
        assert result.structuredContent is not None
        assert result.structuredContent["managed"]
        assert "import_status" not in result.structuredContent
        conflict = await client.call_tool("create_corpus", request)
        assert conflict.isError and conflict.structuredContent
        assert conflict.structuredContent["error"]["code"] == "already_exists"
        assert "next_call" not in conflict.structuredContent
        plan = await client.call_tool("index_corpus", {"corpus": "demo"})
        assert not plan.isError and plan.structuredContent == cli(
            "corpus", "index", "demo", "--dry-run", "--json"
        )
        for tool, extra in (
            ("index_corpus", {}),
            ("collect_papers", {"topic": "gauge"}),
            ("fetch_references", {"handle": "paper:1"}),
        ):
            denied = await client.call_tool(tool, {"corpus": "other", **extra})
            assert (
                denied.isError
                and denied.structuredContent
                and denied.structuredContent["error"]["code"] == "corpus_not_allowed"
            )
        duplicate = await client.call_tool("create_corpus", {"corpus": "demo"})
        assert duplicate.isError and duplicate.structuredContent is not None
        assert duplicate.structuredContent["error"]["code"] == "already_exists"
        coerced = await client.call_tool("delete_corpus", {"corpus": "demo", "yes": 1})
        assert coerced.isError and cli("corpus", "list", "--json")["corpora"]
        plan = await client.call_tool("delete_corpus", {"corpus": "demo"})
        assert plan.structuredContent is not None
        assert plan.structuredContent["dry_run"] and cli("corpus", "list", "--json")["corpora"]
        removed = await client.call_tool("delete_corpus", {"corpus": "demo", "yes": True})
        assert not removed.isError and not cli("corpus", "list", "--json")["corpora"]
        for created in (preview, folder_plan, result):
            schemas["create_corpus"].validate(created.structuredContent)
            assert not schemas["delete_corpus"].is_valid(created.structuredContent)
        for deleted in (plan, removed):
            schemas["delete_corpus"].validate(deleted.structuredContent)
            assert not schemas["create_corpus"].is_valid(deleted.structuredContent)


@pytest.mark.parametrize(
    ("status", "receipt"),
    [
        ("ready", {"modes": {"hybrid": {"state": "ready", "effective_mode": "hybrid"}}}),
        ("submitted", {"executor": "slurm", "state": "submitted", "job_id": "142"}),
    ],
)
async def test_confirmed_folder_import_uses_the_previewed_cli_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, status: str, receipt: dict[str, Any]
) -> None:
    from mcp.server.fastmcp import FastMCP
    from mcp.types import CallToolResult
    from typer.testing import CliRunner

    from chatty import mcp_server
    from chatty.cli import app

    servers = []
    calls = []

    async def record(
        args: list[str], _seconds: int | None, _progress: Any = None
    ) -> CallToolResult:
        calls.append(args)
        if "--dry-run" in args:
            return mcp_server._result(cli(*args))
        return mcp_server._result(
            {
                "name": "demo",
                "managed": True,
                "schema_version": 1,
                "path": str(tmp_path / "demo"),
                "corpus": "demo",
                "source": folder,
                **receipt,
            }
        )

    monkeypatch.setattr(FastMCP, "run", lambda server, **_kw: servers.append(server))
    monkeypatch.setattr(mcp_server, "_cli", record)
    (tmp_path / "notes.txt").write_text("Level the gauge.")
    folder = str(tmp_path.resolve())
    flags = ["mcp", "--allow-writes", "--corpus", "demo"]
    args = {"corpus": "demo", "from_folder": folder, "yes": True}
    for invalid in ("", " ", str(tmp_path / "nonexistent")):
        bad = CliRunner().invoke(app, [*flags, "--allow-folder", invalid])
        assert bad.exit_code == 2 and not servers
    assert CliRunner().invoke(app, flags).exit_code == 0
    await servers[-1].call_tool("create_corpus", args)
    assert not calls
    assert CliRunner().invoke(app, [*flags, "--allow-folder", folder]).exit_code == 0
    await servers[-1].call_tool("create_corpus", {**args, "corpus": "other"})
    assert not calls
    server = servers[-1]
    preview = await server.call_tool("create_corpus", {"corpus": "demo", "from_folder": folder})
    confirm = preview.structuredContent["next_call"]
    assert confirm["arguments"] == {**args, "description": ""}
    command = ["corpus", "create", "--json", "--description", "", "--from-folder", folder]
    assert calls == [[*command, "--dry-run", "--", "demo"]]
    schema = json.loads((files("chatty") / "response-v1.schema.json").read_bytes())
    validator = Draft202012Validator(schema["$defs"]["create_corpus"])
    result = await server.call_tool(confirm["name"], confirm["arguments"])
    assert calls[-1] == [*command, "--", "demo"]
    data = result.structuredContent
    assert not result.isError and data["import_status"] == status
    assert "next_call" not in data and receipt.items() <= data.items()
    assert json.loads(result.content[0].text) == data
    validator.validate(data)


@pytest.mark.skipif(os.name == "nt", reason="Creating directory links can require privileges")
async def test_folder_replaced_by_a_link_after_preview(tmp_path: Path) -> None:
    folder = tmp_path / "manuals"
    folder.mkdir()
    (folder / "notes.txt").write_text("Level the gauge.")
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "chatty.cli", "mcp", "--allow-writes", "--allow-folder", str(folder)],
        env=dict(os.environ),
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as client:
        await client.initialize()
        request = {"corpus": "demo", "from_folder": str(folder.resolve())}
        assert not (await client.call_tool("create_corpus", request)).isError
        other = tmp_path / "elsewhere"
        folder.rename(other)
        folder.symlink_to(other, target_is_directory=True)
        for yes in (False, True):
            denied = await client.call_tool("create_corpus", {**request, "yes": yes})
            assert denied.isError and denied.structuredContent
            assert denied.structuredContent["error"]["code"] == "folder_not_allowed"
            assert "next_call" not in denied.structuredContent
        assert not cli("corpus", "list", "--json")["corpora"]


async def test_desktop_extension_starts_the_read_only_server(tmp_path: Path) -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("The desktop extension launcher requires Node.js")
    folder = Path(__file__).resolve().parents[1] / "integrations"
    with ZipFile(folder / "chatty.mcpb") as bundle:
        assert sorted(bundle.namelist()) == ["manifest.json", "server.cjs"]
        for name in bundle.namelist():
            assert bundle.read(name) == (folder / "desktop" / name).read_bytes()
            bundle.extract(name, tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_bytes())
    command = Path(sys.executable).with_name("chatty.exe" if os.name == "nt" else "chatty")
    params = StdioServerParameters(
        command=node,
        args=[str(tmp_path / manifest["server"]["entry_point"]), str(command)],
        env=dict(os.environ),
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as client:
        await client.initialize()
        names = {tool.name for tool in (await client.list_tools()).tools}
        assert "retrieve" in names and not names & {"delete_corpus", "ask"}
