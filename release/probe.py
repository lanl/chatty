"""Run Chatty's installed entry point and load its LitKit retrieval imports in that Python."""

import asyncio
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import entry_points, version
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

# Check a fresh Torch import before LitKit can preload any other wheel's DLLs.
cpp_runtime = None
# Only the managed Windows installer supplies its own Visual C++ runtime.
if sys.platform == "win32" and "--venv" not in sys.argv:
    import ctypes
    from _winapi import GetModuleFileName

    get_module = ctypes.windll.kernel32.GetModuleHandleW
    get_module.restype = ctypes.c_void_p
    handle = get_module("msvcp140.dll")
    assert handle, "Torch did not load the Visual C++ runtime"
    cpp_runtime = GetModuleFileName(handle)
    assert Path(cpp_runtime).samefile(Path(sys.prefix) / "Library/bin/msvcp140.dll"), cpp_runtime

# Invoke the same callable as the generated chatty console script.
(entry,) = entry_points(group="console_scripts", name="chatty")
assert entry.dist and entry.dist.name in {"chatty", "chatty-cli"}
chatty_version = entry.dist.version
entry.load()(args=["--version"], standalone_mode=False)

import litkit.cli  # noqa: E402
from litkit.cli import deps, get_chunks, search_chunks_constrained, shortlist_papers  # noqa: E402
from litkit.db import connect_db  # noqa: E402

import chatty  # noqa: E402

assert all(
    callable(f) for f in (get_chunks, search_chunks_constrained, shortlist_papers, connect_db)
)
assert deps().faiss_available
import faiss  # noqa: E402

assert torch.version.cuda is None
paths = {module.__name__: str(module.__file__) for module in (chatty, litkit, litkit.cli, faiss)}
for path in paths.values():
    assert Path(path).resolve().is_relative_to(Path(sys.prefix).resolve()), path


async def check_mcp() -> None:
    """Exercise the installed server and its packaged response schema without a model."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    with TemporaryDirectory() as tmp:
        env = {
            **os.environ,
            "CHATTY_CONFIG": str(Path(tmp) / "profile.toml"),
            "CHATTY_CORPORA_DIR": str(Path(tmp) / "corpora"),
            "HF_HUB_OFFLINE": "1",
        }
        Path(env["CHATTY_CONFIG"]).touch()
        cli = [sys.executable, "-I", "-m", "chatty.cli"]
        subprocess.run(
            [*cli, "corpus", "create", "Demo", "--example", "--json"],
            env=env,
            cwd=tmp,
            stdout=subprocess.PIPE,
            check=True,
            timeout=120,
        )
        params = StdioServerParameters(
            command=sys.executable, args=[*cli[1:], "mcp", "--corpus", "Demo"], env=env, cwd=tmp
        )
        async with stdio_client(params) as (read, write), ClientSession(read, write) as client:
            info = await client.initialize()
            assert info.serverInfo.version == chatty_version
            tools = (await client.list_tools()).tools
            assert all(t.outputSchema for t in tools)
            assert {t.name for t in tools} == {
                "list_corpora",
                "corpus_status",
                "search_papers",
                "retrieve",
                "context",
                "paper",
                "verify",
                "refs",
                "cited_by",
                "citation_graph",
            }
            denied = await client.call_tool("corpus_status", {"corpus": "demo"})
            assert denied.isError and denied.structuredContent
            assert denied.structuredContent["error"]["code"] == "corpus_not_allowed"
            result = await client.call_tool(
                "retrieve", {"corpus": "Demo", "query": "Black Beauties", "mode": "exact"}
            )
            assert not result.isError and result.structuredContent
            assert result.structuredContent["response_schema_version"] == 1
            handle = "file:gosling-los-alamos-excerpt.pdf#p:26"
            assert any(
                hit["handle"] == handle and "hotplates" in hit["text"]
                for hit in result.structuredContent["results"]
            )
            verified = await client.call_tool(
                "verify", {"corpus": "Demo", "handle": handle, "quote": "hotplates"}
            )
            assert not verified.isError and verified.structuredContent
            assert verified.structuredContent["ok"]


async def run_probe() -> None:
    async with asyncio.timeout(180):
        await check_mcp()


asyncio.run(run_probe())
print(
    json.dumps(
        {
            "executable": sys.executable,
            "base_prefix": sys.base_prefix,
            "python": platform.python_version(),
            "machine": platform.machine(),
            "modules": paths,
            "faiss_module_version": faiss.__version__,
            "faiss_cpu_distribution": version("faiss-cpu"),
            "torch": torch.__version__,
            "cpp_runtime": cpp_runtime,
            "mcp_stdio": "passed",
        }
    )
)
