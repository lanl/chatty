"""Run the laptop guide's code blocks with the installed commands, outside the checkout."""

import argparse
import json
import os
import re
import sqlite3
import subprocess
import sys
import tarfile
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory


def check(workspace: Path, *, advanced: bool = False) -> None:
    guide = (Path(__file__).resolve().parents[1] / "docs/laptop-quickstart.md").read_text("utf-8")
    primary, custom = guide.split("## Advanced / Custom Pipelines\n")
    windows = sys.platform == "win32"
    shell = "powershell" if windows else "bash"
    blocks = re.findall(r"^```(\w+)\n(.*?)^```$", custom if advanced else primary, re.M | re.S)
    lines = [line for lang, code in blocks if lang in (shell, "sh") for line in code.splitlines()]
    cwd = workspace.parent
    assert not workspace.exists(), f"Expected a new workspace: {workspace}"
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("OPENAI_", "CHATTY_", "LITKIT_", "HF_", "HUGGING_FACE_"))
        and key not in {"API_KEY", "BASE_URL", "RAG_WORKSPACE"}
    }
    # Exercise an explicit config and a non-ASCII name in an ordinary Windows pipe.
    config = cwd / "profile.toml"
    config.write_text(
        f"rag_workspace = {json.dumps(str(workspace), ensure_ascii=False)}\n"
        "rag_top_papers = 2\nrag_top_chunks = 1\n",
        encoding="utf-8",
    )
    env["CHATTY_CONFIG"] = str(config)
    if advanced:
        # Isolate the model cache for cold-cache assertions in --advanced mode.
        env["HF_HOME"] = str(workspace / "hf_cache")
    if windows:
        # PowerShell 5.1 pipes use a legacy code page unless both ends select UTF-8.
        # In the advanced flow the guide itself must set this for its workspace pipe.
        if advanced:
            env.pop("PYTHONIOENCODING", None)
        else:
            env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "0"
        script = cwd / "quickstart.ps1"
        commands = (
            [] if advanced else ["[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)"]
        )
        for line in lines:
            commands.append(line)
            if line.startswith(("chatty ", "text-fetch ", "litkit ", "$workspace = chatty")):
                commands.append("if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }")
        script.write_text("\n".join(commands), encoding="utf-8-sig")
        command = [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script),
        ]
    else:
        command = ["/bin/bash", "-ec", "\n".join(lines)]
    result = subprocess.run(command, cwd=cwd, env=env, stdout=subprocess.PIPE, timeout=900)
    output = result.stdout.decode("utf-8")
    sys.stdout.buffer.write(result.stdout)
    sys.stdout.flush()
    result.check_returncode()
    if advanced:
        archive_path = workspace / "example/tars/sample.tar.gz"
        assert "allenai/specter2_base: missing or incomplete" in output
        assert "sentence-transformers/all-mpnet-base-v2: missing or incomplete" in output
        assert "All checks passed." in output
    else:
        (archive_path,) = (workspace / "tars/chatty").glob("batch-*/documents.tar")
        assert "3 new source documents" in output
        assert "searchable passages" in output
    with tarfile.open(archive_path) as archive:
        assert set(archive.getnames()) == {
            "cedar.md.xml",
            "logbook.txt.xml",
            "manuals/gauge.pdf.xml",
        }
    assert (workspace / "indices/papers.faiss").is_file(), workspace
    assert (workspace / "indices/chunks.faiss").is_file(), workspace
    assert re.search(
        r"^Rain gauge setup · manuals/gauge\.pdf, p\. 2 \[chunk \d+\]\r?\nLevel the base\.\r?$",
        output,
        re.MULTILINE,
    ), output

    if not advanced:
        # Append a file that sorts before all the previous inputs and retry.
        # The first three paper IDs and PDF citation must survive both builds.
        database = workspace / "sqlite/litkit.sqlite3"

        def paper_ids() -> dict[str, int]:
            with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
                return dict(db.execute("SELECT source_path, id FROM papers ORDER BY id"))

        before = paper_ids()
        documents = workspace / "example/documents"
        (documents / "a-new.txt").write_text(
            "The blue observatory opens at sunset.", encoding="utf-8"
        )
        for expected in (1, 0):
            update = subprocess.run(
                ["chatty", "index", str(documents), "--update"],
                cwd=cwd,
                env={**env, "HF_HUB_OFFLINE": "1"},
                capture_output=True,
                encoding="utf-8",
                timeout=300,
            )
            assert update.returncode == 0, (update.stdout, update.stderr)
            assert f"{expected} new source document" in update.stdout, update.stdout
            after = paper_ids()
            assert set(after) == {*before, "a-new.txt"} and len(after) == 4, after
            assert all(after[name] == rowid for name, rowid in before.items())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("workspace", nargs="?", type=Path)
    parser.add_argument("--advanced", action="store_true", help="Exercise the standalone CLIs.")
    args = parser.parse_args()
    if args.workspace:
        check(args.workspace.resolve(), advanced=args.advanced)
    else:
        with TemporaryDirectory() as temp:
            check(Path(temp).resolve() / "研究 field notes", advanced=args.advanced)
