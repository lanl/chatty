"""Run the laptop guide's code blocks with the installed commands, outside the checkout."""

import argparse
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import xml.etree.ElementTree as ET
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory


def run_commands(section: str, cwd: Path, env: dict[str, str], *, advanced: bool = False) -> str:
    windows = sys.platform == "win32"
    shell = "powershell" if windows else "bash"
    blocks = re.findall(r"^```(\w+)\n(.*?)^```$", section, re.M | re.S)
    lines = [line for lang, code in blocks if lang in (shell, "sh") for line in code.splitlines()]
    assert lines, "Expected executable commands in the quickstart section"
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
    return output


def check(workspace: Path, *, advanced: bool = False) -> None:
    guide = (Path(__file__).resolve().parents[1] / "docs/laptop-quickstart.md").read_text("utf-8")
    sections = {
        section.split("\n", 1)[0]: section.split("\n", 1)[1] for section in guide.split("\n## ")[1:]
    }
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
        output = run_commands(sections["Advanced / Custom Pipelines"], cwd, env, advanced=True)
    else:
        with TemporaryDirectory(dir=cwd) as tmp:
            first_hour = Path(tmp)
            env["CHATTY_CORPORA_DIR"] = str(first_hour / "named corpora")
            cold = {**env, "HF_HOME": str(first_hour / "empty model cache"), "HF_HUB_OFFLINE": "1"}
            first = run_commands(sections["Find a passage offline"], first_hour, cold)
            corpus = Path(env["CHATTY_CORPORA_DIR"]) / "demo"
            assert str(corpus) in first
            assert (
                "gosling-los-alamos-excerpt.pdf, p. 26" in first
                and "used hotplates instead" in first
            )
            assert (corpus / "sources/gosling-los-alamos-excerpt.pdf").is_file()
            assert not Path(cold["HF_HOME"]).exists()
            output = run_commands(sections["Rebuild the demo with OCR"], cwd, env)
            papers = first_hour / "papers"
            papers.mkdir()
            shutil.copy2(corpus / "sources/gosling-los-alamos-excerpt.pdf", papers)
            own = run_commands(sections["Index your own folder"], first_hour, env)
            assert "1 document, 45 searchable passages (1 new source document)." in own
            assert 'chatty retrieve "your question" --corpus my-papers' in own
    if advanced:
        archives = list((workspace / "example/tars").glob("*.tar.gz"))
        assert len(archives) == 2
        assert "allenai/specter2_base: missing or incomplete" in output
        assert "sentence-transformers/all-mpnet-base-v2: missing or incomplete" in output
        assert "All checks passed." in output
    else:
        archives = list((workspace / "tars/chatty").glob("batch-*/documents.tar"))
        assert len(archives) == 1
        assert "2 new source documents" in output
        assert "searchable passages" in output
    assert "70 OCR pages via tesseract" in output, output
    members = []
    for path in archives:
        with tarfile.open(path) as archive:
            members.extend(archive.getnames())
            for member in archive:
                if member.name == "truslow-project-y-excerpt.pdf.xml":
                    stream = archive.extractfile(member)
                    assert stream is not None
                    with stream:
                        pages = ET.parse(stream).findall(".//sec[@sec-type='page']")
                    assert [p.get("id") for p in pages] == [f"page-{n}" for n in range(1, 71)]
    assert sorted(members) == [
        "gosling-los-alamos-excerpt.pdf.xml",
        "truslow-project-y-excerpt.pdf.xml",
    ]
    assert (workspace / "indices/papers.faiss").is_file(), workspace
    assert (workspace / "indices/chunks.faiss").is_file(), workspace
    assert re.search(
        r"gosling-los-alamos-excerpt\.pdf, p\. 26 \[chunk \d+\]\r?\n[^\r\n]*used hotplates instead",
        output,
        re.MULTILINE,
    ), output
    retrieved = subprocess.check_output(
        ["chatty", "retrieve", '"ice skating pond"', "--mode", "exact", "--json"],
        cwd=cwd,
        env=env,
        timeout=60,
    )
    hit = json.loads(retrieved)["results"][0]
    assert hit["handle"] == "file:truslow-project-y-excerpt.pdf#p:59", hit
    assert "Camps Hamilton and May" in hit["text"], hit

    if not advanced:
        # Append a file that sorts before all the previous inputs and retry.
        # The two history PDFs must keep their paper IDs across both builds.
        database = workspace / "sqlite/litkit.sqlite3"

        def paper_ids() -> dict[str, int]:
            with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
                return dict(db.execute("SELECT source_path, id FROM papers ORDER BY id"))

        before = paper_ids()
        documents = workspace / "example/los-alamos"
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
            assert set(after) == {*before, "a-new.txt"} and len(after) == 3, after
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
