"""Exercise Chatty's scheduler CLI with private, local stand-ins for a cluster."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from chatty.cli import app

pytestmark = pytest.mark.skipif(os.name != "posix", reason="SLURM executes Bash jobs on Linux")


def test_submit_preview_status_and_scratch_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "notes with ' spaces.txt"
    source.write_text("rain gauge", encoding="utf-8")
    scratch = tmp_path / "local scratch"
    scratch.mkdir()
    site = tmp_path / "hpc.toml"
    site.write_text(
        "\n".join(
            [
                'executor = "slurm"',
                'partition = "gpu"',
                'account = "weather"',
                "offline = true",
                "gpus_per_node = 2",
                *(
                    f'{k} = "{tmp_path}/{k}"'
                    for k in (
                        "container_image",
                        "cdi_spec_dir",
                        "cuda_lib_a",
                        "cuda_lib_b",
                        "hf_cache",
                    )
                ),
                f'local_ssd = "{scratch}"',
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SLURM_UMASK", "0022")
    monkeypatch.setenv("CHATTY_HPC_CONFIG", str(site))
    monkeypatch.setenv("CHATTY_CORPORA_DIR", str(tmp_path / "corpora"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    for name, implementation in {
        "sbatch": 'test "$SLURM_UMASK" = 0077 || exit 31; cat > "$CAPTURE"; echo "906;snow"',
        "squeue": 'echo "906|RUNNING"',
        "sacct": 'echo "906|COMPLETED"; echo "906.batch|COMPLETED"',
        "ch-run": 'umask > "$MASK"; printf "%s\\n" "$@" > "$ARGS"; exit 19',
    }.items():
        program = tmp_path / name
        program.write_text("#!/bin/sh\n" + implementation + "\n", encoding="utf-8")
        program.chmod(0o700)
    for key in ("CAPTURE", "MASK", "ARGS"):
        monkeypatch.setenv(key, str(tmp_path / key))
    cli = CliRunner()
    created = cli.invoke(app, ["corpus", "create", "rain", "--json"])
    assert created.exit_code == 0, created.output
    workspace = Path(json.loads(created.stdout)["path"])
    command = ["index", str(source), "--corpus", "rain", "--rich", "--update", "--json"]
    preview = cli.invoke(app, [*command, "--dry-run"])
    assert preview.exit_code == 0, preview.output
    plan = json.loads(preview.stdout)
    # An MCP client previews and confirms in separate CLI processes.
    for seed in ("1", "2"):
        repeated = subprocess.check_output(
            [sys.executable, "-m", "chatty.cli", *command, "--dry-run"],
            env={**os.environ, "PYTHONHASHSEED": seed},
        )
        assert json.loads(repeated)["script"] == plan["script"]
    assert not (tmp_path / "state").exists() and not (tmp_path / "CAPTURE").exists()
    assert plan["resources"] == {
        "nodes": 1,
        "gpus_per_node": 2,
        "account": "weather",
        "partition": "gpu",
    }
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,2")
    submit = cli.invoke(app, command)
    assert submit.exit_code == 0, submit.output
    job = json.loads(submit.stdout)["job_id"]
    script = tmp_path / "CAPTURE"
    assert script.read_text() == plan["script"]
    assert subprocess.run(["/bin/bash", str(script)]).returncode == 19
    assert not list(scratch.iterdir()) and int((tmp_path / "MASK").read_text().strip(), 8) == 0o77
    args = (tmp_path / "ARGS").read_text().splitlines()
    assert "--set-env=CUDA_VISIBLE_DEVICES=0,2" in args
    assert "--set-env=CHATTY_SLURM_GPUS=2" in args
    assert args[args.index("index") + 1 :] == [str(source), "--rich", "--update", "--json"]
    assert (
        "--set-env=HF_HUB_OFFLINE=1" in args and "--set-env=TRANSFORMERS_USE_SAFE_TENSORS=1" in args
    )
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert subprocess.run(["/bin/bash", str(script)]).returncode == 19
    assert not any(
        "CUDA_VISIBLE_DEVICES" in arg for arg in (tmp_path / "ARGS").read_text().splitlines()
    )
    status_args = ["job", "status", job, "--json"]
    assert json.loads(cli.invoke(app, status_args).stdout)["state"] == "RUNNING"
    (tmp_path / "squeue").write_text("#!/bin/sh\nexit 0\n")
    (workspace / "sqlite").mkdir(exist_ok=True)
    (workspace / "sqlite/build_checkpoint.json").write_text('{"build_stream":{"rain.tar":1}}')
    result = cli.invoke(app, status_args)
    assert result.exit_code == 0, result.output
    status = json.loads(result.stdout)
    assert (
        status["state"] == "COMPLETED"
        and status["workspace_checkpoint"]["build_stream"]["rain.tar"] == 1
    )


def test_folder_build_uses_configured_scheduler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chatty import hpc

    folder = tmp_path / "source documents"
    folder.mkdir()
    (folder / "note.txt").write_text("Check the straight edge.")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    site = hpc.Profile(
        executor="slurm",
        partition="gpu",
        container_image="/site/image",
        hf_cache="/site/cache",
        local_ssd="/site/scratch",
        cdi_spec_dir="/site/cdi",
        cuda_lib_a="/site/cuda-a",
        cuda_lib_b="/site/cuda-b",
    )
    monkeypatch.setattr(hpc, "profile", lambda: site)
    cli = CliRunner()
    args = ["corpus", "create", "manuals", "--from-folder", str(folder), "--json", "--provenance"]
    preview = cli.invoke(app, [*args, "--dry-run"])
    assert preview.exit_code == 0, preview.output
    plan = json.loads(preview.stdout)
    assert plan["dry_run"] and not Path(plan["path"]).exists()

    def submit(args: list[str], script: str) -> str:
        assert args == plan["command"] and script == plan["script"]
        return "142"

    monkeypatch.setattr(hpc, "_command", submit)
    submitted = cli.invoke(app, args)
    assert submitted.exit_code == 0, submitted.output
    receipt = json.loads(submitted.stdout)
    assert receipt["job_id"] == "142" and receipt["state"] == "submitted"
    assert "documents" not in receipt["provenance"]
    assert Path(receipt["path"]).is_dir() and "modes" not in receipt


def test_reconcile_completed_hold_and_later_local_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chatty import hpc
    from chatty.corpora.registry import _write_json_atomic
    from chatty.rag.background import read_job

    ticket = tmp_path / "sources/slurm-index.json"
    progress = tmp_path / "job_status.json"
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(hpc, "scheduler_state", lambda _job: "COMPLETED")
    _write_json_atomic(
        ticket, {"job_id": "111", "run": "one", "operation": "op", "released": False}
    )
    assert read_job(tmp_path)["state"] == "interrupted"
    _write_json_atomic(progress, {"job_id": "one", "executor": "local", "state": "complete"})
    result = hpc.collection_submission(hpc.Profile(), tmp_path, "op", dry_run=False)
    assert result["state"] == "complete" and result["job_id"] == "111"
    assert hpc.collection_ticket(tmp_path)["released"]
    assert (tmp_path / "state/chatty/jobs/111.json").is_file()
    for state in ("building", "complete", "failed"):
        _write_json_atomic(progress, {"job_id": "later", "executor": "local", "state": state})
        current = read_job(tmp_path)
        assert current["job_id"] == "later" and current["state"] == state


def test_collection_worker_reports_index_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path.resolve()
    monkeypatch.setenv("CHATTY_RAG_WORKSPACE", str(workspace))
    monkeypatch.setattr("chatty.hpc.collection_ticket", lambda _path: {"run": "ticket"})
    summary = {"papers": 1, "chunks": 4, "added": 1}
    monkeypatch.setattr("chatty.cli.index_documents", lambda *_args, **_kwargs: summary)
    source = workspace / "sources/valid"
    source.mkdir(parents=True)
    result = CliRunner().invoke(
        app, ["index", str(source), "--collection-run", "ticket", "--update", "--json"]
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["response_schema_version"] == 1
    assert report["workspace"] == str(workspace)
    assert report.items() >= summary.items()
