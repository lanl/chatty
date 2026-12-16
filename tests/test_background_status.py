"""Publish the last background status while a client is reading progress."""

import json
import os
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest

from chatty.corpora.registry import _write_json_atomic
from chatty.rag.background import BackgroundJob, read_job, start


@pytest.mark.skipif(os.name == "nt", reason="POSIX children need reaping after exit")
def test_starter_detects_a_supervisor_that_exits_after_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Keep the caller alive, as the in-process collection replay does. The
    # child confirms exact readiness and dies without publishing a final state.
    child = """
import json, os, sys, time
from pathlib import Path
from chatty.rag.background import BackgroundJob
args = json.loads(sys.argv[1])
root = Path(args["workspace"])
job = BackgroundJob(root, Path(args["reply"]), args["job_id"])
job._counts = lambda: job.status.update(papers=1, chunks=3, done=2, total=3)
job.ready(1)
deadline = time.monotonic() + 10
while not (root / "release").exists() and time.monotonic() < deadline:
    time.sleep(0.01)
os._exit(12)
"""
    popen = subprocess.Popen
    children: list[subprocess.Popen[bytes]] = []

    def launch(args: list[str], **options: Any) -> subprocess.Popen[bytes]:
        process = popen([sys.executable, "-c", child, args[-1]], **options)
        children.append(process)
        return process

    monkeypatch.setattr(subprocess, "Popen", launch)
    try:
        status = start(tmp_path, tmp_path, pdf_backend=None, ocr_engine=None, update=False)
        assert status["exact_ready"] and read_job(tmp_path)["state"] == "building"
        (tmp_path / "release").touch()
        deadline = time.monotonic() + 5
        while read_job(tmp_path)["state"] == "building" and time.monotonic() < deadline:
            time.sleep(0.05)
        assert read_job(tmp_path)["state"] == "interrupted"
    finally:
        (tmp_path / "release").touch()
        for process in children:
            process.wait(timeout=10)


@pytest.mark.parametrize("terminal", ["complete", "failed"])
def test_terminal_status_survives_an_overlapping_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, terminal: str
) -> None:
    job = BackgroundJob(tmp_path, None, "local-build")
    job.status.update(papers=1, chunks=2, total=2, done=0)
    monkeypatch.setattr(job, "_counts", lambda: None)
    replace = os.replace
    opened = False

    def replace_while_reading(source: Path, target: Path) -> None:
        nonlocal opened
        if target == job.path and job.status["state"] == terminal and not opened:
            # Overlap one real replace with the same kind of read as read_job.
            # Closing the handle on return or exception lets a retry succeed.
            with target.open("rb") as reader:
                assert json.load(reader)["state"] == "building"
                opened = True
                replace(source, target)
        else:
            replace(source, target)

    monkeypatch.setattr(os, "replace", replace_while_reading)
    expected = (
        pytest.raises(RuntimeError, match="index failed") if terminal == "failed" else nullcontext()
    )
    with expected, job.track():
        job.ready(1)
        if terminal == "failed":
            raise RuntimeError("index failed")
        job.status["done"] = 2
    assert opened
    report = read_job(tmp_path)
    assert report["state"] == terminal
    assert report["exact_ready"]
    assert report["done"] == (2 if terminal == "complete" else 0)
    assert not list(tmp_path.glob(".job_status.json.*.tmp"))


@pytest.mark.parametrize("winerror", [5, 32, None])
def test_status_replacement_has_a_bounded_wait_for_windows_readers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, winerror: int | None
) -> None:
    path = tmp_path / "job_status.json"
    original = {"state": "building"}
    _write_json_atomic(path, original)
    error = PermissionError("cannot replace")
    if winerror is not None:
        monkeypatch.setattr(error, "winerror", winerror, raising=False)
    delays: list[float] = []

    def blocked(source: Path, target: Path) -> None:
        assert json.loads(source.read_bytes())["state"] == "complete"
        assert json.loads(target.read_bytes()) == original
        raise error

    def pause(seconds: float) -> None:
        delays.append(seconds)
        assert len(delays) <= 10 and sum(delays) < 1

    monkeypatch.setattr(os, "replace", blocked)
    monkeypatch.setattr(time, "sleep", pause)
    with pytest.raises(PermissionError) as failure:
        _write_json_atomic(path, {"state": "complete"})
    assert failure.value is error
    assert bool(delays) == (winerror is not None)
    assert json.loads(path.read_bytes()) == original
    assert not list(tmp_path.glob(".job_status.json.*.tmp"))
