"""Publish the last background status while a client is reading progress."""

import json
import os
from contextlib import nullcontext
from pathlib import Path

import pytest

from chatty.rag.background import BackgroundJob, read_job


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
