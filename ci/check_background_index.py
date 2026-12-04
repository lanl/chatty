"""Check that an installed worker publishes searchable text and resumes a failed vector job."""

import json
import os
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any


def run(env: dict[str, str], *args: str) -> dict[str, Any]:
    data = json.loads(subprocess.check_output(["chatty", *args, "--json"], env=env, timeout=180))
    assert isinstance(data, dict)
    return data


def wait(workspace: Path, expected: str) -> dict[str, Any]:
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        job = json.loads((workspace / "job_status.json").read_bytes())
        if job["state"] in {"complete", "failed"}:
            assert job["state"] == expected, job
            assert isinstance(job, dict)
            return job
        time.sleep(0.2)
    raise AssertionError("Background worker did not finish")


def check(root: Path) -> None:
    source = root / "field-notes.txt"
    source.write_text(
        "Level the rain gauge base before recording the first reading.", encoding="utf-8"
    )
    env = {**os.environ, "CHATTY_CORPORA_DIR": str(root / "corpora"), "HF_HUB_OFFLINE": "1"}
    cold = {**env, "HF_HOME": str(root / "empty-cache")}
    workspace = Path(run(env, "corpus", "create", "gauges")["path"])
    index = ["index", str(source), "--rich", "--background", "--corpus", "gauges"]
    announced = run(cold, *index)
    assert announced["exact_ready"] and announced["papers"] == announced["added"] == 1
    failed = wait(workspace, "failed")
    assert failed["job_id"] == announced["job_id"] and failed["exact_ready"], failed
    hits = run(cold, "retrieve", "rain gauge", "--corpus", "gauges", "--mode", "hybrid")
    assert (
        hits["effective_mode"] == "exact"
        and hits["warnings"]
        and "Level the rain gauge" in hits["results"][0]["text"]
    )
    restarted = run(env, *index)
    assert restarted["job_id"] != failed["job_id"] and restarted["added"] == 0
    completed = wait(workspace, "complete")
    status = run(env, "corpus", "status", "gauges")
    assert completed["done"] == completed["total"] == status["chunks_indexed"] > 0
    assert all(mode["state"] == "ready" for mode in status["modes"].values())
    hits = run(env, "retrieve", "rain gauge", "--corpus", "gauges", "--mode", "semantic")
    assert "Level the rain gauge" in hits["results"][0]["text"]


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        check(Path(tmp).resolve())
