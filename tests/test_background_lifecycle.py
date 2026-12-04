"""A stopped supervisor must not expose a live writer to recovery or deletion."""

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from chatty.rag.background import _running, read_job


def test_worker_group_survives_or_stops_as_a_unit(tmp_path: Path) -> None:
    child_code = """
import os, sys, time
from pathlib import Path
root = Path(sys.argv[1])
(root / "started").write_text(str(os.getpid()), encoding="ascii")
while not (root / "release").exists():
    time.sleep(0.05)
"""
    supervisor_code = """
import subprocess, sys
from chatty.rag.background import _contain_windows_children
_contain_windows_children()
subprocess.run([sys.executable, "-c", sys.argv[1], sys.argv[2]], check=True)
"""
    supervisor = subprocess.Popen(
        [sys.executable, "-c", supervisor_code, child_code, str(tmp_path)],
        start_new_session=os.name != "nt",
    )
    (tmp_path / "job_status.json").write_text(
        json.dumps(
            {
                "executor": "local",
                "host": socket.gethostname(),
                "pid": supervisor.pid,
                "state": "building",
            }
        ),
        encoding="utf-8",
    )
    try:
        deadline = time.monotonic() + 15
        while not (tmp_path / "started").is_file() or not (tmp_path / "started").stat().st_size:
            assert supervisor.poll() is None and time.monotonic() < deadline
            time.sleep(0.05)
        supervisor.kill()
        supervisor.wait(timeout=10)
        if os.name != "nt":
            assert read_job(tmp_path)["state"] == "building"
        else:
            child = int((tmp_path / "started").read_text(encoding="ascii"))
            deadline = time.monotonic() + 10
            while _running(child):
                assert time.monotonic() < deadline
                time.sleep(0.05)
    finally:
        (tmp_path / "release").touch()
        if supervisor.poll() is None:
            supervisor.kill()
        supervisor.wait(timeout=10)
    deadline = time.monotonic() + 10
    while read_job(tmp_path)["state"] != "interrupted":
        assert time.monotonic() < deadline
        time.sleep(0.05)


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        test_worker_group_survives_or_stops_as_a_unit(Path(directory))
