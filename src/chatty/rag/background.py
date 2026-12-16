"""Run a local index job and acknowledge it when its exact passages are committed."""

from __future__ import annotations

import json
import os
import socket
import sqlite3
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from typing import Any

from chatty.corpora.registry import _write_json_atomic, open_readonly_db
from chatty.rag.litkit_provider import database_path


def read_job(workspace: Path) -> dict[str, Any]:
    from chatty.hpc import collection_state

    try:
        job: dict[str, Any] = json.loads((workspace / "job_status.json").read_bytes())
    except (OSError, ValueError):
        job = {}
    if not isinstance(job, dict) or job.get("executor") != "local":
        job = {}
    job = collection_state(workspace, job)
    if (
        job.get("executor") == "local"
        and job.get("state") in {"importing", "building"}
        and job.get("host") == socket.gethostname()
    ):
        pid = job.get("pid")
        if isinstance(pid, int) and 0 < pid < 2**31 and not _running(pid):
            job["state"] = "interrupted"
    return job


def _running(pid: int) -> bool:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = wintypes.HANDLE
        handle = kernel.OpenProcess(0x100000, False, pid)  # SYNCHRONIZE
        if not handle:
            return ctypes.get_last_error() != 87  # ERROR_INVALID_PARAMETER for a missing PID
        try:
            return int(kernel.WaitForSingleObject(wintypes.HANDLE(handle), 0)) != 0
        finally:
            kernel.CloseHandle(wintypes.HANDLE(handle))
    try:
        # The supervisor starts a new session. An orphaned engine can still
        # mutate the workspace until the last member of its group exits.
        os.killpg(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def _contain_windows_children() -> None:
    """Terminate engine descendants if Windows terminates the detached supervisor."""
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    class BasicLimits(ctypes.Structure):
        _fields_ = [
            ("process_time", ctypes.c_int64),
            ("job_time", ctypes.c_int64),
            ("flags", wintypes.DWORD),
            ("min_working_set", ctypes.c_size_t),
            ("max_working_set", ctypes.c_size_t),
            ("active_processes", wintypes.DWORD),
            ("affinity", ctypes.c_size_t),
            ("priority", wintypes.DWORD),
            ("scheduling", wintypes.DWORD),
        ]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("basic", BasicLimits),
            ("io_counters", ctypes.c_uint64 * 6),
            ("memory_limits_and_peaks", ctypes.c_size_t * 4),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
    ]
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.CreateJobObjectW(None, None)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    limits = ExtendedLimits()
    limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not kernel.SetInformationJobObject(
        handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)
    ) or not kernel.AssignProcessToJobObject(handle, kernel.GetCurrentProcess()):
        error = ctypes.WinError(ctypes.get_last_error())
        kernel.CloseHandle(handle)
        raise error
    # Keep the sole, non-inheritable handle until the OS closes it at process exit.


class BackgroundJob:
    def __init__(self, workspace: Path, reply: Path | None, job_id: str) -> None:
        self.workspace = workspace
        self.reply = reply
        self.path = workspace / "job_status.json"
        self.status: dict[str, Any] = {
            "job_id": job_id,
            "executor": "local",
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "state": "importing",
            "exact_ready": False,
        }
        self.stop = Event()
        self.monitor: Thread | None = None

    def _counts(self) -> None:
        with closing(open_readonly_db(database_path(self.workspace))) as db:
            papers, chunks, done = db.execute(
                "SELECT (SELECT count(*) FROM papers), count(*), coalesce(sum(in_index=1),0) FROM chunks"
            ).fetchone()
        self.status.update(papers=papers, chunks=chunks, done=done, total=chunks)

    def _poll(self) -> None:
        while not self.stop.wait(5):
            try:
                self._counts()
                _write_json_atomic(self.path, self.status)
            except (OSError, sqlite3.Error):
                continue

    def ready(self, added: int) -> None:
        self._counts()
        if not self.status["chunks"]:
            raise RuntimeError("The import produced no exact-search passages.")
        self.status.update(state="building", exact_ready=True, added=added)
        _write_json_atomic(self.path, self.status)
        if self.reply is not None and self.reply.parent.exists():
            _write_json_atomic(self.reply, self.status)
        self.monitor = Thread(target=self._poll, daemon=True)
        self.monitor.start()

    @contextmanager
    def track(self) -> Iterator[None]:
        previous = read_job(self.workspace)
        if previous.get("exact_ready") and previous.get("state") in {
            "building",
            "interrupted",
            "failed",
        }:
            self.status["exact_ready"] = True
        _write_json_atomic(self.path, self.status)
        try:
            yield
        except BaseException as exc:
            self.stop.set()
            if self.monitor:
                self.monitor.join()
            self.status.update(state="failed", message=str(exc))
            _write_json_atomic(self.path, self.status)
            raise
        else:
            self.stop.set()
            if self.monitor:
                self.monitor.join()
            self._counts()
            self.status.update(state="complete")
            _write_json_atomic(self.path, self.status)


def start(
    source: Path,
    workspace: Path,
    *,
    pdf_backend: str | None,
    ocr_engine: str | None,
    ocr: str | None = None,
    update: bool,
    jats: bool = False,
) -> dict[str, Any]:
    job_id = uuid.uuid4().hex
    with TemporaryDirectory() as temp:
        reply = Path(temp) / "ready.json"
        args = {
            "source": str(source),
            "workspace": str(workspace),
            "pdf_backend": pdf_backend,
            "ocr_engine": ocr_engine,
            "ocr": ocr,
            "update": update,
            "jats": jats,
            "job_id": job_id,
            "reply": str(reply),
        }
        flags = 0
        if sys.platform == "win32":
            flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
        process = subprocess.Popen(
            [sys.executable, "-m", "chatty.rag.background", json.dumps(args)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=os.name != "nt",
            creationflags=flags,
        )
        while not reply.is_file():
            if process.poll() is not None and not reply.is_file():
                raise RuntimeError(
                    f"Index worker exited with status {process.returncode} before confirming the import."
                )
            time.sleep(0.1)
        if os.name != "nt":
            # A long-lived caller must reap the supervisor without blocking
            # the handoff. Otherwise its zombie keeps the process group alive
            # even after the last writer exits.
            Thread(target=process.wait, daemon=True).start()
        status: dict[str, Any] = json.loads(reply.read_bytes())
    if status.get("state") == "failed":
        if status.get("code") == "offline_mode":
            from chatty.rag.models import OfflineModeError

            raise OfflineModeError(status["message"])
        raise RuntimeError(status["message"])
    return status


def main(options: dict[str, Any]) -> None:
    from chatty.rag.indexing import index_documents
    from chatty.rag.models import OfflineModeError

    workspace = Path(options["workspace"])
    reply = Path(options["reply"])
    job = BackgroundJob(workspace, reply, options["job_id"])
    try:
        _contain_windows_children()
        index_documents(
            Path(options["source"]),
            workspace,
            pdf_backend=options["pdf_backend"],
            ocr_engine=options["ocr_engine"],
            ocr=options.get("ocr"),
            update=options["update"],
            jats=options.get("jats", False),
            report=lambda _message: None,
            job=job,
        )
    except Exception as exc:
        if reply.parent.exists() and not reply.exists():
            offline = isinstance(exc, OfflineModeError) or isinstance(
                exc.__cause__, OfflineModeError
            )
            _write_json_atomic(
                reply,
                {
                    "state": "failed",
                    "message": str(exc),
                    "code": "offline_mode" if offline else "index_failed",
                },
            )
        raise


if __name__ == "__main__":
    main(json.loads(sys.argv[1]))
