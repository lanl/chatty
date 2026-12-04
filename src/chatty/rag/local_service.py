"""A per-user, idle-expiring semantic worker. Query payloads stay in memory."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import socket
import stat
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

from chatty.rag.semantic_engine import Engine

_IDLE_SECONDS = 60
_MAX_FRAME = 64 * 1024 * 1024


def _directory() -> Path:
    # Keep the rendezvous outside even a shared or read-only corpus.
    if os.name == "nt":
        parent = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData/Local")
    else:
        parent = Path(os.environ.get("XDG_RUNTIME_DIR") or Path.home() / ".cache")
    path = parent / "chatty-workers"
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or (
        os.name != "nt" and (info.st_uid != os.getuid() or info.st_mode & 0o077)
    ):
        raise OSError("Worker directory is not private")
    return path


def _generation(workspace: Path, db: Path) -> list[tuple[int, int, int, int] | None]:
    result: list[tuple[int, int, int, int] | None] = []
    for path in (
        workspace / "indices/papers.faiss",
        workspace / "indices/chunks.faiss",
        db,
        Path(str(db) + "-wal"),
        workspace / "config.toml",
    ):
        try:
            st = path.stat()
            result.append((st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns))
        except FileNotFoundError:
            result.append(None)
    return result


def _endpoint(workspace: Path, db: Path, env: dict[str, str]) -> Path:
    options = {
        k: v
        for k, v in env.items()
        if k.startswith(
            (
                "LITKIT_",
                "HF_",
                "TRANSFORMERS_",
                "OMP_",
                "CUDA_",
                "TORCH_",
                "PYTORCH_",
                "MKL_",
                "KMP_",
                "OPENBLAS_",
                "VECLIB_",
                "BLIS_",
                "NUMEXPR_",
            )
        )
        or k in {"PYTHONPATH", "VIRTUAL_ENV"}
    }
    revision = [
        Path(__file__).stat().st_mtime_ns,
        Path(__file__).with_name("semantic_engine.py").stat().st_mtime_ns,
    ]
    key = json.dumps([sys.executable, str(workspace), str(db), options, revision], sort_keys=True)
    return _directory() / (hashlib.sha256(key.encode()).hexdigest()[:32] + ".json")


def _remaining(deadline: float) -> float:
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("Worker request exceeded its deadline")
    return seconds


def _read(conn: socket.socket, size: int, deadline: float) -> bytes:
    parts = bytearray()
    while len(parts) < size:
        conn.settimeout(_remaining(deadline))
        part = conn.recv(min(size - len(parts), 65536))
        if not part:
            raise EOFError("Truncated worker response")
        parts.extend(part)
    return bytes(parts)


def _frame(conn: socket.socket, deadline: float) -> dict[str, Any]:
    size = int.from_bytes(_read(conn, 4, deadline), "big")
    if size > _MAX_FRAME:
        raise ValueError("Worker frame exceeds limit")
    result = json.loads(_read(conn, size, deadline))
    if not isinstance(result, dict):
        raise ValueError("Expected worker object")
    return result


def _send(conn: socket.socket, payload: dict[str, Any]) -> None:
    data = json.dumps(payload).encode()
    if len(data) > _MAX_FRAME:
        raise ValueError("Worker frame exceeds limit")
    conn.sendall(len(data).to_bytes(4, "big") + data)


def _exchange(path: Path, request: dict[str, Any], deadline: float) -> dict[str, Any]:
    endpoint = json.loads(path.read_bytes())
    key = bytes.fromhex(endpoint["key"])
    try:
        channel = socket.create_connection(("127.0.0.1", endpoint["port"]), timeout=0.5)
    except TimeoutError as exc:
        raise ConnectionError("Worker unavailable") from exc
    with channel as conn:
        conn.settimeout(_remaining(deadline))
        nonce = secrets.token_bytes(32)
        conn.sendall(nonce)
        challenge = _read(conn, 32, deadline)
        signature = _read(conn, 32, deadline)
        if not hmac.compare_digest(
            signature, hmac.digest(key, b"worker" + nonce + challenge, "sha256")
        ):
            raise ValueError("Unrecognized worker")
        conn.settimeout(_remaining(deadline))
        conn.sendall(hmac.digest(key, b"client" + nonce + challenge, "sha256"))
        _send(conn, request)
        return _frame(conn, deadline)


def query_worker(
    workspace: Path,
    db: Path,
    top_papers: int,
    top_chunks: int,
    request: dict[str, Any],
    timeout: int,
    env: dict[str, str],
) -> subprocess.CompletedProcess[str] | None:
    setting = env.get("CHATTY_RETRIEVAL_SERVICE", "").strip().lower()
    if setting in {"0", "off", "false", "no"}:
        return None
    workspace, db = workspace.resolve(), db.resolve()
    cache = env.get("HF_HOME")
    if (
        sys.platform == "win32"
        and cache
        and setting not in {"1", "on", "true", "yes"}
        and Path(cache).expanduser().resolve().is_relative_to(workspace)
    ):
        # Windows cannot remove corpus-owned weights while a warm model maps them.
        return None
    if "PYTHONPATH" in env:
        env = {
            **env,
            "PYTHONPATH": os.pathsep.join(
                str(Path(part or ".").resolve()) for part in env["PYTHONPATH"].split(os.pathsep)
            ),
        }
    try:
        if not (workspace / "indices/papers.faiss").stat().st_size:
            return None
        request_deadline = time.monotonic() + timeout
        path = _endpoint(workspace, db, env)
        message = {"request": request, "top_papers": top_papers, "top_chunks": top_chunks}
        try:
            result = _exchange(path, message, request_deadline)
        except (ConnectionRefusedError, FileNotFoundError, EOFError):
            # The detached workers arbitrate simultaneous cold starts with one file lock.
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "chatty.rag.local_service",
                    str(path),
                    str(workspace),
                    str(db),
                ],
                env=env,
                # A Windows venv launcher may remain alive alongside the real
                # interpreter. Give both a stable working directory at creation.
                cwd=Path(sys.executable).anchor,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                start_new_session=os.name != "nt",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            deadline = time.monotonic() + 2
            while True:
                try:
                    result = _exchange(path, message, request_deadline)
                    break
                except (ConnectionRefusedError, FileNotFoundError, EOFError):
                    if process.poll() not in (None, 0) or time.monotonic() >= deadline:
                        return None
                    time.sleep(0.04)
        if result.get("restart"):
            return None
        if "error" in result:
            return subprocess.CompletedProcess(["local retrieval"], 1, "", json.dumps(result))
        return subprocess.CompletedProcess(["local retrieval"], 0, json.dumps(result), "")
    except TimeoutError as exc:
        raise subprocess.TimeoutExpired("local retrieval", timeout) from exc
    except (OSError, ValueError, KeyError, EOFError):
        return None


def _serve(endpoint: Path, workspace: Path, db: Path) -> None:
    from filelock import FileLock, Timeout

    lock = FileLock(str(endpoint.with_suffix(".lock")), timeout=0)
    try:
        lock.acquire()
    except Timeout:
        return
    try:
        generation = _generation(workspace, db)
        engine = None
        key = secrets.token_bytes(32)
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(16)
            temp = endpoint.with_suffix(".tmp")
            with temp.open("w", encoding="utf-8") as dest:
                json.dump({"port": listener.getsockname()[1], "key": key.hex()}, dest)
            temp.replace(endpoint)
            deadline = time.monotonic() + _IDLE_SECONDS
            while time.monotonic() < deadline:
                listener.settimeout(max(0.01, deadline - time.monotonic()))
                try:
                    conn, _ = listener.accept()
                except TimeoutError:
                    return
                with conn:
                    handshake_deadline = time.monotonic() + 2
                    try:
                        nonce = _read(conn, 32, handshake_deadline)
                        challenge = secrets.token_bytes(32)
                        conn.sendall(
                            challenge + hmac.digest(key, b"worker" + nonce + challenge, "sha256")
                        )
                        if not hmac.compare_digest(
                            _read(conn, 32, handshake_deadline),
                            hmac.digest(key, b"client" + nonce + challenge, "sha256"),
                        ):
                            continue
                        data = _frame(conn, handshake_deadline)
                        if generation != _generation(workspace, db):
                            _send(conn, {"restart": True})
                            return
                        try:
                            if engine is None:
                                engine = Engine(str(workspace), str(db), keep_models=True)
                            result = engine.query(
                                data["request"], data["top_papers"], data["top_chunks"]
                            )
                        except Exception as exc:
                            _send(conn, {"error": str(exc)})
                            return
                        if generation != _generation(workspace, db):
                            _send(conn, {"restart": True})
                            return
                        _send(conn, result)
                        deadline = time.monotonic() + _IDLE_SECONDS
                    except (EOFError, ValueError, OSError, KeyError):
                        continue
    finally:
        with suppress(FileNotFoundError):
            endpoint.unlink()
        lock.release()


if __name__ == "__main__":
    _serve(*(Path(a) for a in sys.argv[1:4]))
