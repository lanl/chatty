"""Fallback and isolation contracts for model reuse across CLI processes."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from chatty.rag import local_service


def test_worker_connection_timeout_falls_back_but_response_timeout_is_final(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    workspace = tmp_path / "workspace"
    (workspace / "indices").mkdir(parents=True)
    (workspace / "indices/papers.faiss").write_bytes(b"index")
    db = workspace / "litkit.sqlite"
    env = dict(os.environ)
    endpoint = local_service._endpoint(workspace, db, env)
    endpoint.write_text(json.dumps({"port": 1, "key": "ff" * 32}), encoding="utf-8")
    with patch("socket.create_connection", side_effect=TimeoutError):
        assert local_service.query_worker(workspace, db, 1, 1, {}, 20, env) is None
    with (
        patch.object(local_service, "_exchange", side_effect=TimeoutError),
        pytest.raises(subprocess.TimeoutExpired),
    ):
        local_service.query_worker(workspace, db, 1, 1, {}, 20, env)
    assert local_service._endpoint(workspace, db, {**env, "MKL_NUM_THREADS": "7"}) != endpoint
    assert (
        local_service._endpoint(workspace, db, {**env, "PYTORCH_ENABLE_MPS_FALLBACK": "1"})
        != endpoint
    )


def test_spawn_releases_callers_directory_before_starting_the_venv_launcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    (tmp_path / "indices").mkdir()
    (tmp_path / "indices/papers.faiss").write_bytes(b"index")
    env = {**os.environ, "PYTHONPATH": "plugins"}
    with (
        patch.object(
            local_service, "_exchange", side_effect=[FileNotFoundError(), {"paper_ids": []}]
        ),
        patch.object(subprocess, "Popen") as spawn,
    ):
        assert local_service.query_worker(tmp_path, tmp_path / "db", 1, 1, {}, 20, env) is not None
    assert spawn.call_args.kwargs["cwd"] == Path(sys.executable).anchor
    assert spawn.call_args.kwargs["env"]["PYTHONPATH"] == str(tmp_path / "plugins")


def test_windows_releases_corpus_owned_models_after_query(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    workspace = tmp_path / "corpus"
    (workspace / "indices").mkdir(parents=True)
    (workspace / "indices/papers.faiss").write_bytes(b"index")

    def uses_worker(env: dict[str, str]) -> bool:
        return (
            local_service.query_worker(workspace, workspace / "db", 1, 1, {}, 20, env) is not None
        )

    with patch.object(local_service, "_exchange", return_value={"paper_ids": []}) as exchange:
        owned = {"HF_HOME": str(workspace / "hf_cache")}
        assert not uses_worker(owned)
        exchange.assert_not_called()
        shared = {"HF_HOME": str(tmp_path / "shared-cache")}
        assert uses_worker(shared)
        assert uses_worker({**owned, "CHATTY_RETRIEVAL_SERVICE": "1"})
