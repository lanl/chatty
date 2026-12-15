"""Public commands used before a laptop user configures an LLM."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from typer.testing import CliRunner

from chatty.cli import app
from chatty.rag.models import EmbeddingModel

runner = CliRunner()


@pytest.mark.parametrize("outcome", ["interrupted", "complete", "failed", "timeout", "just_exited"])
def test_collection_wait_tracks_the_supervisor_and_reports_only_safe_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    import runpy
    import socket
    from unittest.mock import Mock

    from chatty.rag import background

    checker = Path(__file__).resolve().parents[1] / "ci/check_collection.py"
    wait = runpy.run_path(str(checker))["wait_for_vectors"]
    path = tmp_path / "job_status.json"
    job = {
        "executor": "local",
        "host": socket.gethostname(),
        "pid": 42,
        "state": "building",
        "exact_ready": True,
        "papers": 2,
        "chunks": 9,
        "done": 3,
        "total": 9,
        "message": "private paper text",
        "token": "private token",
    }
    path.write_text(json.dumps(job))

    def alive(_pid: int) -> bool:
        if outcome == "just_exited":
            path.write_text(json.dumps({**job, "state": "complete"}))
            return False
        return outcome != "interrupted"

    running = Mock(side_effect=alive)
    monkeypatch.setattr(background, "_running", running)

    def advance(_seconds: float) -> None:
        assert outcome in {"complete", "failed"}
        path.write_text(json.dumps({**job, "state": outcome}))

    monkeypatch.setattr("time.sleep", advance)
    if outcome in {"complete", "just_exited"}:
        wait(tmp_path, "collection")
    else:
        with pytest.raises(AssertionError) as exc:
            wait(tmp_path, "collection", timeout=0 if outcome == "timeout" else 240)
        message = str(exc.value)
        assert "private" not in message and "collection" in message
        assert ("building" if outcome == "timeout" else outcome) in message
        assert "exact_ready=True" in message and "done=3" in message and "total=9" in message
    running.assert_called_with(42)


@pytest.mark.parametrize("advanced", [False, True])
def test_quickstart_checker_preserves_workspace_neighbors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, advanced: bool
) -> None:
    import runpy

    checker = Path(__file__).resolve().parents[1] / "ci/check_quickstart.py"
    workspace = tmp_path / "new workspace"
    neighbors = [tmp_path / "profile.toml", tmp_path / "quickstart.ps1"]
    for path in neighbors:
        path.write_text("keep this file")

    def stop_at_first_command(*_args: object, **kwargs: object) -> None:
        assert kwargs["cwd"] != tmp_path
        assert all(path.read_text() == "keep this file" for path in neighbors)
        raise InterruptedError

    monkeypatch.setattr("subprocess.run", stop_at_first_command)
    with pytest.raises(InterruptedError):
        runpy.run_path(str(checker))["check"](workspace, advanced=advanced)
    assert set(tmp_path.iterdir()) == set(neighbors)


def test_workspace_selection_and_example(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "settings.toml"  # An explicit config can have any filename.
    config.write_text('rag_workspace = "from toml"\n')
    monkeypatch.setenv("CHATTY_CONFIG", str(config))
    for var, selection in (
        (None, "from toml"),
        ("LITKIT_WORKSPACE", "native"),
        ("CHATTY_RAG_WORKSPACE", "chosen"),
    ):
        if var:
            monkeypatch.setenv(var, selection)
        result = runner.invoke(app, ["workspace"])
        assert result.exit_code == 0
        assert Path(result.stdout.strip()) == tmp_path / selection
        assert not (tmp_path / selection).exists()

    for _ in range(2):
        assert runner.invoke(app, ["workspace", "--example"]).exit_code == 0
    documents = tmp_path / "chosen/example/los-alamos"
    pdfs = set(documents.glob("*.pdf"))
    assert {p.name for p in pdfs} == {
        "gosling-los-alamos-excerpt.pdf",
        "truslow-project-y-excerpt.pdf",
    }
    assert all(p.read_bytes().startswith(b"%PDF") for p in pdfs)
    manifest = json.loads((documents / "manifest.json").read_bytes())
    assert {doc["file"] for doc in manifest} == {p.name for p in pdfs}
    article = tmp_path / "chosen/example/articles/rain-gauge.xml"
    assert "seventeen millimeters" in article.read_text()
    article.write_text("my edits")
    assert runner.invoke(app, ["workspace", "--example"]).exit_code != 0
    assert article.read_text() == "my edits"


@pytest.mark.parametrize("missing", ["both", "papers.faiss", "chunks.faiss", "database", "neither"])
def test_retrieval_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LITKIT_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("LITKIT_DB_FILE", "custom.sqlite3")
    monkeypatch.setattr(EmbeddingModel, "ready", lambda *_: True)
    (tmp_path / "indices").mkdir()
    for name in ("papers.faiss", "chunks.faiss"):
        if missing not in (name, "both"):
            (tmp_path / "indices" / name).touch()
    (tmp_path / "sqlite").mkdir()
    if missing != "database":
        with closing(sqlite3.connect(tmp_path / "sqlite/custom.sqlite3")) as conn:
            conn.executescript(
                "CREATE TABLE papers(id INTEGER PRIMARY KEY);"
                "CREATE TABLE chunks(id INTEGER PRIMARY KEY, paper_id INTEGER, ord INTEGER, text TEXT);"
            )
    result = runner.invoke(app, ["doctor", "--retrieval"])
    assert (result.exit_code == 0) == (missing == "neither")
    assert "base_url" not in result.stdout and "api_key" not in result.stdout
    assert "custom.sqlite3" in result.stdout
    if missing == "both":
        assert "indices missing" in result.stdout
    elif missing.endswith(".faiss"):
        assert "indices partial" in result.stdout and f"Missing {missing}" in result.stdout
    elif missing == "database":
        assert "SQLite database missing" in result.stdout
        assert not (tmp_path / "sqlite/custom.sqlite3").exists()


@pytest.mark.parametrize("damage", ["plain text", "missing table", "missing column"])
def test_doctor_rejects_unusable_database(monkeypatch: pytest.MonkeyPatch, damage: str) -> None:
    created = runner.invoke(app, ["corpus", "create", "damaged", "--json"])
    workspace = Path(json.loads(created.stdout)["path"])
    db = workspace / "sqlite/litkit.sqlite3"
    for name in ("papers.faiss", "chunks.faiss"):
        (workspace / "indices" / name).write_bytes(b"FAISS")
    monkeypatch.setattr(EmbeddingModel, "ready", lambda *_: True)
    if damage == "plain text":
        db.write_text("not a database", encoding="utf-8")
    else:
        with closing(sqlite3.connect(db)) as conn:
            conn.execute("CREATE TABLE papers(id INTEGER PRIMARY KEY)")
            if damage == "missing column":
                conn.execute("CREATE TABLE chunks(id INTEGER, paper_id INTEGER, ord INTEGER)")

    before = db.read_bytes()
    result = runner.invoke(app, ["doctor", "--corpus", "damaged", "--retrieval", "--json"])
    assert result.exit_code == 1, result.output
    report = json.loads(result.stdout)
    assert report["ok"] is False
    failed = [check for check in report["retrieval_checks"] if not check["passed"]]
    assert len(failed) == 1
    assert str(db) in failed[0]["message"]
    assert "restore" in failed[0]["detail"].lower()
    status = runner.invoke(app, ["corpus", "status", "damaged", "--json"])
    assert json.loads(status.stdout)["index_ready"] is False
    assert db.read_bytes() == before


def test_llm_diagnostics_show_local_failure_separately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LITKIT_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("CHATTY_RAG_PROVIDER", "litkit")
    monkeypatch.setattr(EmbeddingModel, "ready", lambda *_: False)
    result = runner.invoke(app, ["doctor", "--skip-connectivity"])
    assert result.exit_code == 1
    assert "missing or incomplete" in result.stdout
    assert "chatty models --download" in result.stdout
    assert "LLM configuration" in result.stdout and "api_key: (not set)" in result.stdout


def test_model_setup_reuses_ready_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    ready = {"allenai/specter2_base"}
    downloads = []

    def download(model: EmbeddingModel, cache: Path) -> None:
        downloads.append((model.repo, cache))
        ready.add(model.repo)

    monkeypatch.setattr(EmbeddingModel, "ready", lambda model, _: model.repo in ready)
    monkeypatch.setattr(EmbeddingModel, "download", download)
    status = runner.invoke(app, ["models"])
    assert status.exit_code == 0 and not downloads
    assert f"cache: {tmp_path / 'hub'}" in status.stdout
    for _ in range(2):
        assert runner.invoke(app, ["models", "--download"]).exit_code == 0
    assert downloads == [("sentence-transformers/all-mpnet-base-v2", tmp_path)]


def test_download_repairs_truncated_weight_in_existing_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    import zipfile
    from types import SimpleNamespace

    from chatty.rag.models import MODELS

    model = MODELS[0]
    snapshot = tmp_path / "hub" / "models--allenai--specter2_base" / "snapshots" / "revision"
    snapshot.mkdir(parents=True)
    for name in model.files:
        (snapshot / name).write_text('{"saved": true}')
    (snapshot / model.weights).write_bytes(b"PK\x03\x04")
    monkeypatch.setitem(
        sys.modules,
        "litkit.embeddings.hf_local",
        SimpleNamespace(local_snapshot_dir=lambda *_args, **_kwargs: snapshot),
    )
    fetched = []

    def download(
        repo: str, name: str, *, revision: str, local_dir: str, force_download: bool
    ) -> str:
        assert force_download
        fetched.append((repo, name, revision))
        path = Path(local_dir) / name
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("archive/data.pkl", b"model metadata")
        return str(path)

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(
            snapshot_download=lambda *_args, **_kwargs: str(snapshot),
            hf_hub_download=download,
        ),
    )
    assert not model.ready(tmp_path)
    model.download(tmp_path)
    assert model.ready(tmp_path)
    assert fetched == [(model.repo, model.weights, snapshot.name)]
    (snapshot / "vocab.txt").unlink()
    assert model.ready(tmp_path)
    (snapshot / "tokenizer.json").write_bytes(b"truncated")
    assert not model.ready(tmp_path)


def test_first_launch_doctor_reports_optional_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LITKIT_WORKSPACE", str(tmp_path))
    monkeypatch.setattr(EmbeddingModel, "ready", lambda *_: False)
    first_launch = runner.invoke(app, ["doctor"])
    assert first_launch.exit_code == 1
    assert "Local retrieval (optional for chat)" in first_launch.stdout
    assert "missing or incomplete" in first_launch.stdout
    assert "FAISS indices missing" in first_launch.stdout
    assert "base_url: (not set)" in first_launch.stdout

    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    chat_only = runner.invoke(app, ["doctor", "--skip-connectivity"])
    assert chat_only.exit_code == 0
    assert "LLM checks passed. Local retrieval needs setup." in chat_only.stdout


def test_git_lfs_pointer_is_not_a_local_vocabulary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zipfile

    from chatty.rag.models import MODELS, HubModel

    model = MODELS[0]
    for name in ("config.json", "tokenizer_config.json", "special_tokens_map.json"):
        (tmp_path / name).write_text('{"format":"model"}')

    with zipfile.ZipFile(tmp_path / model.weights, "w") as archive:
        archive.writestr("archive/data.pkl", b"metadata")
    vocab = tmp_path / "vocab.txt"
    monkeypatch.setattr(HubModel, "snapshot", lambda *_: tmp_path)
    vocab.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:1234\n")
    assert not model.ready(tmp_path)
    vocab.write_text("[PAD]\nreal\nvocabulary\n")
    assert model.ready(tmp_path)
