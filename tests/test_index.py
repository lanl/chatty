"""Contracts of the laptop indexing CLI, independent of heavyweight optional engines."""

import io
import shutil
import sqlite3
import sys
import tarfile
from collections.abc import Callable
from contextlib import closing, nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import BinaryIO
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from chatty.cli import app
from chatty.cli_json import EXIT_OFFLINE
from chatty.rag import indexing
from chatty.rag.litkit_provider import database_path
from chatty.rag.models import PDF_MODEL, EmbeddingModel, HubModel, default_hf_cache

runner = CliRunner()


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["dir", "--example"],
        ["dir", "--rich", "--pdf-backend", "fast"],
        ["dir", "--pdf-backend", "unknown"],
        ["dir", "--ocr-engine", "invalid"],
        ["dir", "--ocr", "invalid"],
        ["dir", "--ocr", "force", "--ocr-engine", "off"],
        ["dir", "--ocr", "force", "--rich"],
        ["dir", "--ocr", "force", "--pdf-backend", "grobid"],
    ],
)
def test_index_rejects_conflicting_or_unknown_arguments(args: list[str]) -> None:
    assert runner.invoke(app, ["index", *args]).exit_code == 2


@pytest.mark.parametrize(
    ("options", "expected"),
    [([], "fast"), (["--rich"], "docling"), (["--pdf-backend", "auto"], "auto")],
)
def test_example_pdf_backend(
    options: list[str], expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    build = Mock(return_value={"papers": 2, "chunks": 19, "added": 2})
    monkeypatch.setattr("chatty.cli.index_documents", build)
    result = runner.invoke(app, ["index", "--example", *options, "--json"])
    assert result.exit_code == 0, result.output
    assert build.call_args.kwargs["pdf_backend"] == expected


@pytest.mark.parametrize("background", [False, True])
def test_forced_ocr_reaches_local_index_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, background: bool
) -> None:
    scan = tmp_path / "archive scan.pdf"
    scan.touch()
    worker = Mock(return_value={"papers": 1, "chunks": 2, "added": 1})
    monkeypatch.setattr(
        "chatty.rag.background.start" if background else "chatty.cli.index_documents", worker
    )
    options = ["--background"] if background else []
    result = runner.invoke(
        app, ["index", str(scan), "--ocr", "force", "--ocr-engine", "tesseract", *options, "--json"]
    )
    assert result.exit_code == 0, result.output
    assert worker.call_args.kwargs["ocr"] == "force"
    assert worker.call_args.kwargs["ocr_engine"] == "tesseract"
    assert worker.call_args.kwargs["pdf_backend"] == "fast"


def test_index_next_commands_use_the_named_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    created = runner.invoke(app, ["corpus", "create", "my-papers"])
    assert created.exit_code == 0, created.output
    worker = Mock(return_value={"papers": 1, "chunks": 2, "added": 1})
    monkeypatch.setattr("chatty.cli.index_documents", worker)
    result = runner.invoke(app, ["index", str(tmp_path), "--corpus", "my-papers"])
    assert result.exit_code == 0, result.output
    assert (
        'chatty retrieve "your question" --corpus my-papers or chatty chat --corpus my-papers'
        in result.stdout
    )


def test_index_missing_importer_has_install_instructions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("chatty.rag.indexing.sysconfig.get_path", lambda _: str(tmp_path))
    result = runner.invoke(app, ["index", str(tmp_path)])
    assert result.exit_code == 1
    assert "text-fetch is missing" in result.output and "chatty-cli[index]" in result.output


def write_archive(path: Path, documents: dict[str, bytes]) -> None:
    with tarfile.open(path, "w") as archive:
        for name, data in documents.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))


@pytest.mark.parametrize("scan_only", [False, True])
def test_history_import_forces_only_the_legacy_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scan_only: bool
) -> None:
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / indexing.EXAMPLE_SCAN).write_bytes(b"original scan")
    if not scan_only:
        (staged / "notes").mkdir()
        (staged / "notes/gosling.pdf").write_bytes(b"digital PDF")

    def convert(command: list[str], **_: object) -> SimpleNamespace:
        source = Path(command[3])
        if source.is_file():
            assert source.name == indexing.EXAMPLE_SCAN and source.read_bytes() == b"original scan"
            assert command[command.index("--ocr") + 1] == "force"
            assert command[command.index("--ocr-engine") + 1] == "tesseract"
            records = {source.name + ".xml": b"recognized page"}
        else:
            assert source == staged and not (staged / indexing.EXAMPLE_SCAN).exists()
            assert "--ocr" not in command
            records = {"notes/gosling.pdf.xml": b"native text"}
        write_archive(Path(command[command.index("--out") + 1]), records)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("chatty.rag.indexing.subprocess.run", convert)
    archive = tmp_path / "combined.tar"
    indexing.import_history_example(
        staged, archive, "text-fetch", ["--pdf-backend", "fast"], {}, print
    )
    with tarfile.open(archive) as combined:
        expected = [indexing.EXAMPLE_SCAN + ".xml"]
        if not scan_only:
            expected.insert(0, "notes/gosling.pdf.xml")
        assert combined.getnames() == expected


@pytest.mark.parametrize(
    ("setting", "value", "options"),
    [
        ("ocr.mode", "off", ["--ocr", "off"]),
        ("ocr.engine", "off", ["--ocr-engine", "off"]),
        ("ocr.engine", "vision", ["--ocr-engine", "vision", "--ocr", "force"]),
    ],
)
def test_demo_respects_importer_ocr_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setting: str, value: str, options: list[str]
) -> None:
    source = tmp_path / indexing.HISTORY_EXAMPLE
    source.mkdir(parents=True)
    (source / indexing.EXAMPLE_SCAN).touch()
    monkeypatch.setitem(
        sys.modules,
        "text_fetch.config",
        SimpleNamespace(
            load_config=lambda: {setting: value},
            get_pdf_backend=Mock(return_value="fast"),
            get_setting=lambda key, cli_value, config: cli_value or config.get(key),
        ),
    )
    monkeypatch.setattr(indexing, "_command", lambda name: name)
    monkeypatch.setattr(indexing, "prepare_models", Mock(return_value=()))
    convert = Mock(side_effect=RuntimeError("reached converter"))
    monkeypatch.setattr(indexing, "_import_local", convert)
    with pytest.raises(RuntimeError, match="reached converter"):
        indexing.index_documents(
            source, tmp_path, pdf_backend="fast", ocr_engine=None, update=False, report=print
        )
    assert convert.call_args.args[3] == ["--pdf-backend", "fast", *options]


def test_append_skips_same_source_through_parent_and_subfolder(tmp_path: Path) -> None:
    source = tmp_path / "first"
    nested = source / "nested"
    nested.mkdir(parents=True)
    report = nested / "report.txt"
    report.write_text("original")
    staged = tmp_path / "import"
    original = indexing._stage_documents(source, staged, {}, print)
    known = dict(original.values())
    assert original == {
        "nested/report.txt.xml": (indexing._source_key(report), indexing._file_digest(report))
    }
    assert indexing._stage_documents(nested, tmp_path / "retry", known, print) == {}
    second = tmp_path / "second"
    second.mkdir()
    (second / "report.txt").write_text("new folder")
    assert "report.txt.xml" in indexing._stage_documents(
        second, tmp_path / "different", known, print
    )
    report.write_text("edited")
    with pytest.raises(ValueError, match="report.txt has changed"):
        indexing._stage_documents(nested, tmp_path / "edited", known, print)


@pytest.mark.parametrize(
    ("folder", "existing", "remaining"),
    [
        ("documents", "manuals/gauge.pdf", {"cedar.md.xml", "logbook.txt.xml"}),
        ("los-alamos", "gosling-los-alamos-excerpt.pdf", {"truslow-project-y-excerpt.pdf.xml"}),
    ],
)
def test_published_quickstart_already_indexed_example(
    tmp_path: Path, folder: str, existing: str, remaining: set[str]
) -> None:
    workspace = tmp_path / "workspace"
    documents = indexing.install_example(workspace)
    if folder == "documents":
        # A workspace created by a released rain-gauge quickstart.
        bundled = Path(indexing.__file__).resolve().parents[1] / "examples/documents"
        documents = shutil.copytree(bundled, workspace / "example/documents")
    (workspace / "sqlite").mkdir()
    with closing(sqlite3.connect(database_path(workspace))) as db:
        db.executescript(
            "CREATE TABLE files(path TEXT, paper_id); CREATE TABLE papers(id, in_index);"
            "INSERT INTO papers VALUES(1,1);"
        )
        name = "sample.tar.gz" if folder == "documents" else Path(existing).stem + ".tar.gz"
        archive = workspace / "example/tars" / name
        db.execute("INSERT INTO files VALUES(?,1)", (f"tar://{archive}!/{existing}.xml",))
        db.commit()
    known = indexing._published_example(workspace, documents)
    assert set(indexing._stage_documents(documents, tmp_path / "stage", known, print)) == remaining


@pytest.mark.parametrize("table_setting", [None, "0"])
def test_index_resumes_after_litkit_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, table_setting: str | None
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "x.txt").write_text("hello")
    workspace = tmp_path / "librería"
    monkeypatch.setenv("CHATTY_RAG_WORKSPACE", str(workspace))
    monkeypatch.setenv("LITKIT_WORKSPACE", str(tmp_path / "other"))
    if table_setting is None:
        monkeypatch.delenv("LITKIT_INCLUDE_TABLES", raising=False)
    else:
        monkeypatch.setenv("LITKIT_INCLUDE_TABLES", table_setting)
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setattr(indexing, "_command", lambda name: name)
    monkeypatch.setattr(HubModel, "ready", lambda *_: True)
    monkeypatch.setattr(HubModel, "snapshot", lambda _, cache: cache / "verified")
    monkeypatch.setitem(
        sys.modules,
        "text_fetch.config",
        SimpleNamespace(
            get_pdf_backend=lambda cli_value, config: cli_value or config,
            load_config=lambda: "docling",
        ),
    )
    calls = []

    def convert(command: list[str], *, env: dict[str, str], **_: object) -> SimpleNamespace:
        assert command[:3] == ["text-fetch", "corpus", "import"]
        assert (Path(command[3]) / "x.txt").read_text() == "hello"
        assert command[command.index("--pdf-backend") + 1] == "docling"
        assert command[command.index("--docling-model") + 1] == str(default_hf_cache() / "verified")
        assert command[command.index("--ocr-engine") + 1] == "off"
        assert env["HF_HUB_OFFLINE"] == "1"
        assert env["TEXT_FETCH_DOCLING_RUNTIME"] == "transformers"
        write_archive(Path(command[command.index("--out") + 1]), {"x.txt.xml": b"hello"})
        return SimpleNamespace(
            returncode=0,
            stdout="Imported 1 document (1 failed: bad.pdf)",
            stderr="Failed bad.pdf: not a PDF\n",
        )

    def build(command: list[str], env: dict[str, str], _report: Callable[[str], None]) -> None:
        assert env["LITKIT_WORKSPACE"] == str(workspace)
        assert env.get("LITKIT_INCLUDE_TABLES") == (table_setting or "1")
        assert command[command.index("--papers-index") + 1] == "flat"
        assert command[command.index("--chunks-index") + 1] == "flat"
        (batch,) = Path(command[command.index("--tar-dir") + 1]).glob("batch-*/documents.tar")
        calls.append(batch)
        if len(calls) == 1:
            raise RuntimeError("index interrupted")
        assert "--update" in command
        (workspace / "indices").mkdir()
        for name in ("papers.faiss", "chunks.faiss"):
            (workspace / "indices" / name).touch()
        (workspace / "sqlite").mkdir()
        with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
            db.executescript(
                "CREATE TABLE papers(in_index); INSERT INTO papers VALUES(1);"
                "CREATE TABLE chunks(in_index); INSERT INTO chunks VALUES(1),(1),(0);"
            )

    monkeypatch.setattr("chatty.rag.indexing.subprocess.run", convert)
    monkeypatch.setattr(indexing, "_build", build)
    args = ["index", str(source), "--ocr-engine", "off"]
    first = runner.invoke(app, args)
    assert first.exit_code == 1 and "index interrupted" in first.output
    assert "Next:" not in first.output
    retry = runner.invoke(app, [*args, "--update"])
    assert retry.exit_code == 0, retry.output
    assert calls[0] == calls[1]
    assert "1 failed: bad.pdf" in first.output
    # The importer's per-file reasons on stderr still reach the user.
    assert "Failed bad.pdf: not a PDF" in first.output
    assert "1 document, 2 searchable passages" in retry.output
    assert "chatty retrieve" in retry.output and "chatty chat" in retry.output


@pytest.mark.parametrize(
    ("platform", "gpu", "gpu_arg", "threads"),
    [("darwin", "mps", "mps", "1"), ("linux", "cuda", "cuda:0", "8")],
)
def test_gpu_build_retries_on_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    gpu: str,
    gpu_arg: str,
    threads: str,
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setitem(
        sys.modules, "litkit.embeddings.devices", SimpleNamespace(detect_device=lambda: gpu)
    )
    devices = []

    def run(
        args: list[str], *, env: dict[str, str], stdout: BinaryIO, **_: object
    ) -> SimpleNamespace:
        device = env["LITKIT_FORCE_DEVICE"]
        devices.append((device, args[args.index("--embed-devices") + 1]))
        if gpu == "mps":
            assert args[args.index("--chunk-embed-bs") + 1] == "8"
        else:
            assert "--chunk-embed-bs" not in args
        assert env["OMP_NUM_THREADS"] == env["FAISS_NUM_THREADS"] == threads
        stdout.write(b"device or index error")
        return SimpleNamespace(returncode=1 if device == gpu else 0)

    monkeypatch.setattr("chatty.rag.indexing.subprocess.run", run)
    messages: list[str] = []
    env = {"OMP_NUM_THREADS": "8", "FAISS_NUM_THREADS": "8"}
    indexing._build(["litkit", "--tar-dir", str(tmp_path)], env, messages.append)
    assert env == {"OMP_NUM_THREADS": "8", "FAISS_NUM_THREADS": "8"}
    assert devices == [(gpu, gpu_arg), ("cpu", "cpu")]
    assert any("Retrying on CPU" in m for m in messages)


def test_offline_missing_granite_never_calls_hub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHATTY_RAG_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(EmbeddingModel, "ready", lambda *_: True)
    monkeypatch.setattr(HubModel, "snapshot", lambda *_: tmp_path / "missing")
    hub = Mock()
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    assert runner.invoke(app, ["models", "--download"]).exit_code == 0
    result = runner.invoke(app, ["models", "--download", "--with-pdf"])
    assert result.exit_code == EXIT_OFFLINE and "HF_HUB_OFFLINE" in result.output
    assert PDF_MODEL.repo in result.output
    assert not hub.mock_calls


def test_granite_requires_valid_safetensors_and_processor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Stub the optional header reader in the base suite. The installed workflow
    # also runs against real Hub snapshots and the real SafeTensors loader.
    class InvalidHeader(Exception):
        pass

    def safe_open(path: Path, *, framework: str) -> nullcontext[dict[str, int]]:
        assert framework == "np"
        if path.read_bytes() != b"valid header and tensors":
            raise InvalidHeader()
        return nullcontext({"weights": 1})

    monkeypatch.setitem(
        sys.modules,
        "safetensors",
        SimpleNamespace(safe_open=safe_open, SafetensorError=InvalidHeader),
    )
    monkeypatch.setattr(HubModel, "snapshot", lambda *_: tmp_path)
    for name in PDF_MODEL.files:
        (tmp_path / name).write_text('{"configured": true}')
    (tmp_path / "pytorch_model.bin").write_bytes(b"fallback")
    assert not PDF_MODEL.ready(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(b"valid header and tensors")
    assert PDF_MODEL.ready(tmp_path)
    (tmp_path / "processor_config.json").unlink()
    assert not PDF_MODEL.ready(tmp_path)


def test_ingestion_diagnostics_only_probe_explicit_grobid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chatty.diagnostics import ingestion_capabilities
    from chatty.rag.models import GraniteModel

    monkeypatch.setenv("CHATTY_RAG_WORKSPACE", str(tmp_path))
    monkeypatch.setattr(GraniteModel, "ready", lambda *_: False)
    monkeypatch.setitem(
        sys.modules,
        "text_fetch.corpus_ocr",
        SimpleNamespace(
            find_tesseract=lambda **_: None,
            is_vision_available=lambda: True,
            is_rasterizer_available=lambda: True,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "text_fetch.config",
        SimpleNamespace(
            load_config=lambda: SimpleNamespace(config_path=None),
            get_ocr_lang=lambda **_: "eng",
            get_setting=lambda *_a, **_k: None,
        ),
    )
    probe = Mock(return_value=SimpleNamespace(status_code=200))
    monkeypatch.setattr("chatty.diagnostics.httpx.get", probe)
    monkeypatch.delenv("GROBID_URL", raising=False)
    checks = ingestion_capabilities(tmp_path, skip_network=False)
    assert "Apple Vision: ready" in checks and "Tesseract: missing" in checks
    assert any(PDF_MODEL.repo in check for check in checks)
    assert not any("GROBID" in check for check in checks)
    monkeypatch.setenv("GROBID_URL", "http://localhost:8080/")
    assert "GROBID: connectivity check skipped" in ingestion_capabilities(
        tmp_path, skip_network=True
    )
    probe.assert_not_called()
    assert "GROBID: reachable" in ingestion_capabilities(tmp_path, skip_network=False)
    probe.assert_called_once_with("http://localhost:8080/api/isalive", timeout=5.0)


def test_tesseract_reports_missing_configured_language(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chatty.diagnostics import _tesseract_status

    calls = []

    def output(command: list[str], **_: object) -> bytes:
        calls.append(command)
        return b"tesseract 5.5\n" if "--version" in command else b"List of languages (1):\neng\n"

    monkeypatch.setattr("chatty.diagnostics.subprocess.check_output", output)
    assert _tesseract_status(Path("tesseract"), tmp_path, "eng", True) == "tesseract 5.5 (ready)"
    assert "missing language data: fra" in _tesseract_status(
        Path("tesseract"), tmp_path, "eng+fra", True
    )
    assert calls[-1] == ["tesseract", "--list-langs", "--tessdata-dir", str(tmp_path)]


def test_current_directory_ocr_config_can_be_reported_without_running_a_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chatty.diagnostics import ingestion_capabilities

    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "text-fetch.toml"
    config_path.write_text('grobid = "http://localhost:8070"\n')
    monkeypatch.delenv("GROBID_URL", raising=False)
    monkeypatch.delenv("TEXT_FETCH_TESSERACT_CMD", raising=False)
    monkeypatch.setattr(HubModel, "ready", lambda *_: False)
    monkeypatch.setitem(
        sys.modules,
        "text_fetch.config",
        SimpleNamespace(
            get_setting=lambda key, **_: "local-command" if key == "ocr.tesseract_cmd" else None,
            load_config=lambda: SimpleNamespace(config_path=str(config_path)),
            get_ocr_lang=lambda **_: "eng",
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "text_fetch.corpus_ocr",
        SimpleNamespace(
            find_tesseract=lambda **_: SimpleNamespace(executable=tmp_path / "local-command"),
            is_rasterizer_available=lambda: True,
            is_vision_available=lambda: False,
        ),
    )
    monkeypatch.setattr(
        "chatty.diagnostics.subprocess.check_output", Mock(side_effect=AssertionError)
    )
    checks = ingestion_capabilities(tmp_path, skip_network=False)
    assert "Tesseract: configured by text-fetch.toml (unverified)" in checks
    assert not any("GROBID" in c for c in checks)


@pytest.mark.parametrize(
    ("previous", "papers", "chunks"), [(9998, "flat", "flat"), (9999, "hnsw", "ivfpq")]
)
def test_index_type_accounts_for_previous_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, previous: int, papers: str, chunks: str
) -> None:
    import json

    source = tmp_path / "input"
    source.mkdir()
    (source / "new.txt").write_text("new")
    workspace = tmp_path / "library"
    existing = workspace / "tars/chatty/batch-00000000"
    existing.mkdir(parents=True)
    write_archive(existing / "documents.tar", {})
    (existing / "sources.json").write_text(json.dumps({str(i): "old" for i in range(previous)}))
    monkeypatch.setattr(indexing, "_command", lambda name: name)
    monkeypatch.setitem(
        sys.modules,
        "text_fetch.config",
        SimpleNamespace(get_pdf_backend=lambda **_: "fast", load_config=lambda: None),
    )
    monkeypatch.setattr(HubModel, "ready", lambda *_: True)

    def convert(command: list[str], **_: object) -> SimpleNamespace:
        write_archive(Path(command[command.index("--out") + 1]), {"new.txt.xml": b"new"})
        return SimpleNamespace(returncode=0, stdout="Imported 1 document", stderr="")

    def build(command: list[str], *_: object) -> None:
        assert command[command.index("--papers-index") + 1] == papers
        assert command[command.index("--chunks-index") + 1] == chunks
        raise RuntimeError("index type checked")

    monkeypatch.setattr("chatty.rag.indexing.subprocess.run", convert)
    monkeypatch.setattr(indexing, "_build", build)
    with pytest.raises(RuntimeError, match="index type checked"):
        indexing.index_documents(
            source, workspace, pdf_backend=None, ocr_engine=None, update=True, report=print
        )


def test_file_and_symlink_are_imported_once_in_same_batch(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    target = docs / "science.txt"
    target.write_text("A single paper")
    try:
        (docs / "alias.txt").symlink_to(target)
    except OSError:
        pytest.skip("Creating symbolic links requires account privileges on Windows")
    inputs = indexing._stage_documents(docs, tmp_path / "new", {}, print)
    assert list(inputs) == ["science.txt.xml"]


def test_strict_embedding_cache_accepts_only_safetensors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zipfile import ZipFile

    from chatty.rag.models import MODELS, OfflineModeError

    model = MODELS[0]
    (tmp_path / "config.json").write_text('{"model_type":"bert"}')
    (tmp_path / "tokenizer.json").write_text('{"model":{}}')
    with ZipFile(tmp_path / "pytorch_model.bin", "w") as archive:
        archive.writestr("archive/data.pkl", b"fixture")
    monkeypatch.delenv("TRANSFORMERS_USE_SAFE_TENSORS", raising=False)
    assert model.valid_snapshot(tmp_path)
    monkeypatch.setenv("TRANSFORMERS_USE_SAFE_TENSORS", "true")
    assert not model.valid_snapshot(tmp_path)
    assert "model.safetensors" in model.files and "pytorch_model.bin" not in model.files
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(OfflineModeError, match="Stage a vetted safetensors snapshot") as error:
        model.download(tmp_path)
    assert model.repo in str(error.value) and str(tmp_path) in str(error.value)

    (tmp_path / "model.safetensors.index.json").write_text(
        '{"metadata":{},"weight_map":{"tensor":"shard.safetensors"}}'
    )
    assert not model.valid_snapshot(tmp_path)
    monkeypatch.setattr("chatty.rag.models._usable", lambda path: path.exists() and path.is_file())
    monkeypatch.setattr(
        "chatty.rag.models._shard_matches", lambda path, keys: path.is_file() and keys == {"tensor"}
    )
    (tmp_path / "shard.safetensors").touch()
    assert model.valid_snapshot(tmp_path)


def test_strict_download_fetches_only_the_pinned_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    from types import SimpleNamespace

    from chatty.rag import models

    cache = tmp_path / "hub-cache"
    snap = cache / "revision"
    snap.mkdir(parents=True)
    model = models.MODELS[0]
    monkeypatch.setenv("TRANSFORMERS_USE_SAFE_TENSORS", "1")
    monkeypatch.setattr(models, "is_offline_mode", lambda: False)
    monkeypatch.setattr(models.HubModel, "snapshot", lambda _self, _cache: snap)
    monkeypatch.setattr(models, "_usable", lambda path: path.is_file() and path.stat().st_size > 0)
    monkeypatch.setattr(
        models, "_shard_matches", lambda path, keys: path.is_file() and path.read_text() in keys
    )
    for name in model.files:
        if name != "model.safetensors":
            (snap / name).write_text("fixture")
    (snap / "model.safetensors.index.json").write_text(
        '{"metadata":{},"weight_map":{"a":"left.safetensors","b":"right.safetensors"}}'
    )
    (snap / "left.safetensors").write_text("a")
    fetched: list[str] = []

    def snapshot_download(repo: str, *, cache_dir: Path, allow_patterns: list[str]) -> Path:
        assert repo == model.repo and cache_dir == cache / "hub"
        assert (
            "model.safetensors.index.json" in allow_patterns
            and "pytorch_model.bin" not in allow_patterns
        )
        return snap

    def fetch(repo: str, name: str, *, revision: str, local_dir: str, force_download: bool) -> Path:
        assert repo == model.repo and revision == snap.name and force_download
        fetched.append(name)
        f = Path(local_dir) / name
        f.write_text("b")
        return f

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=snapshot_download, hf_hub_download=fetch),
    )
    model.download(cache)
    assert model.ready(cache) and fetched == ["right.safetensors"]


def test_partial_folder_build_identifies_missing_source_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "good.txt").write_text("Gauge readings.")
    bad = docs / "problem.pdf"
    bad.write_bytes(b"broken")
    monkeypatch.setenv("CHATTY_CORPORA_DIR", str(tmp_path / "corpora"))
    monkeypatch.setattr(indexing, "_command", lambda name: name)
    monkeypatch.setattr(indexing, "prepare_models", lambda *_args, **_kwargs: [])
    monkeypatch.setitem(
        sys.modules,
        "text_fetch.config",
        SimpleNamespace(get_pdf_backend=lambda **_kwargs: "fast", load_config=lambda: {}),
    )
    batches = []

    def convert(command: list[str], **_kwargs: object) -> SimpleNamespace:
        staged = Path(command[3])
        files = {
            p.name + ".xml": p.read_bytes() for p in staged.iterdir() if p.read_bytes() != b"broken"
        }
        batches.append(set(files))
        write_archive(Path(command[command.index("--out") + 1]), files)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("chatty.rag.indexing.subprocess.run", convert)
    monkeypatch.setattr(indexing, "_build", lambda *_args: None)
    monkeypatch.setattr(indexing, "missing_indices", lambda *_args: [])
    monkeypatch.setattr(indexing, "_index_counts", lambda *_args: (len(batches), len(batches)))
    first = runner.invoke(app, ["corpus", "create", "pilot", "--from-folder", str(docs), "--json"])
    assert first.exit_code == 1, (first.output, first.exception)
    err = json.loads(first.stderr)["error"]
    assert err["code"] == "source_error"
    assert err["details"] == {"missing_sources": ["problem.pdf"], "papers": 1, "chunks": 1}
    bad.write_bytes(b"fixed")
    retry = runner.invoke(app, err["remedies"][0]["argv"][1:])
    assert retry.exit_code == 0, (retry.output, retry.exception)
    assert batches == [{"good.txt.xml"}, {"problem.pdf.xml"}]
    assert json.loads(retry.stdout)["added"] == 1
