"""Tests for named corpora registry, shared HF_HOME cache, and --corpus CLI integration."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import sys
import tarfile
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from chatty.cli import app
from chatty.cli_json import (
    EXIT_CONFIRMATION_REQUIRED,
    EXIT_CONFLICT,
    EXIT_NOT_FOUND,
    EXIT_OFFLINE,
    EXIT_USAGE,
)
from chatty.config import DEFAULT_CORPORA_DIR, Config
from chatty.corpora import CORPUS_MANIFEST_FILE, CORPUS_SUBDIRS, CorpusError, CorpusRegistry
from chatty.rag.models import (
    EmbeddingModel,
    HubModel,
    OfflineModeError,
    default_hf_cache,
    model_cache,
)

runner = CliRunner()


def test_piped_corpus_json_round_trips_on_a_legacy_code_page() -> None:
    description = "Température 25 °C"
    cli = [sys.executable, "-m", "chatty.cli", "corpus"]
    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    created = subprocess.run(
        [*cli, "create", "demo", "--description", description, "--json"],
        capture_output=True,
        env=env,
        check=True,
    )
    assert json.loads(created.stdout)["description"] == description
    failed = subprocess.run(
        [*cli, "status", "café", "--json"], capture_output=True, env=env, check=False
    )
    assert failed.returncode != 0 and "café" in json.loads(failed.stderr)["error"]["message"]


def test_agent_guide_searches_its_own_registry_from_the_corpus_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    registry_dir = tmp_path / "team's $project registry – Sam’s files"
    Path("chatty.toml").write_text(f"corpora_dir = {json.dumps(str(registry_dir))}\n")
    res = runner.invoke(app, ["corpus", "create", "demo", "--example", "--json"])
    assert res.exit_code == 0, res.output
    workspace = Path(json.loads(res.stdout)["path"])
    assert workspace == registry_dir.resolve() / "demo"
    # An equally named corpus is discoverable without the creator's local chatty.toml.
    default_registry = CorpusRegistry(Config().get_corpora_dir())
    default_registry.create("demo", example=True)
    guide = (workspace / "AGENTS.md").read_text(encoding="utf-8")
    assert "chatty skill" in guide
    snippets = re.findall(r"`([^`\n]+)`", guide)
    windows = os.name == "nt"
    shell = (
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command"]
        if windows
        else ["/bin/sh", "-c"]
    )
    setup = next(s for s in snippets if s.startswith("$env:" if windows else "export "))
    search = next(s for s in snippets if s.startswith("chatty retrieve"))
    # Enter through a directory alias under the default registry. A logical parent
    # lookup in the shell would select its copy of demo and also return a valid hit.
    alias = default_registry.corpora_dir / "shortcut"
    if windows:
        subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/j", alias, workspace], check=True)
        enter = "Set-Location -LiteralPath shortcut"
    else:
        alias.symlink_to(workspace, target_is_directory=True)
        enter = "cd shortcut || exit 1"
    move = "Set-Location -LiteralPath sources" if windows else "cd sources || exit 1"
    command = "\n".join((enter, setup, move, search.replace("SEARCH_TERMS", "Black Beauties")))
    env = {**os.environ, "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]}
    retrieved = json.loads(subprocess.check_output([*shell, command], cwd=alias.parent, env=env))
    assert Path(retrieved["workspace"]) == workspace
    passage = retrieved["results"][0]
    assert "hotplates" in passage["text"] and passage["evidence_handle"]


def test_offline_example_has_attributed_sources_and_known_answers() -> None:
    res = runner.invoke(app, ["corpus", "create", "demo", "--example", "--json"])
    assert res.exit_code == 0, res.output
    row = json.loads(res.stdout)
    workspace = Path(row["path"])
    manifest = json.loads((workspace / CORPUS_MANIFEST_FILE).read_text(encoding="utf-8"))
    documents = manifest["provenance"]["documents"]
    assert manifest["provenance"]["example"] == "los-alamos-history"
    assert row["provenance"]["document_count"] == len(documents) == 2
    assert "documents" not in row["provenance"]
    status = runner.invoke(app, ["corpus", "status", "demo", "--json"])
    assert status.exit_code == 0 and len(status.stdout.splitlines()) == 1
    # Normalize temporary path lengths across platforms before bounding the payload.
    bounded = status.stdout.replace(json.dumps(str(workspace))[1:-1], "demo")
    assert len(bounded.encode()) < 2200
    assert json.loads(status.stdout)["provenance"] == row["provenance"]
    full = runner.invoke(app, ["corpus", "status", "demo", "--provenance", "--json"])
    assert json.loads(full.stdout)["provenance"] == manifest["provenance"]
    second = runner.invoke(app, ["corpus", "create", "full", "--example", "--provenance", "--json"])
    assert json.loads(second.stdout)["provenance"]["documents"] == documents
    for document in documents:
        assert (
            document["attribution"]
            and document["license"]
            and document["source"].startswith("https://")
        )
        assert (workspace / "sources" / document["file"]).is_file()
    for query, name, page, original, phrase in (
        ('"Black Beauties"', "gosling-los-alamos-excerpt.pdf", 26, 77, "hotplates"),
        ('"ice skating pond"', "truslow-project-y-excerpt.pdf", 59, 105, "Camps Hamilton and May"),
        ('"Pee Wee PX"', "truslow-project-y-excerpt.pdf", 43, 87, "September 1945"),
        (
            '"civilian Atomic Energy Commission"',
            "gosling-los-alamos-excerpt.pdf",
            31,
            112,
            "wartime mission",
        ),
    ):
        found = runner.invoke(
            app, ["retrieve", query, "--corpus", "demo", "--mode", "exact", "--json"]
        )
        assert found.exit_code == 0, found.output
        hit = json.loads(found.stdout)["results"][0]
        assert hit["handle"] == f"file:{name}#p:{page}" and phrase in hit["text"]
        document = next(doc for doc in documents if doc["file"] == name)
        assert document["original_pdf_pages"][page - 1] == original
    with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
        paths = [p for (p,) in db.execute("SELECT path FROM files")]
        assert len(paths) == 2 and all(p.startswith(f"tar://{workspace}") for p in paths)
        assert db.execute("SELECT DISTINCT mtime FROM files").fetchall() == [(0,)]
    (archive,) = (workspace / "tars/chatty").glob("batch-*/documents.tar")
    with tarfile.open(archive) as sources:
        assert all(member.mtime == 0 and not member.pax_headers for member in sources)


def test_failed_example_creation_does_not_reserve_the_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chatty.corpora import example

    registry = CorpusRegistry(tmp_path)
    monkeypatch.setattr(example, "EXAMPLE", tmp_path / "missing-package-data")
    with pytest.raises(FileNotFoundError):
        registry.create("retry", example=True)
    assert not (tmp_path / "retry").exists()
    assert registry.create("retry").name == "retry"


def test_create_and_attach_cannot_claim_the_same_name(tmp_path: Path) -> None:
    from chatty.corpora.registry import _registry_lock

    external = tmp_path / "external"
    external.mkdir()
    root = tmp_path / "corpora"
    code = """
import sys
from pathlib import Path
from chatty.corpora.registry import CorpusAlreadyExistsError, CorpusRegistry
print("starting", flush=True)
try:
    CorpusRegistry(Path(sys.argv[1])).attach("demo", Path(sys.argv[2]), read_only=True)
except CorpusAlreadyExistsError:
    sys.exit(0)
sys.exit(1)
"""
    with _registry_lock(root):
        proc = subprocess.Popen(
            [sys.executable, "-c", code, str(root), str(external)],
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            assert proc.stdout is not None and proc.stdout.readline().strip() == "starting"
            with pytest.raises(subprocess.TimeoutExpired):
                proc.wait(timeout=0.3)
            # The first writer publishes its directory while still holding the lock.
            (root / "demo").mkdir()
        except BaseException:
            proc.kill()
            proc.wait()
            raise
    with proc:
        assert proc.wait(timeout=15) == 0


def _create_populated_workspace(workspace: Path, *, extended_schema: bool = True) -> None:
    """Create a realistic LitKit workspace with SQLite DB and dummy FAISS files."""
    (workspace / "sqlite").mkdir(parents=True, exist_ok=True)
    (workspace / "indices").mkdir(parents=True, exist_ok=True)
    (workspace / "tars").mkdir(parents=True, exist_ok=True)
    (workspace / "indices" / "papers.faiss").write_bytes(b"FAISS")
    (workspace / "indices" / "chunks.faiss").write_bytes(b"FAISS")
    (workspace / "tars" / "shard-000.tar").write_bytes(b"")

    db_path = workspace / "sqlite" / "litkit.sqlite3"
    with closing(sqlite3.connect(db_path)) as conn:
        if extended_schema:
            conn.executescript(
                """
                CREATE TABLE papers (
                    id INTEGER PRIMARY KEY,
                    doc_id TEXT,
                    pmid TEXT,
                    pmcid TEXT,
                    title TEXT,
                    abstract TEXT,
                    source_path TEXT,
                    in_index INTEGER DEFAULT 1,
                    doi TEXT,
                    year INTEGER,
                    authors TEXT,
                    journal TEXT
                );
                CREATE TABLE chunks (
                    id INTEGER PRIMARY KEY,
                    paper_id INTEGER NOT NULL,
                    ord INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    page INTEGER,
                    section TEXT,
                    in_index INTEGER DEFAULT 1
                );
                INSERT INTO papers VALUES (
                    1, 'PMC7654321', '33000001', 'PMC7654321',
                    'KRAS G12C nucleotide exchange', 'Abstract about SOS1 and KRAS G12C.',
                    NULL, 1, '10.1038/s41586-021-00001-1', 2021, 'A. Smith, B. Jones', 'Nature'
                );
                INSERT INTO chunks VALUES (
                    10, 1, 0, 'SOS1 catalyzes GDP release from KRAS G12C with k_off = 0.02 s^-1.',
                    NULL, 'Methods', 1
                );
                """
            )
        else:
            conn.executescript(
                """
                CREATE TABLE papers (
                    id INTEGER PRIMARY KEY,
                    doc_id TEXT,
                    pmid TEXT,
                    pmcid TEXT,
                    title TEXT,
                    abstract TEXT,
                    source_path TEXT,
                    in_index INTEGER DEFAULT 1
                );
                CREATE TABLE chunks (
                    id INTEGER PRIMARY KEY,
                    paper_id INTEGER NOT NULL,
                    ord INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    page INTEGER,
                    in_index INTEGER DEFAULT 1
                );
                INSERT INTO papers VALUES (
                    1, 'manuals/gauge.pdf', '', '', 'Rain gauge', 'Copper gauge setup.',
                    'manuals/gauge.pdf', 1
                );
                INSERT INTO chunks VALUES (10, 1, 0, 'Level the base.', 2, 1);
                """
            )
        conn.commit()


def test_create_from_folder_builds_named_corpus_and_reports_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs = tmp_path / "field notes"
    docs.mkdir()
    (docs / "gauge.md").write_text("Level the gauge.")
    registry = CorpusRegistry(Config().get_corpora_dir())

    def build(source: Path, workspace: Path, **kwargs: object) -> dict[str, int]:
        assert source == docs.resolve() and workspace == registry.get("manuals").path
        assert kwargs["update"] is False
        # A deletion must not race the writer while it is importing.
        with pytest.raises(CorpusError, match="in use"):
            registry.delete("manuals")
        _create_populated_workspace(workspace, extended_schema=False)
        return {"papers": 1, "chunks": 1, "added": 1}

    monkeypatch.setattr("chatty.cli.index_documents", build)
    monkeypatch.setattr(EmbeddingModel, "ready", lambda *_: True)
    args = ["corpus", "create", "manuals", "--from-folder", str(docs), "--json"]
    preview = runner.invoke(app, [*args, "--dry-run"])
    assert preview.exit_code == 0, preview.output
    assert json.loads(preview.stdout)["source"] == str(docs.resolve())
    assert not registry.corpora_dir.exists()

    created = runner.invoke(app, args)
    assert created.exit_code == 0, created.output
    data = json.loads(created.stdout)
    assert data["name"] == "manuals" and data["papers"] == data["chunks"] == data["added"] == 1
    assert data["modes"] == registry.status("manuals").modes
    assert data["modes"]["hybrid"] == {"state": "ready", "effective_mode": "hybrid"}
    duplicate = runner.invoke(app, args)
    assert duplicate.exit_code == EXIT_CONFLICT
    assert json.loads(duplicate.stderr)["error"]["code"] == "already_exists"


def test_folder_provenance_uses_committed_documents_after_removal_and_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "originals"
    folder.mkdir()
    (folder / "notes.txt").write_text("First.")
    (folder / "sub").mkdir()
    (folder / "sub" / "guide.md").write_text("Second.")
    (folder / "skipped.pdf").write_bytes(b"unreadable")

    def build(source: Path, workspace: Path, **_kwargs: object) -> dict[str, int]:
        assert source == folder.resolve()
        _create_populated_workspace(workspace, extended_schema=False)
        with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db, db:
            db.execute("UPDATE papers SET source_path='notes.txt' WHERE id=1")
            db.execute("INSERT INTO papers (id, source_path) VALUES (2, 'sub/guide.md')")
        return {"papers": 2, "chunks": 1, "added": 2}

    monkeypatch.setattr("chatty.cli.index_documents", build)
    monkeypatch.setattr(EmbeddingModel, "ready", lambda *_: True)
    create = ["corpus", "create", "pilot", "--from-folder", str(folder), "--json"]
    result = runner.invoke(app, [*create, "--provenance"])
    assert result.exit_code == 0, result.output
    created = json.loads(result.stdout)
    expected = [{"file": "notes.txt", "paper_id": 1}, {"file": "sub/guide.md", "paper_id": 2}]
    assert created["provenance"]["documents"] == expected
    folder.rename(tmp_path / "moved")
    status = ["corpus", "status", "pilot", "--json"]
    assert "documents" not in json.loads(runner.invoke(app, status).stdout)["provenance"]
    full = [*status, "--provenance"]
    assert json.loads(runner.invoke(app, full).stdout)["provenance"] == created["provenance"]
    with closing(sqlite3.connect(Path(created["path"]) / "sqlite/litkit.sqlite3")) as db, db:
        db.executemany(
            "INSERT INTO papers (id, source_path) VALUES (?, ?)",
            [
                (3, "notes.txt"),
                (4, "/private/target.txt"),
                (5, "../other.txt"),
                (6, r"C:\private\target.txt"),
                (7, None),
                (8, "file:///private/document.pdf"),
                (9, "tar:///private/data.tar!/old.xml"),
                (10, "file:/private/target.txt"),
                (11, "A:notes.pdf"),
            ],
        )
    updated = json.loads(runner.invoke(app, full).stdout)["provenance"]
    assert updated["documents"] == [
        *expected,
        {"file": "notes.txt", "paper_id": 3},
        {"file": "A:notes.pdf", "paper_id": 11},
    ]


def test_create_from_folder_rejects_bad_sources_and_conflicts_without_creation(
    tmp_path: Path,
) -> None:
    args = ["corpus", "create", "notes", "--json", "--from-folder"]
    for path in (tmp_path / "absent", tmp_path):
        rejected = runner.invoke(app, [*args, str(path)])
        assert rejected.exit_code == EXIT_USAGE
        assert json.loads(rejected.stderr)["error"]["code"] == "invalid_argument"

    (tmp_path / "note.txt").write_text("Level the gauge.")
    for options in (["--example"], ["--topic", "weather"], ["--seed", "PMC123"]):
        rejected = runner.invoke(app, [*args, str(tmp_path), *options])
        assert rejected.exit_code == EXIT_USAGE
        assert "--from-folder" in json.loads(rejected.stderr)["error"]["message"]
    assert not Config().get_corpora_dir().exists()

    ext = tmp_path / "external"
    ext.mkdir()
    registry = CorpusRegistry(Config().get_corpora_dir())
    registry.attach("NOTES", ext, read_only=True)
    duplicate = runner.invoke(app, [*args, str(tmp_path)])
    assert duplicate.exit_code == EXIT_CONFLICT and list(ext.iterdir()) == []


def test_create_from_folder_failure_provides_runnable_resume_command(tmp_path: Path) -> None:
    (tmp_path / "note.txt").write_text("Level the gauge.")
    with patch("chatty.cli.index_documents", side_effect=OfflineModeError("Model is missing")):
        res = runner.invoke(
            app, ["corpus", "create", "notes", "--from-folder", str(tmp_path), "--json"]
        )
    assert res.exit_code == EXIT_OFFLINE
    error = json.loads(res.stderr)["error"]
    assert error["code"] == "offline_mode"
    argv = error["remedies"][0]["argv"]
    assert argv == ["chatty", "index", str(tmp_path.resolve()), "--corpus", "notes", "--json"]
    with patch("chatty.cli.index_documents", return_value={"papers": 1, "chunks": 1, "added": 1}):
        resumed = runner.invoke(app, argv[1:])
    assert resumed.exit_code == 0 and json.loads(resumed.stdout)["corpus"] == "notes"


def test_create_from_folder_checks_hybrid_after_indexing(tmp_path: Path) -> None:
    (tmp_path / "note.txt").write_text("Level the gauge.")
    with patch("chatty.cli.index_documents", return_value={"papers": 1, "chunks": 1, "added": 1}):
        res = runner.invoke(
            app, ["corpus", "create", "empty", "--from-folder", str(tmp_path), "--json"]
        )
    assert res.exit_code == 1
    assert "Hybrid retrieval is unavailable" in json.loads(res.stderr)["error"]["message"]


def test_corpus_add_local_path_supplies_index_command_without_importing(tmp_path: Path) -> None:
    folder = tmp_path / "source notes"
    rejected = runner.invoke(app, ["corpus", "add", "manuals", str(folder), "--dry-run", "--json"])
    assert rejected.exit_code == EXIT_USAGE
    error = json.loads(rejected.stderr)["error"]
    assert error["remedies"] == [
        {
            "kind": "run_command",
            "argv": [
                "chatty",
                "index",
                str(folder.resolve()),
                "--corpus",
                "manuals",
                "--dry-run",
                "--json",
            ],
        }
    ]
    assert not Config().get_corpora_dir().exists()


def test_research_mode_survives_creation_and_legacy_reads(tmp_path: Path) -> None:
    args = ["corpus", "create", "field-notes", "--mode", "research", "--json"]
    created = runner.invoke(app, args)
    assert created.exit_code == 0, created.output
    data = json.loads(created.stdout)
    manifest = Path(data["path"]) / CORPUS_MANIFEST_FILE
    fields = json.loads(manifest.read_text())
    assert data["mode"] == fields.pop("mode") == "research"
    manifest.write_text(json.dumps(fields), encoding="utf-8")
    before = manifest.read_bytes()
    status = runner.invoke(app, ["corpus", "status", "field-notes", "--json"])
    listing = runner.invoke(app, ["corpus", "list", "--json"])
    assert json.loads(status.stdout)["mode"] == "research"
    assert json.loads(listing.stdout)["corpora"][0]["mode"] == "research"
    assert manifest.read_bytes() == before
    external = tmp_path / "external"
    external.mkdir()
    (external / CORPUS_MANIFEST_FILE).write_text('{"mode":"archival"}')
    attached = runner.invoke(
        app, ["corpus", "attach", "archive", "--path", str(external), "--read-only", "--json"]
    )
    assert json.loads(attached.stdout)["mode"] == "archival"
    assert (
        runner.invoke(app, ["corpus", "create", "invalid", "--mode", "unknown"]).exit_code
        == EXIT_USAGE
    )


def test_attach_rejects_invalid_mode_without_registering(tmp_path: Path) -> None:
    directory = tmp_path / "shared"
    directory.mkdir()
    manifest = directory / CORPUS_MANIFEST_FILE
    manifest.write_text('{"mode":null,"read_only":true,"description":"shared"}')
    original = manifest.read_bytes()
    result = runner.invoke(app, ["corpus", "attach", "archive", "--path", str(directory), "--json"])
    assert result.exit_code != 0 and json.loads(result.stderr)["error"]["code"] == "corrupt_corpus"
    assert json.loads(runner.invoke(app, ["corpus", "list", "--json"]).stdout)["corpora"] == []
    assert manifest.read_bytes() == original


class TestSharedModelCache:
    """Verify shared global HF_HOME cache default and overrides."""

    def test_defaults_to_shared_chatty_suite_cache(self, tmp_path: Path) -> None:
        expected = (Path.home() / ".cache" / "chatty-suite" / "hf_cache").resolve()
        assert default_hf_cache() == expected
        assert model_cache() == expected
        # Different workspaces resolve to the exact same shared cache.
        assert model_cache(tmp_path / "kras") == expected
        assert model_cache(tmp_path / "hiv") == expected

    def test_upgraded_workspace_keeps_its_model_cache_until_shared_cache_exists(
        self, tmp_path: Path
    ) -> None:
        # Earlier releases downloaded models into <workspace>/hf_cache.
        legacy = tmp_path / "workspace" / "hf_cache"
        (legacy / "hub").mkdir(parents=True)
        assert model_cache(tmp_path / "workspace") == legacy.resolve()
        assert model_cache(tmp_path / "new-corpus") == default_hf_cache()

        default_hf_cache().mkdir(parents=True)
        assert model_cache(tmp_path / "workspace") == default_hf_cache()

    def test_explicit_hf_home_overrides_default(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        custom = tmp_path / "site-hf-cache"
        monkeypatch.setenv("HF_HOME", str(custom))
        assert model_cache(tmp_path / "corpus-a") == custom.resolve()

    def test_models_json_and_offline_mode_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
        monkeypatch.setattr(EmbeddingModel, "ready", lambda *_: False)
        monkeypatch.setattr(HubModel, "snapshot", lambda *_: tmp_path / "missing")

        status = runner.invoke(app, ["models", "--json"])
        assert status.exit_code == 0, status.output
        data = json.loads(status.stdout)
        assert Path(data["hf_cache"]) == default_hf_cache()
        assert data["all_ready"] is False
        assert len(data["models"]) == 2

        download = runner.invoke(app, ["models", "--download", "--json"])
        assert download.exit_code == EXIT_OFFLINE
        assert download.stdout.strip() == ""
        err = json.loads(download.stderr)
        assert err["error"]["code"] == "offline_mode"


class TestCorpusRegistryCLI:
    """Test named corpora lifecycle, isolation, attach, status, and delete safety."""

    def test_config_default_and_env_corpora_dir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert Config().corpora_dir == DEFAULT_CORPORA_DIR
        assert Config().get_corpora_dir() == Path.home() / "Chatty" / "corpora"

        custom = tmp_path / "my-corpora"
        monkeypatch.setenv("CHATTY_CORPORA_DIR", str(custom))
        assert Config().get_corpora_dir() == custom

    def test_create_list_status_and_strict_isolation(self) -> None:
        # Empty list works before corpora_dir even exists.
        empty = runner.invoke(app, ["corpus", "list", "--json"])
        assert empty.exit_code == 0
        empty_data = json.loads(empty.stdout)
        assert empty_data["corpora"] == []
        assert Path(empty_data["hf_cache"]) == default_hf_cache()

        # Create two distinct corpora.
        c1 = runner.invoke(
            app,
            ["corpus", "create", "kras-signaling", "--description", "KRAS MAPK/PI3K", "--json"],
        )
        assert c1.exit_code == 0, c1.output
        d1 = json.loads(c1.stdout)
        assert d1["name"] == "kras-signaling"
        assert d1["description"] == "KRAS MAPK/PI3K"
        assert d1["managed"] is True
        assert d1["read_only"] is False
        assert Path(d1["hf_cache"]) == default_hf_cache()

        p1 = Path(d1["path"])
        assert (p1 / CORPUS_MANIFEST_FILE).is_file()
        assert "--corpus kras-signaling" in (p1 / "AGENTS.md").read_text(encoding="utf-8")
        for subdir in CORPUS_SUBDIRS:
            assert (p1 / subdir).is_dir()
        if os.name != "nt":
            assert (p1.stat().st_mode & 0o077) == 0
            assert ((p1 / CORPUS_MANIFEST_FILE).stat().st_mode & 0o077) == 0

        c2 = runner.invoke(app, ["corpus", "create", "pd1-tcr", "--json"])
        assert c2.exit_code == 0
        p2 = Path(json.loads(c2.stdout)["path"])
        assert p1 != p2

        # Populate only kras-signaling and verify strict on-disk isolation.
        _create_populated_workspace(p1, extended_schema=True)

        st1 = runner.invoke(app, ["corpus", "status", "kras-signaling", "--json"])
        assert st1.exit_code == 0
        s1 = json.loads(st1.stdout)
        assert s1["index_ready"] is True
        assert s1["papers_indexed"] == 1
        assert s1["chunks_indexed"] == 1
        assert s1["tar_count"] == 1
        assert set(s1["metadata_columns"]["papers"]) == {"doi", "year", "authors", "journal"}
        assert s1["metadata_columns"]["chunks"] == ["section"]

        st2 = runner.invoke(app, ["corpus", "status", "pd1-tcr", "--json"])
        assert st2.exit_code == 0
        s2 = json.loads(st2.stdout)
        assert s2["index_ready"] is False
        assert s2["papers_indexed"] == 0
        assert s2["chunks_indexed"] == 0
        assert s2["missing_indices"] == ["papers.faiss", "chunks.faiss"]

        listed = runner.invoke(app, ["corpus", "list", "--json"])
        assert listed.exit_code == 0
        names = [c["name"] for c in json.loads(listed.stdout)["corpora"]]
        assert names == ["kras-signaling", "pd1-tcr"]

    def test_duplicate_and_invalid_corpus_names(self) -> None:
        assert runner.invoke(app, ["corpus", "create", "hiv", "--json"]).exit_code == 0

        dup = runner.invoke(app, ["corpus", "create", "HIV", "--json"])
        assert dup.exit_code == EXIT_CONFLICT
        assert json.loads(dup.stderr)["error"]["code"] == "already_exists"

        for bad in ("../escape", "a/b", ".hidden", "registry.json", "bad name"):
            res = runner.invoke(app, ["corpus", "create", bad, "--json"])
            assert res.exit_code == EXIT_USAGE, (bad, res.output)
            assert json.loads(res.stderr)["error"]["code"] == "invalid_argument"

    def test_attach_read_only_never_writes_and_delete_only_detaches(self, tmp_path: Path) -> None:
        external = tmp_path / "shared-pmc-oa"
        _create_populated_workspace(external, extended_schema=False)

        # Make external directory read-only on POSIX to guarantee zero writes.
        if os.name != "nt":
            external.chmod(0o555)
        try:
            att = runner.invoke(
                app,
                [
                    "corpus",
                    "attach",
                    "pmc-oa",
                    "--path",
                    str(external),
                    "--read-only",
                    "--description",
                    "Shared PMC OA snapshot",
                    "--json",
                ],
            )
            assert att.exit_code == 0, (att.stdout, att.stderr)
            att_data = json.loads(att.stdout)
            assert att_data["managed"] is False
            assert att_data["read_only"] is True
            assert Path(att_data["path"]) == external.resolve()
            assert not (external / CORPUS_MANIFEST_FILE).exists()
            assert not (external / "AGENTS.md").exists()

            status = runner.invoke(app, ["corpus", "status", "pmc-oa", "--json"])
            assert status.exit_code == 0
            st_data = json.loads(status.stdout)
            assert st_data["index_ready"] is True
            assert st_data["read_only"] is True
            assert st_data["papers_indexed"] == 1
            assert st_data["metadata_columns"] == {"papers": [], "chunks": []}

            # Indexing into a read-only attached corpus must fail fast with read_only error.
            idx = runner.invoke(app, ["index", "--example", "--corpus", "pmc-oa", "--json"])
            assert idx.exit_code == EXIT_CONFLICT
            assert json.loads(idx.stderr)["error"]["code"] == "read_only"

            # Delete without --yes fails fast with confirmation_required.
            no_yes = runner.invoke(app, ["corpus", "delete", "pmc-oa", "--json"])
            assert no_yes.exit_code == EXIT_CONFIRMATION_REQUIRED
            assert json.loads(no_yes.stderr)["error"]["code"] == "confirmation_required"

            # Delete with --yes detaches ONLY and preserves external files!
            det = runner.invoke(app, ["corpus", "delete", "pmc-oa", "--yes", "--json"])
            assert det.exit_code == 0
            det_data = json.loads(det.stdout)
            assert det_data["detached"] is True
            assert det_data["deleted_files"] is False
            assert (external / "sqlite" / "litkit.sqlite3").is_file()
        finally:
            if os.name != "nt":
                external.chmod(0o755)

    def test_delete_managed_corpus_removes_files_with_yes(self) -> None:
        created = json.loads(
            runner.invoke(app, ["corpus", "create", "temp-topic", "--json"]).stdout
        )
        corpus_path = Path(created["path"])
        assert corpus_path.is_dir()

        # Non-interactive delete without --yes must not prompt or delete.
        refused = runner.invoke(app, ["corpus", "delete", "temp-topic"])
        assert refused.exit_code == EXIT_CONFIRMATION_REQUIRED
        assert corpus_path.is_dir()

        deleted = runner.invoke(app, ["corpus", "delete", "temp-topic", "--yes", "--json"])
        assert deleted.exit_code == 0
        payload = json.loads(deleted.stdout)
        assert payload["deleted_files"] is True
        assert payload["detached"] is False
        assert not corpus_path.exists()

        missing = runner.invoke(app, ["corpus", "status", "temp-topic", "--json"])
        assert missing.exit_code == EXIT_NOT_FOUND
        assert json.loads(missing.stderr)["error"]["code"] == "not_found"

    def test_attach_missing_path_returns_not_found(self, tmp_path: Path) -> None:
        res = runner.invoke(
            app,
            ["corpus", "attach", "missing", "--path", str(tmp_path / "nope"), "--json"],
        )
        assert res.exit_code == EXIT_NOT_FOUND
        assert json.loads(res.stderr)["error"]["code"] == "not_found"


class TestCorpusFlagAcrossCommands:
    """Verify --corpus <name> works across chat, doctor, workspace, and index."""

    def test_chat_corpus_sets_workspace_and_enables_litkit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        created = json.loads(runner.invoke(app, ["corpus", "create", "kras-chat", "--json"]).stdout)
        monkeypatch.setenv("OPENAI_BASE_URL", "https://api.test/v1")
        monkeypatch.setenv("OPENAI_API_KEY", "secret")

        with patch("chatty.ui.app.main") as mock_main:
            res = runner.invoke(app, ["chat", "--corpus", "kras-chat"])
            assert res.exit_code == 0, res.output
            mock_main.assert_called_once()
            cfg = mock_main.call_args.kwargs["config_with_sources"].config
            assert Path(cfg.get_rag_workspace()).resolve() == Path(created["path"]).resolve()
            assert cfg.rag_provider == "litkit"

    def test_chat_unknown_corpus_fails_cleanly(self) -> None:
        res = runner.invoke(app, ["chat", "--corpus", "does-not-exist"])
        assert res.exit_code == EXIT_NOT_FOUND

    @pytest.mark.parametrize("as_json", [False, True])
    def test_index_missing_corpus_explains_local_folder_build(
        self, tmp_path: Path, as_json: bool
    ) -> None:
        args = ["index", str(tmp_path), "--corpus", "my-papers"]
        res = runner.invoke(app, [*args, "--json"] if as_json else args)
        assert res.exit_code == EXIT_NOT_FOUND
        if as_json:
            error = json.loads(res.stderr)["error"]
            assert error["code"] == "not_found"
            assert error["details"]["corpus"] == "my-papers"
            message = error["message"]
        else:
            message = res.stderr
        assert "chatty corpus list" in message
        assert "chatty corpus create my-papers --from-folder FOLDER" in message

    def test_doctor_retrieval_with_corpus_and_json(self, monkeypatch: pytest.MonkeyPatch) -> None:
        created = json.loads(runner.invoke(app, ["corpus", "create", "kras-doc", "--json"]).stdout)
        _create_populated_workspace(Path(created["path"]))
        monkeypatch.setattr(EmbeddingModel, "ready", lambda *_: True)

        res = runner.invoke(app, ["doctor", "--retrieval", "--corpus", "kras-doc", "--json"])
        assert res.exit_code == 0, res.output
        data = json.loads(res.stdout)
        assert data["ok"] is True
        assert data["corpus"] == "kras-doc"
        assert Path(data["workspace"]).resolve() == Path(created["path"]).resolve()
        assert Path(data["hf_cache"]) == default_hf_cache()

        bad = runner.invoke(app, ["doctor", "--retrieval", "--corpus", "ghost", "--json"])
        assert bad.exit_code == EXIT_NOT_FOUND
        assert json.loads(bad.stderr)["error"]["code"] == "not_found"

    def test_workspace_and_index_json_with_corpus(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        created = json.loads(runner.invoke(app, ["corpus", "create", "kras-idx", "--json"]).stdout)
        corpus_path = Path(created["path"]).resolve()

        ws = runner.invoke(app, ["workspace", "--corpus", "kras-idx"])
        assert ws.exit_code == 0
        assert Path(ws.stdout.strip()).resolve() == corpus_path

        docs = tmp_path / "docs"
        docs.mkdir()
        (docs / "note.txt").write_text("KRAS note")

        def fake_index(source: Path, workspace: Path, **kwargs: object) -> dict[str, int]:
            assert source == docs.resolve()
            assert workspace == corpus_path
            report = kwargs["report"]
            assert callable(report)
            report("Indexed 1 document.")
            return {"papers": 1, "chunks": 3, "added": 1}

        monkeypatch.setattr("chatty.cli.index_documents", fake_index)
        res = runner.invoke(app, ["index", str(docs), "--corpus", "kras-idx", "--json"])
        assert res.exit_code == 0, (res.stdout, res.stderr)
        data = json.loads(res.stdout)
        assert data["corpus"] == "kras-idx"
        assert Path(data["workspace"]).resolve() == corpus_path
        assert data["papers"] == 1
        assert data["chunks"] == 3
        assert data["added"] == 1
        assert data["messages"] == [
            "Indexed 1 document.",
            'Next: run chatty retrieve "your question" --corpus kras-idx or chatty chat --corpus kras-idx.',
        ]

    def test_registry_handles_missing_attached_target_in_list(self, tmp_path: Path) -> None:
        ext = tmp_path / "ephemeral"
        ext.mkdir()
        reg = CorpusRegistry(Config().get_corpora_dir())
        reg.attach("ephemeral", ext, read_only=True)
        ext.rmdir()

        listed = runner.invoke(app, ["corpus", "list", "--json"])
        assert listed.exit_code == 0
        item = json.loads(listed.stdout)["corpora"][0]
        assert item["name"] == "ephemeral"
        assert item["exists"] is False
        assert item["index_ready"] is False


class TestReviewRegressions:
    """Regression tests covering isolation, corruption, read-only inheritance, and JSON errors."""

    def test_corrupt_manifest_does_not_brick_healthy_corpora(self) -> None:
        assert runner.invoke(app, ["corpus", "create", "healthy", "--json"]).exit_code == 0
        broken_dir = Path(
            json.loads(runner.invoke(app, ["corpus", "create", "broken", "--json"]).stdout)["path"]
        )
        (broken_dir / CORPUS_MANIFEST_FILE).write_text("{not valid json", encoding="utf-8")

        # Healthy corpus remains fully accessible via get/status/list.
        st = runner.invoke(app, ["corpus", "status", "healthy", "--json"])
        assert st.exit_code == 0
        assert json.loads(st.stdout)["name"] == "healthy"

        listed = runner.invoke(app, ["corpus", "list", "--json"])
        assert listed.exit_code == 0
        assert [c["name"] for c in json.loads(listed.stdout)["corpora"]] == ["healthy"]

        # Corrupt managed corpus can still be cleaned up with --yes.
        deleted = runner.invoke(app, ["corpus", "delete", "broken", "--yes", "--json"])
        assert deleted.exit_code == 0
        assert not broken_dir.exists()

    def test_attach_inherits_read_only_and_metadata_from_external_manifest(
        self, tmp_path: Path
    ) -> None:
        external = tmp_path / "hpc-corpus"
        _create_populated_workspace(external)
        (external / CORPUS_MANIFEST_FILE).write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "name": "hpc-corpus",
                    "description": "HPC-built snapshot",
                    "read_only": True,
                    "provenance": {"cluster": "chicoma"},
                }
            ),
            encoding="utf-8",
        )

        res = runner.invoke(
            app, ["corpus", "attach", "hpc-shared", "--path", str(external), "--json"]
        )
        assert res.exit_code == 0
        data = json.loads(res.stdout)
        assert data["read_only"] is True
        assert data["description"] == "HPC-built snapshot"
        assert data["provenance"] == {"cluster": "chicoma"}

        # workspace --example refuses read-only corpus.
        ws = runner.invoke(app, ["workspace", "--example", "--corpus", "hpc-shared"])
        assert ws.exit_code == EXIT_CONFLICT

    def test_read_only_managed_corpus_cannot_be_deleted(self) -> None:
        created = json.loads(
            runner.invoke(app, ["corpus", "create", "locked-managed", "--json"]).stdout
        )
        manifest_path = Path(created["path"]) / CORPUS_MANIFEST_FILE
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["read_only"] = True
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        res = runner.invoke(app, ["corpus", "delete", "locked-managed", "--yes", "--json"])
        assert res.exit_code == EXIT_CONFLICT
        assert json.loads(res.stderr)["error"]["code"] == "read_only"
        assert Path(created["path"]).is_dir()

    def test_differently_cased_name_is_not_found_and_cannot_delete_a_read_only_corpus(
        self,
    ) -> None:
        created = json.loads(runner.invoke(app, ["corpus", "create", "locked", "--json"]).stdout)
        manifest_path = Path(created["path"]) / CORPUS_MANIFEST_FILE
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["read_only"] = True
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        for command in (["corpus", "status", "LOCKED"], ["corpus", "delete", "LOCKED", "--yes"]):
            res = runner.invoke(app, [*command, "--json"])
            assert res.exit_code == EXIT_NOT_FOUND, res.output
            error = json.loads(res.stderr)["error"]
            assert error["code"] == "not_found"
            assert error["details"]["close_matches"] == ["locked"]
        assert manifest_path.is_file()

    @pytest.mark.parametrize("damage", [{"name": "OLD"}, {"mode": None}, {"schema_version": "bad"}])
    def test_delete_honors_read_only_even_with_invalid_metadata(
        self, tmp_path: Path, damage: dict[str, object]
    ) -> None:
        registry = CorpusRegistry(tmp_path)
        path = registry.create("locked").path / CORPUS_MANIFEST_FILE
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest.update(damage, read_only=True)
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with pytest.raises(CorpusError) as err:
            registry.delete("locked")
        assert err.value.code == "read_only"
        assert path.is_file()

    def test_delete_stops_when_manifest_cannot_be_read(self, tmp_path: Path) -> None:
        registry = CorpusRegistry(tmp_path)
        path = registry.create("locked").path / CORPUS_MANIFEST_FILE
        with (
            patch.object(Path, "read_text", side_effect=PermissionError),
            pytest.raises(CorpusError),
        ):
            registry.delete("locked")
        assert path.is_file()

    def test_exact_lookup_without_directory_listing(self, tmp_path: Path) -> None:
        registry = CorpusRegistry(tmp_path)
        record = registry.create("known")
        with (
            patch("os.listdir", side_effect=AssertionError),
            patch("os.scandir", side_effect=AssertionError),
        ):
            assert registry.get("known").path == record.path

    def test_renamed_corpus_without_directory_listing(self, tmp_path: Path) -> None:
        registry = CorpusRegistry(tmp_path)
        registry.create("alpha").path.rename(tmp_path / "ALPHA")
        with patch.object(Path, "iterdir", side_effect=PermissionError):
            with pytest.raises(CorpusError) as error:
                registry.get("alpha")
            assert error.value.code == "not_found"
            assert error.value.details["close_matches"] == []
            assert registry.list_corpora(only=["alpha"]) == []

    @pytest.mark.skipif(sys.platform == "win32", reason="Requires POSIX search permissions")
    def test_search_only_corpus_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        registry = CorpusRegistry(tmp_path)
        corpus = registry.create("alpha").path
        mode = corpus.stat().st_mode
        try:
            corpus.chmod(0o100)
            assert registry.get("alpha").path == corpus
            if sys.platform == "darwin":
                # Some Python builds omit the flag even on recent macOS.
                monkeypatch.delattr(os, "O_SEARCH", raising=False)
                assert registry.get("alpha").path == corpus
        finally:
            corpus.chmod(mode)

    def test_case_only_manual_rename_invalidates_the_old_name(self, tmp_path: Path) -> None:
        registry = CorpusRegistry(tmp_path)
        original = registry.create("alpha").path
        manifest = original / CORPUS_MANIFEST_FILE
        data = json.loads(manifest.read_bytes())
        manifest.write_text(json.dumps({**data, "read_only": True}), encoding="utf-8")
        renamed = original.rename(tmp_path / "ALPHA")

        assert registry.list_corpora() == []
        assert registry.list_corpora(only=["alpha", "ALPHA"]) == []
        for name, status, deletion in (
            ("alpha", "not_found", "not_found"),
            ("ALPHA", "corrupt_corpus", "read_only"),
        ):
            with pytest.raises(CorpusError) as error:
                registry.get(name)
            assert error.value.code == status
            with pytest.raises(CorpusError) as error:
                registry.delete(name)
            assert error.value.code == deletion
        assert (renamed / CORPUS_MANIFEST_FILE).is_file()
        renamed.rename(original)
        assert registry.get("alpha").read_only

    def test_zero_byte_sqlite_is_not_index_ready(self) -> None:
        created = json.loads(
            runner.invoke(app, ["corpus", "create", "corrupt-db", "--json"]).stdout
        )
        ws = Path(created["path"])
        (ws / "indices" / "papers.faiss").write_bytes(b"FAISS")
        (ws / "indices" / "chunks.faiss").write_bytes(b"FAISS")
        (ws / "sqlite" / "litkit.sqlite3").write_bytes(b"")

        st = runner.invoke(app, ["corpus", "status", "corrupt-db", "--json"])
        assert st.exit_code == 0
        assert json.loads(st.stdout)["index_ready"] is False

    def test_doctor_with_explicit_empty_corpus_fails_even_when_rag_provider_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert runner.invoke(app, ["corpus", "create", "empty-doc", "--json"]).exit_code == 0
        monkeypatch.setenv("OPENAI_BASE_URL", "https://api.test/v1")
        monkeypatch.setenv("OPENAI_API_KEY", "secret")
        monkeypatch.setattr(EmbeddingModel, "ready", lambda *_: True)

        res = runner.invoke(
            app, ["doctor", "--corpus", "empty-doc", "--skip-connectivity", "--json"]
        )
        assert res.exit_code != 0
        data = json.loads(res.stdout)
        assert data["ok"] is False
        assert data["retrieval_optional"] is False

    def test_invalid_config_emits_structured_json_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bad_toml = tmp_path / "bad.toml"
        bad_toml.write_text("this is = [not valid toml\n", encoding="utf-8")
        monkeypatch.setenv("CHATTY_CONFIG", str(bad_toml))

        res = runner.invoke(app, ["corpus", "list", "--json"])
        assert res.exit_code == 1
        assert res.stdout.strip() == ""
        assert json.loads(res.stderr)["error"]["code"] == "invalid_config"

    def test_index_json_offline_mode_and_text_fetch_stderr_isolation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from types import SimpleNamespace

        from chatty.rag import indexing
        from chatty.rag.models import OfflineModeError

        assert runner.invoke(app, ["corpus", "create", "idx-err", "--json"]).exit_code == 0
        docs = tmp_path / "docs"
        docs.mkdir()
        (docs / "a.txt").write_text("hello")

        def raise_offline(*_args: object, **_kwargs: object) -> dict[str, int]:
            raise RuntimeError("offline") from OfflineModeError("HF_HUB_OFFLINE set")

        monkeypatch.setattr("chatty.cli.index_documents", raise_offline)
        off = runner.invoke(app, ["index", str(docs), "--corpus", "idx-err", "--json"])
        assert off.exit_code == EXIT_OFFLINE
        assert off.stdout.strip() == ""
        assert json.loads(off.stderr)["error"]["code"] == "offline_mode"

        # Restore real index_documents and simulate text-fetch writing stderr on failure.
        monkeypatch.setattr("chatty.cli.index_documents", indexing.index_documents)
        monkeypatch.setattr(indexing, "_command", lambda name: name)
        monkeypatch.setattr(HubModel, "ready", lambda *_: True)
        monkeypatch.setitem(
            __import__("sys").modules,
            "text_fetch.config",
            SimpleNamespace(get_pdf_backend=lambda **_: "fast", load_config=lambda: None),
        )
        monkeypatch.setattr(
            "chatty.rag.indexing.subprocess.run",
            lambda *_a, **_k: SimpleNamespace(
                returncode=1, stdout="", stderr="fatal parser error on bad.pdf"
            ),
        )
        failed = runner.invoke(app, ["index", str(docs), "--corpus", "idx-err", "--json"])
        assert failed.exit_code == 1
        assert failed.stdout.strip() == ""
        err = json.loads(failed.stderr)
        assert err["error"]["code"] == "internal_error"
        assert "fatal parser error on bad.pdf" in err["error"]["message"]

    def test_chatty_corpus_env_var_and_plain_outputs(self, monkeypatch: pytest.MonkeyPatch) -> None:
        created = json.loads(
            runner.invoke(
                app,
                ["corpus", "create", "env-corpus", "--description", "Env test", "--json"],
            ).stdout
        )
        _create_populated_workspace(Path(created["path"]))
        monkeypatch.setenv("CHATTY_CORPUS", "env-corpus")

        ws = runner.invoke(app, ["workspace"])
        assert ws.exit_code == 0
        assert Path(ws.stdout.strip()).resolve() == Path(created["path"]).resolve()

        plain_list = runner.invoke(app, ["corpus", "list"])
        assert plain_list.exit_code == 0
        assert "env-corpus" in plain_list.stdout and "Env test" in plain_list.stdout

        plain_status = runner.invoke(app, ["corpus", "status", "env-corpus"])
        assert plain_status.exit_code == 0
        assert "Index ready: yes" in plain_status.stdout
