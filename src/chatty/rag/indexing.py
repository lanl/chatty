"""Import local documents and append their passages to the workspace's LitKit index."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import sysconfig
import tarfile
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, closing, nullcontext
from enum import Enum
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from chatty.rag.background import BackgroundJob

from chatty.rag.litkit_provider import database_path, missing_indices
from chatty.rag.models import (
    PDF_MODEL,
    OfflineModeError,
    is_offline_mode,
    model_cache,
    prepare_assets,
    prepare_models,
)

HISTORY_EXAMPLE = Path("example/los-alamos")
EXAMPLE_SCAN = "truslow-project-y-excerpt.pdf"


class ImportPhase(Enum):
    PREPARE = "Preparing local import"
    IMPORT = "Importing documents"
    INDEX = "Building search indexes"

    @property
    def marker(self) -> str:
        """Private stderr marker for the MCP server's CLI subprocess."""
        return f"[chatty-import:{self.name}]"


class PartialImportError(RuntimeError):
    def __init__(self, missing: list[str], papers: int, chunks: int) -> None:
        self.details = {"missing_sources": sorted(missing), "papers": papers, "chunks": chunks}
        super().__init__(
            f"Indexed {papers} document{'s' if papers != 1 else ''} and "
            f"{chunks} passage{'s' if chunks != 1 else ''}. "
            f"Fix and retry {len(missing)} missing source(s): {', '.join(sorted(missing))}."
        )


def install_example(workspace: Path) -> Path:
    examples = Path(__file__).resolve().parents[1] / "examples"
    documents = examples / HISTORY_EXAMPLE.name
    files = [(examples / "rain-gauge.xml", Path("articles/rain-gauge.xml"))]
    files.extend((file, file.relative_to(examples)) for file in documents.glob("*.pdf"))
    manifest = documents / "manifest.json"
    files.append((manifest, manifest.relative_to(examples)))
    for file, relative in files:
        target = workspace / "example" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        content = file.read_bytes()
        try:
            with target.open("xb") as output:
                output.write(content)
        except FileExistsError:
            if target.read_bytes() != content:
                raise OSError(f"Existing example has different content: {target}") from None
    return workspace / HISTORY_EXAMPLE


def _command(name: str) -> str:
    # The installers expose shims, and an unrelated litkit also exists on PyPI.
    # Use the tools installed beside Chatty even when its venv isn't activated.
    executable = Path(sysconfig.get_path("scripts")) / (name + (".exe" if os.name == "nt" else ""))
    if not executable.is_file():
        raise RuntimeError(
            f"{name} is missing. Install Chatty with the indexing dependencies (chatty-cli[index])."
        )
    return str(executable)


def _source_key(path: Path) -> str:
    return hashlib.sha256(os.fsencode(os.path.normcase(str(path.resolve())))).hexdigest()


def _file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _published_example(workspace: Path, source: Path) -> dict[str, str]:
    """Recognize the bundled files indexed by the published standalone quickstart."""
    db_path = database_path(workspace)
    if not db_path.is_file():
        return {}
    examples = Path(__file__).resolve().parents[1] / "examples"
    known = {}
    # Older quickstarts installed the rain-gauge samples under documents.
    for folder in ("documents", HISTORY_EXAMPLE.name):
        documents = workspace / "example" / folder
        if not (source.is_relative_to(documents) or documents.is_relative_to(source)):
            continue
        bundled_dir = examples / folder
        with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as db:
            for bundled in _documents(bundled_dir):
                relative = bundled.relative_to(bundled_dir)
                archive = "sample.tar.gz" if folder == "documents" else bundled.stem + ".tar.gz"
                prefix = f"tar://{workspace / 'example/tars' / archive}!/"
                indexed = db.execute(
                    "SELECT 1 FROM files JOIN papers ON papers.id=files.paper_id "
                    "WHERE files.path=? AND papers.in_index=1",
                    (prefix + relative.as_posix() + ".xml",),
                ).fetchone()
                if indexed:
                    known[_source_key(documents / relative)] = _file_digest(bundled)
    return known


def _documents(source: Path, *, jats: bool = False) -> Iterator[Path]:
    if source.is_file():
        yield source
        return

    def on_error(error: OSError) -> None:
        raise error

    for parent, directories, names in os.walk(source, onerror=on_error):
        directories.sort()
        for name in sorted(names, key=lambda name: ((Path(parent) / name).is_symlink(), name)):
            path = Path(parent) / name
            if path.suffix.lower() in (
                {".xml", ".nxml"} if jats else {".md", ".markdown", ".pdf", ".txt"}
            ):
                yield path


def validate_document_folder(source: Path, workspace: Path) -> None:
    """Check a local folder before registering its new corpus."""
    if not source.is_dir():
        raise ValueError(f"Expected a document folder: {source}")
    _check_source_location(source, workspace, model_cache(workspace))
    if not any(path.is_file() for path in _documents(source)):
        raise ValueError(f"No readable Markdown, TXT or PDF documents found in {source}.")


def _check_source_location(source: Path, workspace: Path, cache: Path) -> None:
    if workspace.is_relative_to(source) or cache.is_relative_to(source):
        raise ValueError(
            "Choose a document folder that does not contain the workspace or model cache."
        )


def _stage_documents(
    source: Path,
    staged: Path,
    known: dict[str, str],
    report: Callable[[str], None],
    *,
    jats: bool = False,
    missing: list[str] | None = None,
) -> dict[str, tuple[str, str]]:
    """Preserve relative citations and snapshot only files that need conversion."""
    root = source if source.is_dir() else source.parent
    inputs: dict[str, tuple[str, str]] = {}
    scheduled: set[str] = set()
    seen = False
    for path in _documents(source, jats=jats):
        relative = path.relative_to(root)
        target = staged / relative
        try:
            key = _source_key(path)
            if not path.is_file():
                raise OSError("not a readable regular file")
            if key in scheduled:
                continue
            if key in known:
                if _file_digest(path) != known[key]:
                    raise ValueError(
                        f"{relative} has changed. Updates append new documents. "
                        "Select a fresh rag_workspace to reindex edited documents."
                    )
                seen = True
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            inputs[relative.as_posix() if jats else relative.as_posix() + ".xml"] = (
                key,
                _file_digest(target),
            )
            scheduled.add(key)
        except OSError as exc:
            target.unlink(missing_ok=True)
            if missing is not None:
                missing.append(relative.as_posix())
            report(f"Skipped {relative}: {exc}")
    if not inputs and not seen:
        kind = "JATS" if jats else "Markdown, TXT or PDF"
        raise ValueError(f"No readable {kind} documents found in {source}.")
    return inputs


def _import_local(
    source: Path,
    archive: Path,
    importer: str,
    options: list[str],
    env: dict[str, str],
    report: Callable[[str], None],
) -> None:
    run = subprocess.run(
        [importer, "corpus", "import", str(source), "--out", str(archive), *options],
        env=env,
        capture_output=True,
        encoding="utf-8",
    )
    if run.stdout.strip():
        report(run.stdout.strip().replace(f" into {archive}", ""))
    if run.returncode:
        tail = (run.stderr or "").strip()[-2000:]
        raise RuntimeError(f"Document import failed: {tail}")
    for line in (run.stderr or "").splitlines():
        if line.strip():
            report(line.rstrip())


def import_history_example(
    staged: Path,
    archive: Path,
    importer: str,
    options: list[str],
    env: dict[str, str],
    report: Callable[[str], None],
) -> None:
    """OCR the legacy scan in a disposable input folder, keeping native digital text."""
    with TemporaryDirectory(dir=staged.parent) as tmp:
        scan = (staged / EXAMPLE_SCAN).rename(Path(tmp) / EXAMPLE_SCAN)
        scan_options = [*options, "--ocr", "force"]
        if "--ocr-engine" not in options:
            scan_options.extend(("--ocr-engine", "tesseract"))
        if not any(_documents(staged)):
            _import_local(scan, archive, importer, scan_options, env, report)
            return
        _import_local(staged, archive, importer, options, env, report)
        scan_archive = Path(tmp) / "scan.tar"
        _import_local(scan, scan_archive, importer, scan_options, env, report)
        with tarfile.open(scan_archive, "r:") as source, tarfile.open(archive, "a:") as target:
            if source.getnames() != [scan.name + ".xml"]:
                raise ValueError(f"Expected one OCR record for {scan.name}")
            member = source.getmembers()[0]
            stream = source.extractfile(member)
            if stream is None:
                raise ValueError(f"Missing OCR text for {scan.name}")
            with stream:
                target.addfile(member, stream)


def _index_counts(workspace: Path) -> tuple[int, int]:
    uri = database_path(workspace).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        papers, chunks = db.execute(
            "SELECT (SELECT count(*) FROM papers WHERE in_index=1), "
            "(SELECT count(*) FROM chunks WHERE in_index=1)"
        ).fetchone()
    return int(papers), int(chunks)


def _build(command: list[str], env: dict[str, str], report: Callable[[str], None]) -> None:
    from litkit.embeddings.devices import detect_device

    device = str(detect_device())
    if device == "mps":
        # LitKit's default of 64 long passages exhausts GPU memory on smaller Macs.
        command = [*command, "--chunk-embed-bs", "8"]
    if sys.platform == "darwin":
        # The macOS PyTorch and FAISS wheels load separate OpenMP runtimes.
        # Higher inherited thread counts can segfault on both MPS and CPU.
        env = {**env, "OMP_NUM_THREADS": "1", "FAISS_NUM_THREADS": "1"}
    for selected in dict.fromkeys((device, "cpu")):
        report(f"Building the search index on {selected.upper()}...")
        # Preserve meaningful errors without sending pages of engine logs to first-time users.
        with TemporaryFile() as log:
            run = subprocess.run(
                [
                    *command,
                    "--embed-devices",
                    "auto"
                    if selected == "cuda" and env.get("CHATTY_SLURM_GPUS")
                    else ("cuda:0" if selected == "cuda" else selected),
                    *(
                        ["--embed-workers", env["CHATTY_SLURM_GPUS"]]
                        if selected == "cuda" and env.get("CHATTY_SLURM_GPUS")
                        else []
                    ),
                ],
                env={**env, "LITKIT_FORCE_DEVICE": selected, "PYTORCH_ENABLE_MPS_FALLBACK": "1"},
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            if run.returncode == 0:
                return
            if selected == "cpu":
                log.seek(max(0, log.tell() - 8192))
                raise RuntimeError(f"LitKit build failed:\n{log.read().decode('utf-8', 'replace')}")
            report(f"LitKit could not finish on {selected.upper()}. Retrying on CPU.")


def _check_job(workspace: Path, job: BackgroundJob | None) -> AbstractContextManager[None]:
    from chatty.hpc import collection_ticket
    from chatty.rag.background import read_job

    # The scheduler job must still own the exact generation issued to this
    # workspace. A removed/recreated corpus or a superseded job cannot enter.
    if job is not None and job.reply is None:
        if collection_ticket(workspace).get("run") != job.status["job_id"]:
            raise RuntimeError("This collection job no longer owns the corpus.")
        return job.track()
    if read_job(workspace).get("state") in {"building", "importing"}:
        raise RuntimeError(
            f"Another chatty index is running in {workspace}. Retry when it finishes."
        )
    if job is not None:
        # We hold the workspace index lock and have verified any prior queued
        # generation is terminal. Retire its ticket before publishing a local job.
        (workspace / "sources/slurm-index.json").unlink(missing_ok=True)
        return job.track()
    return nullcontext()


def index_documents(
    source: Path,
    workspace: Path,
    *,
    pdf_backend: str | None,
    ocr_engine: str | None,
    ocr: str | None = None,
    update: bool,
    report: Callable[[str], None],
    job: BackgroundJob | None = None,
    jats: bool = False,
    on_phase: Callable[[ImportPhase], None] | None = None,
) -> dict[str, int]:
    if on_phase:
        on_phase(ImportPhase.PREPARE)
    importer, litkit = _command("text-fetch"), _command("litkit")
    from filelock import FileLock, Timeout

    if not source.is_file() and not source.is_dir():
        raise ValueError(f"Document source does not exist: {source}")
    cache = model_cache(workspace)
    _check_source_location(source, workspace, cache)
    try:
        from text_fetch.config import get_pdf_backend, load_config
    except ImportError as exc:
        raise RuntimeError(
            "Install the indexing tools from this checkout with uv sync --locked --python 3.12 --extra index."
        ) from exc
    config = load_config()
    backend = get_pdf_backend(cli_value=pdf_backend, config=config)
    history_example = source == workspace / HISTORY_EXAMPLE and backend == "fast"
    if history_example:
        from text_fetch.config import get_setting

        # An unset mode enables the per-document defaults in the bundled demo.
        ocr = (get_setting("ocr.mode", cli_value=ocr, config=config) or "").strip().lower() or None
        ocr_engine = (
            get_setting("ocr.engine", cli_value=ocr_engine, config=config) or ""
        ).strip().lower() or None
    rich = backend == "docling"
    directory = workspace / "tars" / "chatty"
    directory.mkdir(parents=True, exist_ok=True)
    try:
        # A fast compute node can enter while its submitter is returning from
        # scontrol release. Only that enrolled job waits for the short handoff.
        timeout = 90 if job is not None and job.reply is None else 0
        lock = FileLock(directory / ".chatty-index.lock").acquire(timeout=timeout)
    except Timeout as exc:
        raise RuntimeError(
            f"Another chatty index is running in {workspace}. Retry when it finishes."
        ) from exc
    with (
        lock,
        _check_job(workspace, job),
        TemporaryDirectory(dir=directory) as staging,
        TemporaryDirectory(dir=os.environ.get("CHATTY_INDEX_SCRATCH") or staging) as scratch,
    ):
        batches = sorted(directory.glob("batch-*"))
        known = _published_example(workspace, source)
        for batch in batches:
            if not (batch / "documents.tar").is_file():
                raise ValueError(f"Missing archive in {batch}. Restore the batch before updating.")
            records = json.loads((batch / "sources.json").read_bytes())
            if not isinstance(records, dict) or not all(
                isinstance(v, str) for v in records.values()
            ):
                raise ValueError(f"Invalid source records in {batch}.")
            known.update(records)
        staging_path = Path(staging)
        staged = Path(scratch) / "documents"
        missing: list[str] = []
        inputs = _stage_documents(source, staged, known, report, jats=jats, missing=missing)
        needs_pdf_model = rich and any(name.lower().endswith(".pdf.xml") for name in inputs)
        if (
            backend == "grobid"
            and any(name.casefold().endswith(".pdf.xml") for name in inputs)
            and is_offline_mode()
        ):
            raise OfflineModeError(
                "GROBID sends PDFs to an HTTP service. Use --pdf-backend fast or docling for offline PDF conversion."
            )
        if job is None:
            for message in prepare_models(workspace, with_pdf=rich):
                report(message)
        elif needs_pdf_model:
            for message in prepare_assets(cache, (PDF_MODEL,)):
                report(message)
        # Both tools must use the same model cache and workspace as Chatty. All
        # requested downloads are complete before the document converters start.
        env = {
            **os.environ,
            "LITKIT_WORKSPACE": str(workspace),
            "HF_HOME": str(cache),
            "HF_HUB_OFFLINE": "1",
            "PYTHONIOENCODING": "utf-8",
        }
        # LitKit verifies the local PID is dead before reclaiming a crashed writer.
        # Leave an explicit HPC guard policy under the operator's control.
        env.setdefault("LITKIT_WRITER_GUARD_TTL", "1")
        added = 0
        if inputs:
            pending = staging_path / "batch"
            pending.mkdir()
            converted = pending / "documents.tar"
            if jats:
                with tarfile.open(converted, "w:") as archive:
                    for name in sorted(inputs):
                        archive.add(staged / name, arcname=name, recursive=False)
            else:
                options = ["--pdf-backend", backend]
                if ocr_engine:
                    options.extend(("--ocr-engine", ocr_engine))
                if ocr:
                    options.extend(("--ocr", ocr))
                if rich and (job is None or needs_pdf_model):
                    env["TEXT_FETCH_DOCLING_RUNTIME"] = "transformers"
                    options.extend(("--docling-model", str(PDF_MODEL.snapshot(cache))))
                if on_phase:
                    on_phase(ImportPhase.IMPORT)
                report(f"Importing documents from {source}...")
                if (
                    history_example
                    and ocr is None
                    and ocr_engine != "off"
                    and (staged / EXAMPLE_SCAN).is_file()
                ):
                    import_history_example(staged, converted, importer, options, env, report)
                else:
                    _import_local(staged, converted, importer, options, env, report)
            # Keep only successful imports. A failed PDF can be fixed and retried.
            with tarfile.open(converted, "r:") as archive:
                try:
                    imported = dict(inputs[member.name] for member in archive)
                except KeyError as exc:
                    raise ValueError(f"Unexpected source in the imported archive: {exc}") from exc
            missing.extend(
                name if jats else name.removesuffix(".xml")
                for name, (key, _) in inputs.items()
                if key not in imported
            )
            if not imported:
                raise RuntimeError("The importer produced no documents.")
            (pending / "sources.json").write_text(json.dumps(imported), encoding="utf-8")
            destination = directory / f"batch-{len(batches):08d}"
            pending.rename(destination)
            batches.append(destination)
            added = len(imported)

        # Relative manifest entries also work in workspace names containing '#'.
        pending_manifest = staging_path / "archives.txt"
        pending_manifest.write_text(
            "".join(f"{batch.name}/documents.tar\n" for batch in batches), encoding="utf-8"
        )
        manifest = directory / "archives.txt"
        pending_manifest.replace(manifest)
        large = len(known) + added >= 10_000
        build = [
            litkit,
            "--build-only",
            "--faiss-writer",
            "--strict-ingest",
            "--tar-dir",
            str(directory),
            "--tar-manifest",
            str(manifest),
            "--papers-index",
            "hnsw" if large else "flat",
            "--chunks-index",
            "ivfpq" if large else "flat",
            "--parse-workers",
            "1",
        ]
        if update or database_path(workspace).exists():
            build.append("--update")
        if batches:
            # Keep extracted table cells searchable in local builds. LitKit bounds their size.
            env.setdefault("LITKIT_INCLUDE_TABLES", "1")
            if job is not None:
                ingest = subprocess.run(
                    [sys.executable, "-m", "chatty.rag.text_ingest", str(workspace), str(manifest)],
                    env=env,
                    capture_output=True,
                )
                if ingest.returncode:
                    raise RuntimeError(
                        f"Text import failed: {ingest.stderr[-2000:].decode('utf-8', 'replace')}"
                    )
                job.ready(added)
                for message in prepare_models(workspace, with_pdf=False):
                    report(message)
                if "--update" not in build:
                    build.append("--update")
            if on_phase:
                on_phase(ImportPhase.INDEX)
            _build(build, env, report)
        elif job is not None:
            job.ready(added)
        if missing_indices(workspace):
            raise RuntimeError("LitKit finished without both search indices.")
        papers, chunks = _index_counts(workspace)
        if not papers or not chunks:
            raise RuntimeError("The index contains no searchable passages.")
        if job is None and (workspace / "job_status.json").is_file():
            from chatty.corpora.registry import _write_json_atomic
            from chatty.rag.background import read_job

            previous = read_job(workspace)
            if previous:
                previous.update(
                    state="complete",
                    exact_ready=True,
                    total=chunks,
                    done=chunks,
                    papers=papers,
                    chunks=chunks,
                    added=added,
                )
                previous.pop("message", None)
                _write_json_atomic(workspace / "job_status.json", previous)
        if missing:
            raise PartialImportError(missing, papers, chunks)
        report(
            f"Index in {workspace}: {papers} document{'s' if papers != 1 else ''}, "
            f"{chunks} searchable passage{'s' if chunks != 1 else ''} "
            f"({added} new source document{'s' if added != 1 else ''})."
        )
        return {"papers": papers, "chunks": chunks, "added": added}
