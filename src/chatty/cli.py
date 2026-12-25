"""Typer CLI entrypoint for chatty."""

from __future__ import annotations

import json
import os
import shlex
import sqlite3
import sys
import tarfile
import tomllib
from enum import Enum
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Any, NoReturn

import typer
from pydantic import ValidationError

from chatty import __version__
from chatty.cli_json import (
    EXIT_CLAIM_NOT_SUPPORTED,
    EXIT_CONFIRMATION_REQUIRED,
    EXIT_ERROR,
    EXIT_OFFLINE,
    EXIT_USAGE,
    JSONUsageGroup,
    StructuredCLIError,
    emit_error,
    emit_json,
    emit_mcp_ask,
    is_interactive_stdin,
    versioned,
)
from chatty.config import ConfigWithSources, format_config_with_sources, load_config
from chatty.corpora import CorpusMode, CorpusRegistry, resolve_workspace, validate_corpus_name
from chatty.diagnostics import (
    check_models,
    doctor_result_to_dict,
    format_doctor_result,
    run_doctor,
)
from chatty.guides import installed_guides
from chatty.rag.indexing import (
    ImportPhase,
    PartialImportError,
    index_documents,
    install_example,
    validate_document_folder,
)
from chatty.rag.models import OfflineModeError, model_cache, prepare_models
from chatty.rag.provider import source_location
from chatty.rag.retrieval import (
    get_chunk_context,
    get_paper,
    retrieve_passage_batch,
    search_papers,
)


def version_callback(value: bool) -> None:
    """Print version and exit."""
    if value:
        typer.echo(f"chatty {__version__}")
        raise typer.Exit()


app = typer.Typer(
    cls=JSONUsageGroup,
    name="chatty",
    help=(
        "Build and search a corpus of documents with citations. Use chatty retrieve for "
        "passages, chatty ask for answers, or chatty skill for the agent guide.\n\n"
        "Build a searchable corpus from local files: chatty corpus create NAME --from-folder FOLDER. "
        "For an existing corpus, add documents with chatty index FOLDER --corpus NAME."
    ),
    no_args_is_help=True,
)
corpus_app = typer.Typer(
    cls=JSONUsageGroup,
    name="corpus",
    help="Manage isolated named corpora and external read-only corpora.",
    no_args_is_help=True,
)
search_app = typer.Typer(
    cls=JSONUsageGroup,
    name="search",
    help="Search papers and metadata in a local corpus.",
    no_args_is_help=True,
)
app.add_typer(corpus_app, name="corpus")
app.add_typer(search_app, name="search")
job_app = typer.Typer(help="Inspect jobs submitted to SLURM.", no_args_is_help=True)
app.add_typer(job_app, name="job")


class RetrievalMode(str, Enum):
    hybrid = "hybrid"
    semantic = "semantic"
    exact = "exact"


class PdfBackend(str, Enum):
    auto = "auto"
    fast = "fast"
    docling = "docling"
    grobid = "grobid"


class OcrMode(str, Enum):
    auto = "auto"
    force = "force"
    off = "off"


class OcrEngine(str, Enum):
    auto = "auto"
    vision = "vision"
    tesseract = "tesseract"
    off = "off"


def _handle_structured_error(exc: StructuredCLIError, *, as_json: bool) -> NoReturn:
    emit_error(
        exc.code,
        exc.message,
        as_json=as_json,
        exit_code=exc.exit_code,
        details=exc.details,
        remedies=exc.remedies,
    )


def _handle_runtime_error(exc: Exception, *, as_json: bool) -> NoReturn:
    if isinstance(exc, StructuredCLIError):
        _handle_structured_error(exc, as_json=as_json)
    if isinstance(exc, sqlite3.Error):
        emit_error(
            "corrupt_corpus",
            f"Could not read corpus SQLite database: {exc}",
            as_json=as_json,
            exit_code=EXIT_ERROR,
        )
    emit_error(
        "internal_error",
        str(exc),
        as_json=as_json,
        exit_code=EXIT_ERROR,
    )


def _load_config_safe(
    *,
    as_json: bool = False,
    cli_overrides: dict[str, Any] | None = None,
) -> ConfigWithSources:
    from chatty.hpc import profile

    try:
        profile()
        return load_config(cli_overrides=cli_overrides)
    except StructuredCLIError as exc:
        _handle_structured_error(exc, as_json=as_json)
    except (tomllib.TOMLDecodeError, ValidationError, ValueError, OSError) as exc:
        emit_error(
            "invalid_config",
            f"Could not load configuration: {exc}",
            as_json=as_json,
            exit_code=EXIT_ERROR,
        )


def _is_offline_exc(exc: BaseException) -> bool:
    return isinstance(exc, OfflineModeError) or isinstance(exc.__cause__, OfflineModeError)


def _use_installed_tiktoken_vocabularies() -> None:
    """Point tiktoken at vocabularies installed with this environment.

    scripts/install-offline.sh puts them in <prefix>/share/chatty/tiktoken, so token
    counts need no network. TIKTOKEN_CACHE_DIR, or tiktoken's older
    DATA_GYM_CACHE_DIR, takes precedence.
    """
    installed = Path(sys.prefix, "share", "chatty", "tiktoken")
    if not {"TIKTOKEN_CACHE_DIR", "DATA_GYM_CACHE_DIR"} & os.environ.keys() and installed.is_dir():
        os.environ["TIKTOKEN_CACHE_DIR"] = str(installed)


@app.callback()
def main(
    ctx: typer.Context,
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            help="Show version and exit.",
            callback=version_callback,
            is_eager=True,
        ),
    ] = False,
) -> None:
    """Handle global CLI options."""
    del version  # The eager callback handles --version.
    _use_installed_tiktoken_vocabularies()
    if os.name == "posix":
        previous = os.umask(0o077)
        ctx.call_on_close(lambda: os.umask(previous))


@app.command()
def mcp(
    corpus: Annotated[
        list[str] | None, typer.Option("--corpus", help="Allow this named corpus. Repeat for more.")
    ] = None,
    timeout: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="Maximum seconds per tool call. By default ask waits for the model and other tools have 120 seconds.",
        ),
    ] = None,
    allow_writes: Annotated[
        bool,
        typer.Option(
            help=(
                "Expose tools that create corpora, collect papers, fetch missing references, "
                "index a corpus's sources and delete corpora. Each previews unless confirmed."
            )
        ),
    ] = False,
    allow_folder: Annotated[
        list[str] | None,
        typer.Option(
            "--allow-folder",
            help="With --allow-writes, allow importing this entire trusted folder. Repeat for more.",
        ),
    ] = None,
    allow_ask: Annotated[
        bool,
        typer.Option(
            help=(
                "Expose the ask tool, which sends retrieved passages to Chatty's configured "
                "chat endpoint."
            )
        ),
    ] = False,
) -> None:
    """Serve Chatty tools to a desktop MCP client over stdio."""
    try:
        from chatty.mcp_server import serve
    except ModuleNotFoundError as exc:
        if exc.name != "mcp":
            raise
        typer.echo(
            "The MCP SDK is missing. In a checkout of https://github.com/lanl/chatty, run "
            "'uv sync --locked --python 3.12 --extra mcp --extra index' "
            "and use the checkout's .venv Chatty executable.",
            err=True,
        )
        raise typer.Exit(1) from exc
    try:
        if allow_folder and not allow_writes:
            raise typer.BadParameter("--allow-folder requires --allow-writes")
        folders = []
        for raw in allow_folder or []:
            # Resolving an empty option would authorize the working directory.
            if not raw.strip() or not Path(raw).is_dir():
                raise typer.BadParameter("--allow-folder requires an existing directory")
            folders.append(Path(raw).resolve(strict=True))
        serve(corpus or [], timeout, allow_writes, allow_ask, folders)
    except (StructuredCLIError, OSError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc


@app.command()
def skill(
    shell_hint: Annotated[
        bool,
        typer.Option("--shell-hint", help="Print a search example for a shell tool description."),
    ] = False,
    corpus: Annotated[str | None, typer.Option(help="Corpus name for --shell-hint.")] = None,
    mode: Annotated[
        CorpusMode | None, typer.Option(help="Print the guidance for this corpus mode.")
    ] = None,
    recipes: Annotated[
        bool, typer.Option("--recipes", help="Select the job recipe library.")
    ] = False,
    out: Annotated[
        Path | None, typer.Option(help="Write a guide file or a new --recipes directory.")
    ] = None,
    check: Annotated[
        Path | None,
        typer.Option(help="Compare a saved guide or recipe directory with this installation."),
    ] = None,
) -> None:
    """Print a shell hint, or print, export or check the installed guide or recipe menu."""
    if shell_hint or corpus is not None:
        if not shell_hint or corpus is None:
            raise typer.BadParameter("Use --shell-hint and --corpus NAME together.")
        if recipes or mode is not None or out is not None or check is not None:
            raise typer.BadParameter(
                "Use --shell-hint without --mode, --recipes, --out or --check."
            )
        try:
            name = validate_corpus_name(corpus)
        except StructuredCLIError as exc:
            raise typer.BadParameter(exc.message, param_hint="--corpus") from exc
        typer.echo(
            "To search these documents, run the following command. Replace SEARCH_TERMS with words from the question.\n"
            f'chatty retrieve "SEARCH_TERMS" --corpus {name} --mode exact --limit 1 --max-chars 1400 --json'
        )
        return
    if recipes and mode is not None:
        raise typer.BadParameter("Select either --mode or --recipes.")
    if check is not None and out is not None:
        raise typer.BadParameter("Select either --check or --out.")
    try:
        files = installed_guides(recipes=recipes, research=mode == CorpusMode.research)
        if check is not None:
            for name, contents in files.items():
                path = check.expanduser() / name if recipes else check.expanduser()
                if not path.is_file() or path.read_bytes().replace(
                    b"\r\n", b"\n"
                ) != contents.replace(b"\r\n", b"\n"):
                    typer.echo(
                        f"{path} is missing or differs from Chatty {__version__}. "
                        "Use --out to export a fresh copy and compare your edits.",
                        err=True,
                    )
                    raise typer.Exit(1)
            typer.echo(f"{check} matches Chatty {__version__}.")
        elif out is None:
            typer.echo(files["SKILL.md"], nl=False)
        else:
            target = out.expanduser()
            if recipes and (target.exists() or target.is_symlink()):
                raise FileExistsError(f"{target} already exists. Choose a new recipe directory.")
            target.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=target.parent) as staging:
                staged = Path(staging) / "guide"
                staged.mkdir()
                for name, contents in files.items():
                    (staged / name).write_bytes(contents)
                if recipes:
                    staged.rename(target)
                else:
                    (staged / "SKILL.md").replace(target)
    except OSError as exc:
        typer.echo(f"Could not read or write the agent guide: {exc}", err=True)
        raise typer.Exit(1) from exc


# ---------------------------------------------------------------------------
# Named Corpora Commands (chatty corpus ...)
# ---------------------------------------------------------------------------


@corpus_app.command(name="list")
def corpus_list(
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit structured JSON output."),
    ] = False,
    only: Annotated[
        list[str] | None,
        typer.Option("--only", help="Only inspect these named corpora. Repeat for more."),
    ] = None,
) -> None:
    """List managed and attached named corpora."""
    config = _load_config_safe(as_json=as_json).config
    registry = CorpusRegistry(config.get_corpora_dir())
    try:
        records = registry.list_corpora(only=only)
        cache = model_cache()
        statuses = [
            registry.status_for_record(record, hf_cache=cache, models_ready=False, count_tars=False)
            for record in records
        ]
    except (StructuredCLIError, sqlite3.Error, OSError) as exc:
        _handle_runtime_error(exc, as_json=as_json)

    if as_json:
        emit_json(
            {
                "corpora_dir": str(registry.corpora_dir),
                "hf_cache": str(cache),
                "corpora": [
                    {
                        "name": st.corpus.name,
                        "mode": st.corpus.mode,
                        "path": str(st.corpus.path),
                        "description": st.corpus.description,
                        "managed": st.corpus.managed,
                        "read_only": st.corpus.read_only,
                        "exists": st.exists,
                        "index_ready": st.index_ready,
                        "papers_indexed": st.papers_indexed,
                        "chunks_indexed": st.chunks_indexed,
                    }
                    for st in statuses
                ],
            }
        )
        return

    if not statuses:
        typer.echo(f"No named corpora found in {registry.corpora_dir}.")
        typer.echo("Create one with: chatty corpus create <name>")
        return

    for st in statuses:
        flags = ["managed" if st.corpus.managed else "attached"]
        if st.corpus.read_only:
            flags.append("read-only")
        flags.append("ready" if st.index_ready else "not indexed")
        desc = f" — {st.corpus.description}" if st.corpus.description else ""
        typer.echo(
            f"{st.corpus.name} [{', '.join(flags)}] "
            f"({st.papers_indexed} papers, {st.chunks_indexed} chunks) "
            f"{st.corpus.path}{desc}"
        )


Topic = Annotated[str | None, typer.Option("--topic", help="Find publications on this topic.")]
Seeds = Annotated[
    list[str] | None, typer.Option("--seed", help="Starting PMC ID. Repeat for several papers.")
]
Sources = Annotated[
    str, typer.Option("--sources", help="Comma-separated text-fetch sources, in selection order.")
]
Expand = Annotated[
    str, typer.Option("--expand", help="Follow references, citations or both (comma-separated).")
]
Depth = Annotated[
    int, typer.Option("--depth", min=1, help="Maximum citation distance from a seed.")
]
MaxPapers = Annotated[
    int,
    typer.Option(
        "--max-papers", min=1, help="Total new paper budget across all sources and expansion."
    ),
]
Preview = Annotated[
    bool, typer.Option("--dry-run", help="Read metadata and preview the bounded collection.")
]
Confirmed = Annotated[
    bool, typer.Option("--yes", "-y", help="Download the selected papers and index them.")
]


def _collect(
    name: str,
    topic: str | None,
    seed: list[str] | None,
    sources: str,
    expand: str,
    depth: int,
    max_papers: int,
    dry_run: bool,
    yes: bool,
    as_json: bool,
    *,
    create: bool,
    description: str = "",
    reference_handle: str = "",
) -> None:
    from chatty.corpora.collection import Request, collect

    registry = CorpusRegistry(_load_config_safe(as_json=as_json).config.get_corpora_dir())
    request = Request(
        (topic or "").strip(),
        tuple(dict.fromkeys(seed or ())),
        tuple(dict.fromkeys(s.strip().lower() for s in sources.split(",") if s.strip())),
        tuple(dict.fromkeys(s.strip().lower() for s in expand.split(",") if s.strip())),
        depth,
        max_papers,
        reference_handle,
    )
    try:
        if not dry_run and not yes and not as_json and is_interactive_stdin():
            yes = typer.confirm(
                f"Collect and index up to {max_papers} papers in {name!r}?", default=False
            )
        result = collect(
            registry,
            name,
            request,
            create=create,
            description=description,
            dry_run=dry_run,
            yes=yes,
            report=lambda message: typer.echo(message, err=True),
        )
    except StructuredCLIError as exc:
        _handle_structured_error(exc, as_json=as_json)
    except ImportError as exc:
        emit_error(
            "dependency_missing",
            f"Install chatty-cli[index] for literature collection: {exc}",
            as_json=as_json,
        )
    except ValueError as exc:
        emit_error("invalid_argument", str(exc), as_json=as_json, exit_code=EXIT_USAGE)
    except (OSError, RuntimeError, sqlite3.Error) as exc:
        emit_error("collection_failed", str(exc), as_json=as_json)
    if as_json:
        emit_json(result)
    elif result.get("index_job"):
        typer.echo(f"SLURM index job {result['index_job']['job_id']} for {result['corpus']}.")
    elif dry_run:
        if reference_handle:
            summary = result["reference_summary"]
            typer.echo(
                f"{result['would_download']} missing papers selected from {summary['total']} references."
            )
            for reason, count in summary["skipped"].items():
                typer.echo(f"  {reason}: {count}")
        else:
            typer.echo(
                f"{result['would_download']} papers selected, {result['from_expansion']} from citation expansion."
            )
        for sample in result["samples"]:
            typer.echo(f"  {sample['id']}  {sample.get('title') or ''}")
    else:
        typer.echo(
            f"{result['papers']} papers in {result['corpus']}. Exact search is {result['modes']['exact']['state']}."
        )


@corpus_app.command(name="add")
def corpus_add(
    name: str,
    local_path: Annotated[
        Path | None, typer.Argument(help="For local documents use chatty index PATH --corpus NAME.")
    ] = None,
    topic: Topic = None,
    seed: Seeds = None,
    sources: Sources = "europepmc",
    expand: Expand = "",
    depth: Depth = 1,
    max_papers: MaxPapers = 25,
    dry_run: Preview = False,
    yes: Confirmed = False,
    as_json: Annotated[bool, typer.Option("--json", help="Emit structured JSON output.")] = False,
) -> None:
    """Collect new publications and index them in an existing writable corpus."""
    if local_path is not None:
        argv = ["chatty", "index", str(local_path.expanduser().resolve()), "--corpus", name]
        if dry_run:
            argv.append("--dry-run")
        if as_json:
            argv.append("--json")
        emit_error(
            "invalid_argument",
            f"To index local documents in this corpus, run {shlex.join(argv)}.",
            as_json=as_json,
            exit_code=EXIT_USAGE,
            remedies=[{"kind": "run_command", "argv": argv}],
        )
    _collect(
        name, topic, seed, sources, expand, depth, max_papers, dry_run, yes, as_json, create=False
    )


@corpus_app.command(name="create")
def corpus_create(
    name: Annotated[str, typer.Argument(help="Unique name for the new corpus.")],
    from_folder: Annotated[
        Path | None,
        typer.Option(
            "--from-folder",
            help="Import local PDFs, Markdown and text, and build a searchable index.",
        ),
    ] = None,
    description: Annotated[
        str,
        typer.Option("--description", "-d", help="Human-readable corpus description."),
    ] = "",
    topic: Topic = None,
    seed: Seeds = None,
    sources: Sources = "europepmc",
    expand: Expand = "",
    depth: Depth = 1,
    max_papers: MaxPapers = 25,
    dry_run: Preview = False,
    yes: Confirmed = False,
    mode: Annotated[
        CorpusMode, typer.Option(help="Corpus defaults and agent guidance.")
    ] = CorpusMode.research,
    example: Annotated[
        bool,
        typer.Option(
            "--example",
            help="Install two public-domain Los Alamos history excerpts and their search index.",
        ),
    ] = False,
    provenance: Annotated[
        bool, typer.Option(help="Include full document provenance in JSON.")
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit structured JSON output."),
    ] = False,
) -> None:
    """Create a new isolated local corpus."""
    collecting = (
        topic is not None
        or seed
        or expand
        or sources != "europepmc"
        or depth != 1
        or max_papers != 25
    )
    if from_folder is not None and (example or collecting):
        emit_error(
            "invalid_argument",
            "Use --from-folder with local documents, --example for the demo, or collection options for publications.",
            as_json=as_json,
            exit_code=EXIT_USAGE,
        )
    if collecting or (yes and from_folder is None):
        if example:
            _handle_runtime_error(
                StructuredCLIError(
                    "invalid_argument",
                    "Use --example alone or collect publications with --topic or --seed.",
                    exit_code=EXIT_USAGE,
                ),
                as_json=as_json,
            )
        _collect(
            name,
            topic,
            seed,
            sources,
            expand,
            depth,
            max_papers,
            dry_run,
            yes,
            as_json,
            create=True,
            description=description,
        )
        return
    config = _load_config_safe(as_json=as_json).config
    registry = CorpusRegistry(config.get_corpora_dir())
    try:
        if from_folder is not None:
            _create_from_folder(
                registry, name, from_folder, description, mode, dry_run, as_json, provenance
            )
            return
        if dry_run:
            plan = {
                **registry.preview_create(name, description),
                "example": example,
                "mode": mode.value,
            }
            if as_json:
                emit_json(plan)
            else:
                typer.echo(f"Would create corpus '{name}' at {plan['path']}")
            return
        record = registry.create(name, description=description, mode=mode, example=example)
    except (StructuredCLIError, OSError) as exc:
        _handle_runtime_error(exc, as_json=as_json)

    if as_json:
        emit_json(
            {
                **record.to_dict(full_provenance=provenance),
                "hf_cache": str(model_cache(record.path)),
            }
        )
    else:
        typer.echo(f"Created corpus '{record.name}' at {record.path}")


def _create_from_folder(
    registry: CorpusRegistry,
    name: str,
    folder: Path,
    description: str,
    mode: CorpusMode,
    dry_run: bool,
    as_json: bool,
    provenance: bool,
) -> None:
    from chatty.hpc import profile, submit

    plan = registry.preview_create(name, description)
    source = folder.expanduser().resolve()
    workspace = Path(plan["path"]).resolve()
    site = profile()
    try:
        validate_document_folder(source, workspace)
        if site.executor == "slurm":
            # Validate bind paths and scheduler arguments before creating the corpus.
            plan.update(submit(site, workspace, source, [], dry_run=True))
    except ValueError as exc:
        emit_error("invalid_argument", str(exc), as_json=as_json, exit_code=EXIT_USAGE)
    if dry_run:
        if as_json:
            emit_json(
                {**plan, "source": str(source), "mode": mode.value, "executor": site.executor}
            )
        else:
            typer.echo(
                f"Would create corpus '{name}' and index {source} with the {site.executor} executor."
            )
        return

    with registry.collection_lock(name):
        record = registry.create(name, description=description, mode=mode)
        try:
            if site.executor == "slurm":
                job = submit(site, record.path, source, [], dry_run=False)
                if as_json:
                    emit_json(
                        {**record.to_dict(), **job, "corpus": record.name, "source": str(source)}
                    )
                else:
                    typer.echo(f"Submitted index job {job['job_id']} for corpus '{record.name}'.")
                return

            def report_phase(phase: ImportPhase) -> None:
                print(f"\n{phase.marker}", file=sys.stderr, flush=True)

            messages: list[str] = []
            progress = as_json and os.environ.get("CHATTY_MCP_PROGRESS") == "1"
            summary = index_documents(
                source,
                record.path,
                on_phase=report_phase if progress else None,
                pdf_backend=None,
                ocr_engine=None,
                update=False,
                report=messages.append if as_json else typer.echo,
            )
            status = registry.status_for_record(
                record, count_tars=False, include_documents=as_json and provenance
            )
            hybrid = status.modes["hybrid"]
            if hybrid["state"] != "ready" or hybrid["effective_mode"] != "hybrid":
                raise RuntimeError(
                    f"Hybrid retrieval is {hybrid['state']} (effective mode {hybrid['effective_mode']})."
                )
        except (
            RuntimeError,
            ValueError,
            ImportError,
            OSError,
            sqlite3.Error,
            tarfile.TarError,
        ) as exc:
            _handle_index_error(
                exc,
                as_json=as_json,
                resume=["chatty", "index", str(source), "--corpus", record.name],
            )
        if as_json:
            emit_json(
                {
                    **status.corpus.to_dict(full_provenance=provenance),
                    **summary,
                    "corpus": record.name,
                    "source": str(source),
                    "modes": status.modes,
                    "hf_cache": str(status.hf_cache),
                    "messages": messages,
                }
            )
        else:
            typer.echo(
                f"Corpus '{record.name}' is ready for hybrid retrieval. "
                f'Next: run chatty retrieve "your question" --corpus {record.name}.'
            )


@corpus_app.command(name="attach")
def corpus_attach(
    name: Annotated[str, typer.Argument(help="Registry name for the external corpus.")],
    path: Annotated[
        Path,
        typer.Option("--path", "-p", help="Path to existing external corpus directory."),
    ],
    read_only: Annotated[
        bool,
        typer.Option("--read-only", help="Mark the attached corpus as read-only."),
    ] = False,
    description: Annotated[
        str | None,
        typer.Option("--description", "-d", help="Optional description override."),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit structured JSON output."),
    ] = False,
) -> None:
    """Attach an existing HPC-built or shared corpus directory."""
    config = _load_config_safe(as_json=as_json).config
    registry = CorpusRegistry(config.get_corpora_dir())
    try:
        record = registry.attach(name, path, read_only=read_only, description=description)
    except (StructuredCLIError, OSError) as exc:
        _handle_runtime_error(exc, as_json=as_json)

    if as_json:
        emit_json({**record.to_dict(), "hf_cache": str(model_cache(record.path))})
    else:
        mode_str = " (read-only)" if record.read_only else ""
        typer.echo(f"Attached corpus '{record.name}'{mode_str} -> {record.path}")


@corpus_app.command(name="status")
def corpus_status(
    name: Annotated[str, typer.Argument(help="Corpus name to inspect.")],
    provenance: Annotated[
        bool, typer.Option(help="Include full document provenance in JSON.")
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit structured JSON output."),
    ] = False,
) -> None:
    """Show read-only index, database, and model status for a corpus."""
    config = _load_config_safe(as_json=as_json).config
    registry = CorpusRegistry(config.get_corpora_dir())
    try:
        st = registry.status(name, include_documents=as_json and provenance)
    except (StructuredCLIError, sqlite3.Error, OSError) as exc:
        _handle_runtime_error(exc, as_json=as_json)

    if as_json:
        emit_json(st.to_dict(full_provenance=provenance))
        return

    typer.echo(f"Corpus: {st.corpus.name}")
    typer.echo(f"  Path:        {st.corpus.path}")
    typer.echo(f"  Corpus mode: {st.corpus.mode}")
    if st.corpus.description:
        typer.echo(f"  Description: {st.corpus.description}")
    typer.echo(
        f"  Storage:     {'managed' if st.corpus.managed else 'attached'}"
        f"{' (read-only)' if st.corpus.read_only else ''}"
    )
    typer.echo(f"  Index ready: {'yes' if st.index_ready else 'no'}")
    for mode, info in st.modes.items():
        typer.echo(
            f"  {mode}: {info['state']}"
            + (
                " (exact fallback)"
                if mode == "hybrid" and info.get("effective_mode") == "exact"
                else ""
            )
        )
    typer.echo(
        f"  Database:    {'present' if st.database_present else 'missing'} ({st.database_path})"
    )
    if st.missing_indices:
        typer.echo(f"  FAISS:       missing {', '.join(st.missing_indices)}")
    else:
        typer.echo("  FAISS:       papers.faiss, chunks.faiss present")
    typer.echo(f"  Papers:      {st.papers_indexed} indexed ({st.papers_total} total)")
    typer.echo(f"  Chunks:      {st.chunks_indexed} indexed ({st.chunks_total} total)")
    typer.echo(f"  Archives:    {st.tar_count}")
    typer.echo(
        f"  HF cache:    {st.hf_cache} ({'models ready' if st.models_ready else 'models missing'})"
    )


@corpus_app.command(name="delete")
def corpus_delete(
    name: Annotated[str, typer.Argument(help="Corpus name to delete or detach.")],
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Confirm deletion without interactive prompting."),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit structured JSON output."),
    ] = False,
) -> None:
    """Delete a managed corpus (or detach an attached external corpus)."""
    config = _load_config_safe(as_json=as_json).config
    registry = CorpusRegistry(config.get_corpora_dir())

    if not yes:
        try:
            record = registry.get(name)
        except (StructuredCLIError, OSError) as exc:
            _handle_runtime_error(exc, as_json=as_json)
        if as_json or not is_interactive_stdin():
            emit_error(
                "confirmation_required",
                f"Deleting corpus {record.name!r} requires --yes in non-interactive or --json mode.",
                as_json=as_json,
                exit_code=EXIT_CONFIRMATION_REQUIRED,
                details={"corpus": record.name},
            )
        action = (
            f"Delete corpus '{record.name}' and all files in {record.path}"
            if record.managed
            else f"Detach external corpus '{record.name}' (files at {record.path} will not be removed)"
        )
        if not typer.confirm(f"{action}?", default=False):
            typer.echo("Aborted.")
            raise typer.Exit(0)

    try:
        outcome = registry.delete(name)
    except (StructuredCLIError, OSError) as exc:
        _handle_runtime_error(exc, as_json=as_json)

    if as_json:
        emit_json(outcome)
    elif outcome["detached"]:
        typer.echo(
            f"Detached corpus '{outcome['name']}' (external files preserved at {outcome['path']})."
        )
    else:
        typer.echo(f"Deleted corpus '{outcome['name']}' ({outcome['path']}).")


# ---------------------------------------------------------------------------
# Progressive Retrieval Commands (search papers, retrieve, context, paper)
# ---------------------------------------------------------------------------


def _retracted_label(source: dict[str, Any]) -> str:
    return "[RETRACTED] " if source.get("retracted") else ""


def _print_retrieval_warnings(result: dict[str, Any]) -> None:
    for warning in result.get("warnings", []):
        typer.echo(f"Warning: {warning}", err=True)
    if result.get("truncated"):
        hint = "Increase --max-chars for longer excerpts."
        if result.get("next_offset") is not None:
            hint += f" Continue with --mode exact --offset {result['next_offset']}."
        typer.echo(f"Output truncated. {hint}", err=True)


@search_app.command(name="papers")
def search_papers_cmd(
    query: Annotated[str, typer.Argument(help="Search query for titles, abstracts, and metadata.")],
    corpus: Annotated[
        str | None,
        typer.Option("--corpus", help="Named corpus to search.", envvar="CHATTY_CORPUS"),
    ] = None,
    year_from: Annotated[
        int | None,
        typer.Option("--year-from", help="Include papers published in or after this year."),
    ] = None,
    year_to: Annotated[
        int | None,
        typer.Option("--year-to", help="Include papers published in or before this year."),
    ] = None,
    limit: Annotated[
        int,
        typer.Option("--limit", "-n", help="Maximum number of papers to return."),
    ] = 20,
    mode: Annotated[
        RetrievalMode,
        typer.Option("--mode", help="Search strategy: hybrid, semantic, or exact."),
    ] = RetrievalMode.hybrid,
    max_chars: Annotated[
        int,
        typer.Option(
            "--max-chars", help="Maximum character budget across returned titles/abstracts."
        ),
    ] = 8000,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit structured JSON output."),
    ] = False,
) -> None:
    """Search papers by relevance and metadata (Stage-1 / progressive disclosure)."""
    config = _load_config_safe(as_json=as_json).config
    try:
        workspace, record = resolve_workspace(config, corpus)
        result = search_papers(
            workspace,
            query,
            corpus=record.name if record else corpus,
            year_from=year_from,
            year_to=year_to,
            limit=limit,
            mode=mode.value,
            max_chars=max_chars,
        )
    except (StructuredCLIError, sqlite3.Error, OSError) as exc:
        _handle_runtime_error(exc, as_json=as_json)

    if as_json:
        emit_json(result)
        return

    _print_retrieval_warnings(result)
    papers: list[dict[str, Any]] = result["papers"]
    if not papers:
        typer.echo("No papers found.", err=True)
        raise typer.Exit(1)

    for paper in papers:
        year_part = f" ({paper['year']})" if paper.get("year") else ""
        typer.echo(
            f"[{paper['handle']}] {_retracted_label(paper)}{paper['title'] or 'Untitled'}{year_part} "
            f"({paper['chunk_count']} chunks)"
        )
        if paper.get("abstract"):
            snippet = paper["abstract"]
            if len(snippet) > 240:
                snippet = snippet[:237].rstrip() + "..."
            typer.echo(f"  {snippet}")


def _read_queries(path: Path) -> list[str]:
    queries: list[str] = []
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise StructuredCLIError(
                    "invalid_argument",
                    f"Invalid JSON on line {number} of {path}.",
                    exit_code=EXIT_USAGE,
                    details={"option": "--queries", "line": number},
                ) from exc
            query = row.get("query") if isinstance(row, dict) else None
            if not isinstance(query, str) or not query.strip():
                raise StructuredCLIError(
                    "invalid_argument",
                    f"Expected a nonempty query string on line {number} of {path}.",
                    exit_code=EXIT_USAGE,
                    details={"option": "--queries", "line": number},
                )
            try:
                query.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise StructuredCLIError(
                    "invalid_argument",
                    f"Invalid Unicode in the query on line {number} of {path}.",
                    exit_code=EXIT_USAGE,
                    details={"option": "--queries", "line": number},
                ) from exc
            queries.append(query)
    if not queries:
        raise StructuredCLIError("invalid_argument", f"No queries in {path}.", exit_code=EXIT_USAGE)
    return queries


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="Question for the configured model.")],
    corpus: Annotated[
        str | None, typer.Option(envvar="CHATTY_CORPUS", help="Named corpus to search.")
    ] = None,
    mode: Annotated[
        RetrievalMode, typer.Option(help="Passage retrieval mode.")
    ] = RetrievalMode.hybrid,
    max_chars: Annotated[
        int, typer.Option(min=1, help="Maximum source text characters sent to the model.")
    ] = 16000,
    extractive: Annotated[
        bool, typer.Option("--extractive", help="Answer each fact with a verified source excerpt.")
    ] = False,
    as_json: Annotated[
        bool, typer.Option("--json", help="Return the answer, citations and verification report.")
    ] = False,
) -> None:
    """Answer one question with cited passages and exit."""
    import asyncio

    from chatty.rag.answer import ask_corpus
    from chatty.rag.extractive import ask_extractive

    config = _load_config_safe(as_json=as_json).config
    try:
        workspace, record = resolve_workspace(config, corpus)
        answer = ask_extractive if extractive else ask_corpus
        result = asyncio.run(
            answer(
                config,
                workspace,
                record.name if record else corpus,
                question,
                mode=mode.value,
                max_chars=max_chars,
            )
        )
    except (StructuredCLIError, sqlite3.Error, OSError) as exc:
        _handle_runtime_error(exc, as_json=as_json)
    if as_json:
        if os.environ.get("CHATTY_MCP_ASK") == "1":
            emit_mcp_ask(result)
        else:
            emit_json(result)
    else:
        typer.echo(result["answer"])
        _print_retrieval_warnings(result)
        for n, (citation, check) in enumerate(
            zip(result["citations"], result["verification"]["claims"], strict=True), 1
        ):
            verdict = "supported" if check["supported"] else "unsupported"
            typer.echo(f"[{n}] {citation['handle']} ({verdict}): {citation['quote']}")
    if not result["ok"]:
        raise typer.Exit(EXIT_CLAIM_NOT_SUPPORTED)


@app.command()
def census(
    question: Annotated[str, typer.Argument(help="Which instances should be extracted?")],
    out: Annotated[Path, typer.Option(help="Directory for the checkpoint, ledger and report.")],
    corpus: Annotated[str | None, typer.Option(envvar="CHATTY_CORPUS")] = None,
    terms: Annotated[
        Path | None, typer.Option(exists=True, dir_okay=False, help="One exact search per line.")
    ] = None,
    schema: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            dir_okay=False,
            help="JSON object mapping extraction field names to descriptions.",
        ),
    ] = None,
    include_rule: Annotated[
        str | None, typer.Option(help="Inclusion criteria or equivalent terminology for screening.")
    ] = None,
    known: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            dir_okay=False,
            help="Known paper handles or values, one per line, for recall.",
        ),
    ] = None,
    decisions: Annotated[
        Path | None,
        typer.Option(
            exists=True, dir_okay=False, help="Import agent screening decisions from JSONL."
        ),
    ] = None,
    candidates_only: Annotated[
        bool,
        typer.Option(
            "--candidates-only",
            help="Export passages for agent screening without contacting a model.",
        ),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run", help="Count matching passages and papers before writing or screening."
        ),
    ] = False,
    max_passages: Annotated[
        int | None, typer.Option(min=0, help="Maximum new screening decisions in this invocation.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Sweep exact matches and record each screening decision and verified extraction."""
    import asyncio

    from chatty.rag.census import census as run_census

    config = _load_config_safe(as_json=as_json).config
    try:
        workspace, _ = resolve_workspace(config, corpus)
        result = asyncio.run(
            run_census(
                config,
                workspace,
                question,
                terms=terms,
                include_rule=include_rule,
                schema=schema,
                out=out,
                known=known,
                decisions=decisions,
                candidates_only=candidates_only,
                dry_run=dry_run,
                max_passages=max_passages,
            )
        )
    except (StructuredCLIError, sqlite3.Error, OSError, UnicodeError) as exc:
        _handle_runtime_error(exc, as_json=as_json)
    if as_json:
        emit_json(result)
    else:
        typer.echo(
            f"{result['passages_matched']} matching passages in {result['papers_covered']} papers."
        )
        if not dry_run:
            typer.echo(
                f"{result['passages_screened']} screened, {result['passages_pending']} pending. Ledger: {result['ledger']}"
            )


@app.command()
def retrieve(
    query: Annotated[
        str | None, typer.Argument(help="Question or exact tokens to look up in the local index.")
    ] = None,
    queries: Annotated[
        Path | None,
        typer.Option(
            "--queries",
            help="Read JSONL objects with a query string and return ordered JSON results.",
        ),
    ] = None,
    corpus: Annotated[
        str | None,
        typer.Option("--corpus", help="Named corpus to query.", envvar="CHATTY_CORPUS"),
    ] = None,
    mode: Annotated[
        RetrievalMode,
        typer.Option(
            "--mode",
            help=(
                "Retrieval mode: hybrid (exact matches within the semantic paper shortlist), "
                "semantic, or exact (scans every passage)."
            ),
        ),
    ] = RetrievalMode.hybrid,
    section: Annotated[
        str | None,
        typer.Option("--section", help="Filter passages by section name (e.g., Methods, Results)."),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option("--limit", "-n", help="Maximum number of passages to return."),
    ] = None,
    offset: Annotated[int, typer.Option(help="Skip this many matches in exact mode.")] = 0,
    max_chars: Annotated[
        int,
        typer.Option("--max-chars", help="Maximum character budget across returned passage text."),
    ] = 8000,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json", help="Emit structured JSON output with verifiable citation handles."
        ),
    ] = False,
) -> None:
    """Retrieve matching passages and citation handles without an LLM endpoint."""
    if (query is None) == (queries is None):
        emit_error(
            "invalid_argument",
            "Supply one query or a --queries JSONL file.",
            as_json=as_json,
            exit_code=EXIT_USAGE,
            details={"option": "query", "value": query},
        )
    config = _load_config_safe(as_json=as_json).config
    effective_limit = limit if limit is not None else config.rag_top_chunks
    try:
        if queries is not None:
            try:
                query_list = _read_queries(queries)
            except OSError as exc:
                raise StructuredCLIError(
                    "invalid_argument",
                    f"Could not read {queries}: {exc.strerror}.",
                    exit_code=EXIT_USAGE,
                    details={"option": "--queries", "path": str(queries)},
                ) from exc
            except UnicodeError as exc:
                raise StructuredCLIError(
                    "invalid_argument", f"Expected UTF-8 in {queries}.", exit_code=EXIT_USAGE
                ) from exc
        else:
            assert query is not None
            query_list = [query]
        workspace, record = resolve_workspace(config, corpus)
        results = retrieve_passage_batch(
            workspace,
            query_list,
            corpus=record.name if record else corpus,
            mode=mode.value,
            section=section,
            limit=effective_limit,
            fallback_if_missing=True,
            offset=offset,
            top_papers=config.rag_top_papers,
            max_chars=max_chars,
        )
    except (StructuredCLIError, sqlite3.Error, OSError) as exc:
        _handle_runtime_error(exc, as_json=as_json)

    if queries is not None:
        emit_json({"results": [versioned(result) for result in results]})
        return
    result = results[0]
    if as_json:
        emit_json(result)
        return

    _print_retrieval_warnings(result)
    hits: list[dict[str, Any]] = result["results"]
    if not hits:
        typer.echo("No passages found.", err=True)
        raise typer.Exit(1)
    for hit in hits:
        source = " · ".join(
            filter(
                None,
                [
                    hit["paper_title"],
                    hit["pmcid"],
                    hit["pmid"],
                    source_location(hit["source_path"], hit["page"]),
                ],
            )
        )
        typer.echo(
            f"{_retracted_label(hit)}{source or 'Untitled source'} "
            f"[chunk {hit['chunk_id']}]\n{hit['text']}\n"
        )


CitationCorpus = Annotated[
    str | None, typer.Option("--corpus", envvar="CHATTY_CORPUS", help="Named corpus to query.")
]
CitationLimit = Annotated[int, typer.Option("--limit", min=1, help="Maximum records to return.")]
CitationOffset = Annotated[
    int, typer.Option("--offset", min=0, help="Start offset returned by the previous page.")
]
CitationJSON = Annotated[bool, typer.Option("--json", help="Emit structured JSON output.")]


def _citation_query(
    action: str,
    identifier: str,
    corpus: str | None,
    limit: int,
    offset: int,
    as_json: bool,
    *,
    missing: bool = False,
    passage_limit: int | None = None,
    passage_offset: int = 0,
) -> dict[str, Any]:
    from chatty.corpora.citations import cited_by, graph, references

    config = _load_config_safe(as_json=as_json).config
    try:
        workspace, record = resolve_workspace(config, corpus)
        if action == "refs":
            data = references(workspace, identifier, missing=missing, limit=limit, offset=offset)
        elif action == "cited-by":
            data = cited_by(
                workspace,
                identifier,
                limit=limit,
                offset=offset,
                passage_limit=passage_limit,
                passage_offset=passage_offset,
            )
        else:
            data = graph(workspace, limit=limit, offset=offset)
        return {"corpus": record.name if record else corpus, **data}
    except (StructuredCLIError, sqlite3.Error, OSError) as exc:
        _handle_runtime_error(exc, as_json=as_json)


@app.command(name="refs")
def refs(
    identifier: str,
    corpus: CitationCorpus = None,
    missing: Annotated[
        bool, typer.Option("--missing", help="Show references absent from the local corpus.")
    ] = False,
    fetch: Annotated[
        bool, typer.Option("--fetch", help="Collect identifiable missing references.")
    ] = False,
    max_papers: MaxPapers = 25,
    dry_run: Preview = False,
    yes: Confirmed = False,
    limit: CitationLimit = 50,
    offset: CitationOffset = 0,
    as_json: CitationJSON = False,
) -> None:
    """Show the references of one paper, passage or physical page."""
    if fetch:
        if not corpus or not missing or offset or limit != 50:
            emit_error(
                "invalid_argument",
                "Use --missing --fetch with a named --corpus. Use --max-papers to bound the collection.",
                as_json=as_json,
                exit_code=EXIT_USAGE,
            )
        _collect(
            corpus,
            None,
            None,
            "europepmc",
            "",
            1,
            max_papers,
            dry_run,
            yes,
            as_json,
            create=False,
            reference_handle=identifier,
        )
        return
    if dry_run or yes or max_papers != 25:
        emit_error(
            "invalid_argument",
            "Collection options require --missing --fetch.",
            as_json=as_json,
            exit_code=EXIT_USAGE,
        )
    data = _citation_query("refs", identifier, corpus, limit, offset, as_json, missing=missing)
    if as_json:
        emit_json(data)
        return
    typer.echo(
        f"{_retracted_label(data['paper'])}{data['paper']['title']} "
        f"— bibliography {data['bibliography']}"
    )
    for ref in data["references"]:
        label = (
            ref.get("title")
            or ref.get("citation")
            or ref.get("id")
            or ref.get("pmcid")
            or ref.get("external_id")
        )
        typer.echo(
            f"  {_retracted_label(ref)}{label}  [{ref['paper_handle'] or ref['resolution']}]"
        )


@app.command(name="cited-by")
def incoming(
    identifier: str,
    corpus: CitationCorpus = None,
    limit: CitationLimit = 50,
    offset: CitationOffset = 0,
    passage_limit: Annotated[
        int | None, typer.Option(min=1, help="Maximum passage handles per citing paper.")
    ] = None,
    passage_offset: Annotated[
        int, typer.Option(min=0, help="Starting passage per citing paper.")
    ] = 0,
    as_json: CitationJSON = False,
) -> None:
    """Find papers in the corpus that cite this paper and their citing passages."""
    data = _citation_query(
        "cited-by",
        identifier,
        corpus,
        limit,
        offset,
        as_json,
        passage_limit=passage_limit,
        passage_offset=passage_offset,
    )
    if as_json:
        emit_json(data)
        return
    typer.echo(f"{data['total']} citing papers (citation index {data['citation_index']})")
    if data["paper"].get("retracted"):
        typer.echo("  cited paper is marked as retracted")
    for hit in data["cited_by"]:
        typer.echo(
            f"  {hit['paper']['handle']}  {_retracted_label(hit['paper'])}{hit['paper']['title']}"
        )
        for handle in hit["passages"]:
            typer.echo(f"    {handle}")


class GraphFormat(str, Enum):
    json = "json"
    csv = "csv"


@corpus_app.command(name="graph")
def corpus_graph(
    name: str,
    limit: CitationLimit = 1000,
    offset: CitationOffset = 0,
    output_format: Annotated[
        GraphFormat, typer.Option("--format", help="Edge list output format.")
    ] = GraphFormat.json,
    as_json: CitationJSON = False,
) -> None:
    """Export a page of the directed citation graph."""
    if as_json and output_format == GraphFormat.csv:
        emit_error(
            "invalid_argument",
            "Choose either --json or --format csv.",
            as_json=True,
            exit_code=EXIT_USAGE,
        )
    data = _citation_query(
        "graph", "", name, limit, offset, as_json or output_format == GraphFormat.json
    )
    if output_format == GraphFormat.json:
        emit_json(data)
        return
    import csv

    writer = csv.DictWriter(
        sys.stdout, fieldnames=["citing", "cited", "in_corpus", "origin"], lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(data["edges"])
    if data["next_offset"] is not None:
        typer.echo(f"More edges: --offset {data['next_offset']}", err=True)


@app.command()
def verify(
    handle: Annotated[
        str | None, typer.Argument(help="Evidence, chunk or physical page handle.")
    ] = None,
    quote: Annotated[str | None, typer.Option(help="Verbatim quotation to check.")] = None,
    value: Annotated[str | None, typer.Option(help="Value claimed in the quote.")] = None,
    unit: Annotated[str | None, typer.Option(help="Unit claimed in the quote.")] = None,
    table_row: Annotated[str | None, typer.Option(help="Indexed table row label.")] = None,
    table_column: Annotated[str | None, typer.Option(help="Indexed table column header.")] = None,
    condition: Annotated[
        list[str] | None,
        typer.Option("--condition", help="Literal condition to find nearby (repeatable)."),
    ] = None,
    claims: Annotated[
        Path | None, typer.Option(help="UTF-8 JSONL file with one claim per line.")
    ] = None,
    corpus: Annotated[
        str | None, typer.Option(envvar="CHATTY_CORPUS", help="Named corpus to verify against.")
    ] = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the complete verification report.")
    ] = False,
) -> None:
    """Check quoted text and measurements at their cited locations."""
    from chatty.rag.verification import Claim, read_claims, verify_claims

    config = _load_config_safe(as_json=as_json).config
    try:
        if claims is None:
            if not handle or not quote:
                raise StructuredCLIError(
                    "invalid_argument",
                    "Supply HANDLE and --quote, or --claims FILE.",
                    exit_code=EXIT_USAGE,
                )
            records = iter(
                [
                    Claim(
                        handle=handle,
                        quote=quote,
                        value=value,
                        unit=unit,
                        table_row=table_row,
                        table_column=table_column,
                        conditions=condition or [],
                    )
                ]
            )
        else:
            if (
                any(x is not None for x in (handle, quote, value, unit, table_row, table_column))
                or condition
            ):
                raise StructuredCLIError(
                    "invalid_argument",
                    "Use --claims on its own or supply a single claim.",
                    exit_code=EXIT_USAGE,
                )
            records = read_claims(claims)
        workspace, record = resolve_workspace(config, corpus)
        report = verify_claims(workspace, records)
        report["corpus"] = record.name if record else None
    except (StructuredCLIError, sqlite3.Error, OSError) as exc:
        _handle_runtime_error(exc, as_json=as_json)
    except UnicodeError as exc:
        emit_error(
            "invalid_argument",
            f"Cannot decode claims as UTF-8: {exc}",
            as_json=as_json,
            exit_code=EXIT_USAGE,
        )
    if as_json:
        emit_json(report)
    else:
        for row in report["claims"]:
            verdict = "supported" if row["supported"] else "unsupported"
            typer.echo(
                f"{verdict}  {row['handle']}  ({row['handle_status']}, quote {row['quote_match']})"
            )
            if row.get("retracted"):
                typer.echo("  source paper is marked as retracted")
            context = row.get("citation_context", {})
            if context.get("passage_references"):
                for scope in ("sentence", "passage"):
                    refs = context[f"{scope}_references"]
                    if scope == "passage":
                        refs = [ref for ref in refs if ref not in context["sentence_references"]]
                    label = (
                        "inferred sentence"
                        if scope == "sentence" and context["status"] == "inferred_sentence_marker"
                        else scope
                    )
                    if refs:
                        typer.echo(
                            f"  {label} references: "
                            + ", ".join(
                                _retracted_label(ref)
                                + str(ref.get("title") or ref.get("citation") or ref["id"])
                                for ref in refs
                            )
                        )
            if "table_cell_match" in row:
                typer.echo(f"  table cell matches: {row['table_cell_match']}")
            for item in row.get("conditions", []):
                typer.echo(f"  {item['condition']}: {item['chunk_ords'] or 'missing'}")
    if not report["ok"]:
        raise typer.Exit(EXIT_CLAIM_NOT_SUPPORTED)


@app.command()
def context(
    paper_id: Annotated[
        str, typer.Argument(help="Paper ID, PMCID, PMID, DOI, or citation handle.")
    ],
    chunk_ord: Annotated[
        int | None,
        typer.Argument(
            help="Chunk ordinal for a paper handle. Optional for passage and page handles."
        ),
    ] = None,
    window: Annotated[
        int,
        typer.Option(
            "--window", "-w", help="Number of neighboring chunks before and after chunk_ord."
        ),
    ] = 2,
    corpus: Annotated[
        str | None,
        typer.Option("--corpus", help="Named corpus to query.", envvar="CHATTY_CORPUS"),
    ] = None,
    max_chars: Annotated[
        int,
        typer.Option("--max-chars", help="Maximum character budget across returned chunk text."),
    ] = 8000,
    abstract: Annotated[bool, typer.Option(help="Include the paper abstract in JSON.")] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit structured JSON output."),
    ] = False,
) -> None:
    """Read a cited page or expand the passages around a cited chunk."""
    config = _load_config_safe(as_json=as_json).config
    try:
        workspace, record = resolve_workspace(config, corpus)
        result = get_chunk_context(
            workspace,
            paper_id,
            chunk_ord,
            window=window,
            corpus=record.name if record else corpus,
            max_chars=max_chars,
            include_abstract=abstract,
        )
    except (StructuredCLIError, sqlite3.Error, OSError) as exc:
        _handle_runtime_error(exc, as_json=as_json)

    if as_json:
        emit_json(result)
        return

    _print_retrieval_warnings(result)
    paper_info = result["paper"]
    typer.echo(
        f"{_retracted_label(paper_info)}{paper_info['title'] or 'Untitled'} [{paper_info['handle']}]"
    )
    for ch in result["chunks"]:
        marker = " *" if ch["is_center"] else ""
        sec = f" ({ch['section']})" if ch.get("section") else ""
        typer.echo(f"\n[{ch['handle']}{sec}]{marker}\n{ch['text']}")


@app.command()
def paper(
    identifier: Annotated[
        str,
        typer.Argument(help="Paper ID, PMCID, PMID, DOI, source filename, or citation handle."),
    ],
    corpus: Annotated[
        str | None,
        typer.Option("--corpus", help="Named corpus to query.", envvar="CHATTY_CORPUS"),
    ] = None,
    section: Annotated[
        str | None,
        typer.Option("--section", help="Return only chunks matching this section (e.g., Methods)."),
    ] = None,
    tables: Annotated[
        bool,
        typer.Option("--tables", help="Include extracted table chunks from the paper."),
    ] = False,
    max_chars: Annotated[
        int,
        typer.Option("--max-chars", help="Maximum character budget across returned chunk text."),
    ] = 16000,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit structured JSON output."),
    ] = False,
) -> None:
    """Inspect paper metadata, abstract, requested sections, and extracted tables."""
    config = _load_config_safe(as_json=as_json).config
    try:
        workspace, record = resolve_workspace(config, corpus)
        result = get_paper(
            workspace,
            identifier,
            corpus=record.name if record else corpus,
            section=section,
            tables_only=tables,
            max_chars=max_chars,
        )
    except (StructuredCLIError, sqlite3.Error, OSError) as exc:
        _handle_runtime_error(exc, as_json=as_json)

    if as_json:
        emit_json(result)
        return

    _print_retrieval_warnings(result)
    info = result["paper"]
    typer.echo(f"{_retracted_label(info)}{info['title'] or 'Untitled'} [{info['handle']}]")
    meta_parts = [
        f"Year: {info['year']}" if info.get("year") else "",
        f"DOI: {info['doi']}" if info.get("doi") else "",
        f"PMCID: {info['pmcid']}" if info.get("pmcid") else "",
        f"PMID: {info['pmid']}" if info.get("pmid") else "",
        f"Journal: {info['journal']}" if info.get("journal") else "",
    ]
    meta_line = " | ".join(filter(None, meta_parts))
    if meta_line:
        typer.echo(meta_line)
    if info.get("abstract"):
        typer.echo(f"\nAbstract:\n{info['abstract']}")
    printed_ids: set[int] = set()
    for ch in result["chunks"]:
        printed_ids.add(int(ch["chunk_id"]))
        sec = f" ({ch['section']})" if ch.get("section") else ""
        typer.echo(f"\n[{ch['handle']}{sec}]\n{ch['text']}")
    if tables and section:
        for tbl in result.get("tables", []):
            if int(tbl["chunk_id"]) in printed_ids:
                continue
            sec = f" ({tbl['section']})" if tbl.get("section") else ""
            typer.echo(f"\n[Table {tbl['handle']}{sec}]\n{tbl['text']}")


# ---------------------------------------------------------------------------
# Chat, Workspace, Index, Models, Doctor, Print-Config
# ---------------------------------------------------------------------------


@app.command()
def chat(
    query_file: Annotated[
        typer.FileText | None,
        typer.Option("--query-file", "-q", help="Load initial query from file"),
    ] = None,
    session: Annotated[
        Path | None,
        typer.Option("--session", help="Load saved session from file"),
    ] = None,
    corpus: Annotated[
        str | None,
        typer.Option("--corpus", help="Named corpus to use for RAG chat.", envvar="CHATTY_CORPUS"),
    ] = None,
    base_url: Annotated[
        str | None,
        typer.Option("--base-url", "-u", help="LLM endpoint URL", envvar="OPENAI_BASE_URL"),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Model name"),
    ] = None,
    api_key: Annotated[
        str | None,
        typer.Option("--api-key", "-k", help="API key (prefer api_key_file on HPC)"),
    ] = None,
    api_key_file: Annotated[
        Path | None,
        typer.Option("--api-key-file", help="Path to API key file (chmod 600)"),
    ] = None,
    temperature: Annotated[
        float | None,
        typer.Option("--temperature", "-t", help="Sampling temperature"),
    ] = None,
    no_stream: Annotated[
        bool,
        typer.Option("--no-stream", help="Disable streaming"),
    ] = False,
    system_prompt: Annotated[
        str | None,
        typer.Option("--system-prompt", "-s", help="System prompt"),
    ] = None,
) -> None:
    """Launch the chat UI."""
    cli_overrides: dict[str, object] = {}
    if base_url is not None:
        cli_overrides["base_url"] = base_url
    if model is not None:
        cli_overrides["model"] = model
    if api_key is not None:
        cli_overrides["api_key"] = api_key
    if api_key_file is not None:
        cli_overrides["api_key_file"] = api_key_file
    if temperature is not None:
        cli_overrides["temperature"] = temperature
    if no_stream:
        cli_overrides["stream"] = False
    if system_prompt is not None:
        cli_overrides["system_prompt"] = system_prompt

    config_with_sources = _load_config_safe(cli_overrides=cli_overrides)

    if corpus is not None:
        try:
            workspace_path, _record = resolve_workspace(config_with_sources.config, corpus)
        except StructuredCLIError as exc:
            _handle_structured_error(exc, as_json=False)
        cli_overrides["rag_workspace"] = str(workspace_path)
        cli_overrides["rag_provider"] = "litkit"
        config_with_sources = _load_config_safe(cli_overrides=cli_overrides)

    query_file_path: str | None = None
    if query_file is not None:
        query_file_path = query_file.name

    session_path: Path | None = None
    if session is not None:
        session_path = session.expanduser()
        if not session_path.exists():
            typer.echo(f"Error: Session file not found: {session_path}", err=True)
            raise typer.Exit(1)

    from chatty.ui.app import main as run_chat_ui

    run_chat_ui(
        query_file=query_file_path,
        session_file=session_path,
        config_with_sources=config_with_sources,
    )


@app.command()
def workspace(
    example: Annotated[
        bool,
        typer.Option(
            "--example",
            help="Copy the history PDFs into example/los-alamos and the JATS sample into example/articles.",
        ),
    ] = False,
    corpus: Annotated[
        str | None,
        typer.Option("--corpus", help="Resolve path for a named corpus.", envvar="CHATTY_CORPUS"),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit structured JSON output.")] = False,
) -> None:
    """Print the absolute workspace path shared with LitKit."""
    config = _load_config_safe(as_json=as_json).config
    try:
        path, _record = resolve_workspace(config, corpus, require_writable=example)
        if example:
            install_example(path)
    except (StructuredCLIError, OSError) as exc:
        _handle_runtime_error(exc, as_json=as_json)
    if as_json:
        emit_json({"workspace": str(path), "corpus": corpus, "example": example})
    else:
        typer.echo(str(path))


@corpus_app.command(name="index")
def corpus_index_sources(
    name: str,
    dry_run: Preview = False,
    yes: Confirmed = False,
    as_json: CitationJSON = False,
) -> None:
    """Preview or index the local documents in a named corpus's sources directory."""
    from chatty.rag.indexing import _documents

    config = _load_config_safe(as_json=as_json).config
    try:
        workspace, _ = resolve_workspace(config, name, require_writable=True)
        source = workspace / "sources"
        if source.is_symlink() or not source.is_dir():
            raise StructuredCLIError(
                "invalid_argument",
                "Provide a sources directory within the corpus.",
                exit_code=EXIT_USAGE,
            )
        documents = list(_documents(source))
        if any(not path.resolve().is_relative_to(source.resolve()) for path in documents):
            raise StructuredCLIError(
                "invalid_argument",
                "A source document points outside the corpus.",
                exit_code=EXIT_USAGE,
            )
        if dry_run:
            plan = {
                "corpus": name,
                "source": str(source),
                "dry_run": True,
                "documents": len(documents),
            }
            if as_json:
                emit_json(plan)
            else:
                typer.echo(f"{len(documents)} local documents in {source}")
            return
        if not yes:
            raise StructuredCLIError(
                "confirmation_required",
                "Preview with --dry-run, then pass --yes to index.",
                exit_code=EXIT_CONFIRMATION_REQUIRED,
            )
        if not documents:
            raise StructuredCLIError(
                "invalid_argument",
                "No PDF, Markdown, or text documents in the corpus sources directory.",
                exit_code=EXIT_USAGE,
            )
    except (StructuredCLIError, OSError) as exc:
        _handle_runtime_error(exc, as_json=as_json)
    index(source=source, corpus=name, update=True, background=True, as_json=as_json)


@app.command()
def index(
    source: Annotated[Path | None, typer.Argument(help="Folder or document to index.")] = None,
    example: Annotated[
        bool, typer.Option(help="Index the bundled Los Alamos history PDFs.")
    ] = False,
    corpus: Annotated[
        str | None,
        typer.Option("--corpus", help="Named corpus to index into.", envvar="CHATTY_CORPUS"),
    ] = None,
    rich: Annotated[
        bool, typer.Option(help="Use Granite-Docling for equations, tables and scans.")
    ] = False,
    pdf_backend: Annotated[PdfBackend | None, typer.Option(help="PDF converter.")] = None,
    ocr: Annotated[
        OcrMode | None,
        typer.Option(
            help="Fast PDF OCR mode. Use force to read the images even when a text layer exists."
        ),
    ] = None,
    ocr_engine: Annotated[
        OcrEngine | None, typer.Option(help="OCR engine for scanned pages.")
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Preview the executor and resource request.")
    ] = False,
    update: Annotated[bool, typer.Option(help="Append documents to the existing index.")] = False,
    collection_run: Annotated[str | None, typer.Option(hidden=True)] = None,
    background: Annotated[
        bool,
        typer.Option(
            "--background", help="Return after exact search is ready while vectors build locally."
        ),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit structured JSON output."),
    ] = False,
) -> None:
    """Import documents and build a local search index."""
    if (source is None) != example:
        if as_json:
            emit_error(
                "invalid_argument",
                "Supply a document source or --example, exactly once.",
                as_json=True,
                exit_code=EXIT_USAGE,
                details={
                    "source": str(source) if source is not None else None,
                    "--example": example,
                },
            )
        raise typer.BadParameter("Supply a document source or --example, exactly once.")
    if example and pdf_backend is None and not rich:
        pdf_backend = PdfBackend.fast
    if ocr == OcrMode.force:
        if (
            rich
            or pdf_backend in (PdfBackend.docling, PdfBackend.grobid)
            or ocr_engine == OcrEngine.off
        ):
            emit_error(
                "invalid_argument",
                "Forced OCR requires the fast PDF backend and an enabled OCR engine.",
                as_json=as_json,
                exit_code=EXIT_USAGE,
            )
        pdf_backend = PdfBackend.fast
    if rich and pdf_backend is not None and pdf_backend != PdfBackend.docling:
        if as_json:
            emit_error(
                "invalid_argument",
                "--rich requires --pdf-backend docling.",
                as_json=True,
                exit_code=EXIT_USAGE,
                details={
                    "option": "--pdf-backend",
                    "value": pdf_backend.value,
                    "allowed_values": ["docling"],
                },
                remedies=[{"kind": "use_value", "option": "--pdf-backend", "value": "docling"}],
            )
        raise typer.BadParameter("--rich requires --pdf-backend docling.")

    config = _load_config_safe(as_json=as_json).config
    try:
        target_workspace, record = resolve_workspace(config, corpus, require_writable=True)
    except StructuredCLIError as exc:
        _handle_structured_error(exc, as_json=as_json)

    messages: list[str] = []
    reporter = messages.append if as_json else typer.echo
    try:
        from chatty.hpc import profile, submit

        site = profile()
        if site.executor == "slurm":
            options = []
            if rich:
                options.append("--rich")
            if pdf_backend:
                options.extend(("--pdf-backend", pdf_backend.value))
            if ocr:
                options.extend(("--ocr", ocr.value))
            if ocr_engine:
                options.extend(("--ocr-engine", ocr_engine.value))
            if update:
                options.append("--update")
            result = submit(
                site,
                target_workspace,
                source.expanduser().resolve() if source else None,
                options,
                dry_run=dry_run,
            )
            if as_json:
                emit_json({**result, "corpus": record.name if record else corpus})
            elif dry_run:
                typer.echo(result["script"])
            else:
                typer.echo(
                    f"Submitted job {result['job_id']}. Run chatty job status {result['job_id']!r}."
                )
            return
        if dry_run:
            plan = {
                "executor": "local",
                "dry_run": True,
                "workspace": str(target_workspace),
                "source": str(source) if source else "example",
            }
            if as_json:
                emit_json(plan)
            else:
                typer.echo(f"Local index build in {target_workspace}")
            return
        path = (
            install_example(target_workspace) if source is None else source.expanduser().resolve()
        )
        if collection_run is not None:
            from chatty.hpc import collection_ticket
            from chatty.rag.background import BackgroundJob

            if (
                path != target_workspace / "sources/valid"
                or collection_ticket(target_workspace).get("run") != collection_run
            ):
                raise StructuredCLIError(
                    "stale_job", "This collection job no longer owns the corpus.", exit_code=5
                )
            summary = index_documents(
                path,
                target_workspace,
                pdf_backend=None,
                ocr_engine=None,
                update=True,
                report=reporter,
                jats=True,
                job=BackgroundJob(target_workspace, None, collection_run),
            )
            if as_json:
                emit_json({**summary, "workspace": str(target_workspace)})
            return
        if background:
            from chatty.rag.background import start

            job = start(
                path,
                target_workspace,
                pdf_backend="docling" if rich else (pdf_backend.value if pdf_backend else None),
                ocr=ocr.value if ocr else None,
                ocr_engine=ocr_engine.value if ocr_engine else None,
                update=update,
            )
            if as_json:
                emit_json(
                    {
                        "corpus": record.name if record else corpus,
                        "workspace": str(target_workspace),
                        **job,
                    }
                )
            else:
                typer.echo(
                    f"Exact search is ready in {target_workspace}. Vector job {job['job_id']} is {job['state']}."
                )
            return
        summary = index_documents(
            path,
            target_workspace,
            pdf_backend="docling" if rich else (pdf_backend.value if pdf_backend else None),
            ocr=ocr.value if ocr else None,
            ocr_engine=ocr_engine.value if ocr_engine else None,
            update=update,
            report=reporter,
        )
        scope = f" --corpus {record.name}" if record else ""
        reporter(f'Next: run chatty retrieve "your question"{scope} or chatty chat{scope}.')
    except StructuredCLIError as exc:
        _handle_structured_error(exc, as_json=as_json)
    except (RuntimeError, ValueError, ImportError, OSError, sqlite3.Error, tarfile.TarError) as exc:
        _handle_index_error(exc, as_json=as_json)

    if as_json:
        emit_json(
            {
                "corpus": record.name if record else corpus,
                "workspace": str(target_workspace),
                "source": str(path),
                "hf_cache": str(model_cache(target_workspace)),
                "papers": summary["papers"],
                "chunks": summary["chunks"],
                "added": summary["added"],
                "messages": messages,
            }
        )


def _handle_index_error(
    exc: Exception, *, as_json: bool, resume: list[str] | None = None
) -> NoReturn:
    message = f"Could not index documents: {exc}"
    remedies = []
    if resume is not None:
        argv = [*resume, *(["--json"] if as_json else [])]
        remedies.append({"kind": "run_command", "argv": argv})
        message += (
            f" The corpus was created. After correcting the error, resume with {shlex.join(argv)}."
        )
    if isinstance(exc, PartialImportError):
        emit_error("source_error", message, as_json=as_json, details=exc.details, remedies=remedies)
    if _is_offline_exc(exc):
        code, code_exit = "offline_mode", EXIT_OFFLINE
    elif isinstance(exc, ImportError) or isinstance(exc.__cause__, ImportError):
        code, code_exit = "dependency_missing", EXIT_ERROR
    elif isinstance(exc, ValueError):
        code, code_exit = "invalid_argument", EXIT_USAGE
    else:
        code, code_exit = "internal_error", EXIT_ERROR
    if not as_json and resume is None and code != "offline_mode":
        typer.echo(message, err=True)
        raise typer.Exit(1) from exc
    emit_error(code, message, as_json=as_json, exit_code=code_exit, remedies=remedies)


@job_app.command(name="status")
def inspect_job(
    job_id: Annotated[str, typer.Argument(help="Job ID returned by chatty index.")],
    as_json: Annotated[bool, typer.Option("--json", help="Emit structured JSON output.")] = False,
) -> None:
    """Read scheduler state and the workspace's LitKit checkpoint."""
    from chatty.hpc import job_status

    try:
        result = job_status(job_id)
    except ValueError as exc:
        emit_error("invalid_argument", str(exc), as_json=as_json, exit_code=EXIT_USAGE)
    except (StructuredCLIError, OSError) as exc:
        _handle_runtime_error(exc, as_json=as_json)
    if as_json:
        emit_json(result)
    else:
        typer.echo(f"Job {job_id}: {result['state']}")


@app.command()
def models(
    download: Annotated[
        bool,
        typer.Option("--download", help="Download missing embedding models from Hugging Face."),
    ] = False,
    with_pdf: Annotated[
        bool, typer.Option("--with-pdf", help="Include the Granite-Docling PDF model.")
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit structured JSON output."),
    ] = False,
) -> None:
    """Show local embedding model availability and download sizes."""
    path = _load_config_safe(as_json=as_json).config.get_rag_workspace()
    cache = model_cache(path)
    checks = check_models(path, with_pdf=with_pdf)
    if not as_json:
        for check in checks:
            typer.echo(check.message)

    downloaded_messages: list[str] = []
    if download:
        try:
            for message in prepare_models(path, with_pdf=with_pdf):
                if as_json:
                    downloaded_messages.append(message)
                else:
                    typer.echo(message)
        except RuntimeError as exc:
            if _is_offline_exc(exc):
                emit_error(
                    "offline_mode",
                    str(exc),
                    as_json=as_json,
                    exit_code=EXIT_OFFLINE,
                )
            if as_json:
                emit_error(
                    "dependency_missing"
                    if isinstance(exc.__cause__, ImportError)
                    else "internal_error",
                    str(exc),
                    as_json=True,
                    exit_code=EXIT_ERROR,
                )
            typer.echo(str(exc), err=True)
            raise typer.Exit(1) from exc
        if as_json:
            checks = check_models(path, with_pdf=with_pdf)

    if as_json:
        emit_json(
            {
                "hf_cache": str(cache),
                "all_ready": all(c.passed for c in checks),
                "models": [
                    {"ready": c.passed, "message": c.message, "detail": c.detail} for c in checks
                ],
                "messages": downloaded_messages,
            }
        )


@app.command()
def doctor(
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Show detailed output"),
    ] = False,
    skip_connectivity: Annotated[
        bool,
        typer.Option("--skip-connectivity", help="Skip network connectivity checks"),
    ] = False,
    retrieval: Annotated[
        bool,
        typer.Option(
            "--retrieval", help="Check only the local models and index (no endpoint or key needed)."
        ),
    ] = False,
    corpus: Annotated[
        str | None,
        typer.Option("--corpus", help="Named corpus to diagnose.", envvar="CHATTY_CORPUS"),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit structured JSON output."),
    ] = False,
) -> None:
    """Check local retrieval and LLM endpoint configuration."""
    config_with_sources = _load_config_safe(as_json=as_json)
    try:
        target_workspace, record = resolve_workspace(config_with_sources.config, corpus)
    except StructuredCLIError as exc:
        _handle_structured_error(exc, as_json=as_json)

    result = run_doctor(
        config_with_sources,
        verbose=verbose,
        skip_connectivity=skip_connectivity,
        retrieval_only=retrieval,
        workspace=target_workspace if corpus is not None else None,
    )
    if as_json:
        emit_json(
            doctor_result_to_dict(
                result,
                workspace=target_workspace,
                corpus=record.name if record else corpus,
            )
        )
    else:
        typer.echo(format_doctor_result(result, verbose=verbose))
    raise SystemExit(result.exit_code)


@app.command(name="print-config")
def print_config(
    show_sources: Annotated[
        bool,
        typer.Option("--sources", "-s", help="Show where each value comes from"),
    ] = True,
    as_json: Annotated[bool, typer.Option("--json", help="Emit structured JSON output.")] = False,
) -> None:
    """Show resolved configuration (secrets redacted)."""
    config_with_sources = _load_config_safe(as_json=as_json)

    if as_json:
        values = config_with_sources.config.display()
        payload = {"config": values}
        if show_sources:
            payload["sources"] = {key: config_with_sources.sources[key] for key in values}
        emit_json(payload)
    elif show_sources:
        typer.echo("Configuration:")
        typer.echo(format_config_with_sources(config_with_sources))
    else:
        typer.echo("Configuration:")
        for key, value in config_with_sources.config.display().items():
            typer.echo(f"  {key}: {value}")


if __name__ == "__main__":
    app()
