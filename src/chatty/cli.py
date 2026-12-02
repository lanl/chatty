"""Typer CLI entrypoint for chatty."""

import sqlite3
import tarfile
from enum import Enum
from pathlib import Path
from typing import Annotated

import typer

from chatty import __version__
from chatty.config import format_config_with_sources, load_config
from chatty.diagnostics import check_models, format_doctor_result, run_doctor
from chatty.rag.indexing import index_documents, install_example
from chatty.rag.litkit_provider import LitkitError, LitkitProvider
from chatty.rag.models import prepare_models
from chatty.rag.provider import source_location


def version_callback(value: bool) -> None:
    """Print version and exit."""
    if value:
        typer.echo(f"chatty {__version__}")
        raise typer.Exit()


app = typer.Typer(
    name="chatty",
    help="A terminal UI chatbot for OpenAI-compatible endpoints.",
    no_args_is_help=True,
)


@app.callback()
def main(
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
    """chatty - A terminal UI chatbot for OpenAI-compatible endpoints."""
    pass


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
    # Build CLI overrides dict (only non-None values)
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

    config_with_sources = load_config(cli_overrides=cli_overrides)

    # Get query file path if provided
    query_file_path: str | None = None
    if query_file is not None:
        query_file_path = query_file.name

    # Get session file path if provided
    session_path: Path | None = None
    if session is not None:
        session_path = session.expanduser()
        if not session_path.exists():
            typer.echo(f"Error: Session file not found: {session_path}", err=True)
            raise typer.Exit(1)

    # Launch the UI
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
            help="Copy the sample corpus into example/documents and the JATS article into example/articles.",
        ),
    ] = False,
) -> None:
    """Print the absolute workspace path shared with LitKit."""
    path = load_config().config.get_rag_workspace().resolve()
    if example:
        try:
            install_example(path)
        except OSError as exc:
            typer.echo(f"Could not prepare the example: {exc}", err=True)
            raise typer.Exit(1) from exc
    typer.echo(str(path))


class PdfBackend(str, Enum):
    auto = "auto"
    fast = "fast"
    docling = "docling"
    grobid = "grobid"


class OcrEngine(str, Enum):
    auto = "auto"
    vision = "vision"
    tesseract = "tesseract"
    off = "off"


@app.command()
def index(
    source: Annotated[Path | None, typer.Argument(help="Folder or document to index.")] = None,
    example: Annotated[bool, typer.Option(help="Index the bundled sample documents.")] = False,
    rich: Annotated[
        bool, typer.Option(help="Use Granite-Docling for equations, tables and scans.")
    ] = False,
    pdf_backend: Annotated[PdfBackend | None, typer.Option(help="PDF converter.")] = None,
    ocr_engine: Annotated[
        OcrEngine | None, typer.Option(help="OCR engine for scanned pages.")
    ] = None,
    update: Annotated[bool, typer.Option(help="Append documents to the existing index.")] = False,
) -> None:
    """Import documents and build a local search index."""
    if (source is None) != example:
        raise typer.BadParameter("Supply a document source or --example, exactly once.")
    if rich and pdf_backend not in (None, PdfBackend.docling):
        raise typer.BadParameter("--rich requires --pdf-backend docling.")
    workspace = load_config().config.get_rag_workspace().resolve()
    try:
        path = install_example(workspace) if source is None else source.expanduser().resolve()
        index_documents(
            path,
            workspace,
            pdf_backend="docling" if rich else (pdf_backend.value if pdf_backend else None),
            ocr_engine=ocr_engine.value if ocr_engine else None,
            update=update,
            report=typer.echo,
        )
    except (RuntimeError, ValueError, ImportError, OSError, sqlite3.Error, tarfile.TarError) as exc:
        typer.echo(f"Could not index documents: {exc}", err=True)
        raise typer.Exit(1) from exc


@app.command()
def models(
    download: Annotated[
        bool,
        typer.Option("--download", help="Download missing embedding models from Hugging Face."),
    ] = False,
    with_pdf: Annotated[
        bool, typer.Option("--with-pdf", help="Include the Granite-Docling PDF model.")
    ] = False,
) -> None:
    """Show local embedding model availability and download sizes."""
    path = load_config().config.get_rag_workspace()
    for check in check_models(path, with_pdf=with_pdf):
        typer.echo(check.message)
    if download:
        try:
            for message in prepare_models(path, with_pdf=with_pdf):
                typer.echo(message)
        except RuntimeError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(1) from exc


@app.command()
def retrieve(
    query: Annotated[str, typer.Argument(help="Question to look up in the local index.")],
) -> None:
    """Print matching passages and their sources without an LLM endpoint."""
    config = load_config().config
    try:
        provider = LitkitProvider(
            config.get_rag_workspace(), config.rag_top_papers, config.rag_top_chunks
        )
        chunks = provider.retrieve(query)
    except LitkitError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    if not chunks:
        typer.echo("No passages found.", err=True)
        raise typer.Exit(1)
    for chunk in chunks:
        source = " · ".join(
            filter(
                None,
                [
                    chunk.paper_title,
                    chunk.pmcid,
                    chunk.pmid,
                    source_location(chunk.source_path, chunk.page),
                ],
            )
        )
        typer.echo(f"{source or 'Untitled source'} [chunk {chunk.chunk_id}]\n{chunk.text}\n")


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
) -> None:
    """Check local retrieval and LLM endpoint configuration."""
    config_with_sources = load_config()
    result = run_doctor(
        config_with_sources,
        verbose=verbose,
        skip_connectivity=skip_connectivity,
        retrieval_only=retrieval,
    )
    typer.echo(format_doctor_result(result, verbose=verbose))
    raise SystemExit(result.exit_code)


@app.command(name="print-config")
def print_config(
    show_sources: Annotated[
        bool,
        typer.Option("--sources", "-s", help="Show where each value comes from"),
    ] = True,
) -> None:
    """Show resolved configuration (secrets redacted)."""
    config_with_sources = load_config()

    if show_sources:
        typer.echo("Configuration:")
        typer.echo(format_config_with_sources(config_with_sources))
    else:
        typer.echo("Configuration:")
        for key, value in config_with_sources.config.display().items():
            typer.echo(f"  {key}: {value}")


if __name__ == "__main__":
    app()
