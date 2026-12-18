"""Connectivity diagnostics for chatty doctor command."""

from __future__ import annotations

import os
import sqlite3
import ssl
import subprocess
import tomllib
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from chatty.cli_json import SUITE_EXIT_CODES
from chatty.client.http import build_sync_client
from chatty.client.openai_client import model_context_length
from chatty.config import CHECK_KEY_FILE_MODE, _display_url
from chatty.corpora import check_retrieval_tables, open_readonly_db
from chatty.rag.litkit_provider import database_path, missing_indices
from chatty.rag.models import PDF_MODEL, HubModel, model_cache, required_models

if TYPE_CHECKING:
    from chatty.config import ConfigWithSources


# Doctor exits with the suite-wide status of the error code each failure
# matches, so it reads like every other command in the suite.
EXIT_OK = 0
EXIT_MISSING_CONFIG = SUITE_EXIT_CODES["invalid_config"]  # 1
EXIT_AUTH_FAILURE = SUITE_EXIT_CODES["auth_required"]  # 10
EXIT_NETWORK_FAILURE = SUITE_EXIT_CODES["network_error"]  # 11
EXIT_API_INCOMPATIBLE = SUITE_EXIT_CODES["endpoint_incompatible"]  # 12


@dataclass
class DiagnosticResult:
    """Result of a diagnostic check."""

    passed: bool
    message: str
    detail: str | None = None


@dataclass
class DoctorResult:
    """Aggregate result of all doctor checks."""

    exit_code: int
    config_checks: list[DiagnosticResult]
    connectivity_checks: list[DiagnosticResult]
    retrieval_checks: list[DiagnosticResult] = field(default_factory=list)
    retrieval_optional: bool = False
    ingestion: list[str] = field(default_factory=list)


def check_config(config_with_sources: ConfigWithSources) -> list[DiagnosticResult]:
    """Check configuration validity."""
    results: list[DiagnosticResult] = []
    config = config_with_sources.config
    sources = config_with_sources.sources

    # Check base_url
    if config.base_url:
        results.append(
            DiagnosticResult(
                passed=True,
                message=f"base_url: {_display_url(config.base_url)}",
                detail=f"from: {sources.get('base_url', 'unknown')}",
            )
        )
    else:
        results.append(
            DiagnosticResult(
                passed=False,
                message="base_url: (not set)",
                detail="Set OPENAI_BASE_URL or add base_url to config.toml",
            )
        )

    # Check api_key or api_key_file
    if config.api_key_file:
        file_path = config.api_key_file.expanduser()
        if file_path.exists():
            # Check permissions
            mode = file_path.stat().st_mode & 0o777
            if CHECK_KEY_FILE_MODE and mode & 0o077:
                results.append(
                    DiagnosticResult(
                        passed=False,
                        message=f"api_key_file: {file_path}",
                        detail=f"Insecure permissions ({oct(mode)}). Run: chmod 600 {file_path}",
                    )
                )
            else:
                results.append(
                    DiagnosticResult(
                        passed=True,
                        message="api_key: ********",
                        detail=f"from: api_key_file → {file_path}",
                    )
                )
        else:
            results.append(
                DiagnosticResult(
                    passed=False,
                    message=f"api_key_file: {file_path}",
                    detail="File not found",
                )
            )
    elif config.api_key:
        results.append(
            DiagnosticResult(
                passed=True,
                message="api_key: ********",
                detail=f"from: {sources.get('api_key', 'unknown')}",
            )
        )
    else:
        results.append(
            DiagnosticResult(
                passed=False,
                message="api_key: (not set)",
                detail="Set OPENAI_API_KEY or api_key_file",
            )
        )

    # Check CA bundle if specified
    if config.ca_bundle:
        ca_path = Path(config.ca_bundle).expanduser()
        if ca_path.exists():
            results.append(
                DiagnosticResult(
                    passed=True,
                    message=f"ca_bundle: {config.ca_bundle}",
                    detail=f"from: {sources.get('ca_bundle', 'unknown')}",
                )
            )
        else:
            results.append(
                DiagnosticResult(
                    passed=False,
                    message=f"ca_bundle: {config.ca_bundle}",
                    detail="File not found",
                )
            )
    else:
        results.append(
            DiagnosticResult(
                passed=True,
                message="ca_bundle: system",
                detail="Using system CA certificates",
            )
        )

    # Show other config values
    results.append(
        DiagnosticResult(
            passed=True,
            message=f"model: {config.model}",
            detail=f"from: {sources.get('model', 'unknown')}",
        )
    )
    results.append(
        DiagnosticResult(
            passed=True,
            message=f"stream: {config.stream}",
            detail=f"from: {sources.get('stream', 'unknown')}",
        )
    )
    results.append(
        DiagnosticResult(
            passed=True,
            message=f"verify_tls: {config.verify_tls}",
            detail=f"from: {sources.get('verify_tls', 'unknown')}",
        )
    )

    return results


def check_connectivity(config_with_sources: ConfigWithSources) -> list[DiagnosticResult]:
    """Check network connectivity to the endpoint."""
    results: list[DiagnosticResult] = []
    config = config_with_sources.config

    # Skip connectivity checks if config is invalid
    if not config.base_url:
        results.append(
            DiagnosticResult(
                passed=False,
                message="TLS handshake: skipped",
                detail="base_url not configured",
            )
        )
        return results

    try:
        # Use shared HTTP client builder
        with build_sync_client(config, timeout=10.0) as client:
            # Step 1: TLS handshake (just connect)
            try:
                # Try to reach the models endpoint (doesn't require auth usually)
                client.get(f"{config.base_url}/models")
                results.append(
                    DiagnosticResult(
                        passed=True,
                        message="TLS handshake successful",
                    )
                )
            except ssl.SSLError:
                results.append(
                    DiagnosticResult(
                        passed=False,
                        message="TLS handshake failed",
                        detail="Check the server certificate and CA bundle.",
                    )
                )
                return results
            except httpx.ConnectError:
                results.append(
                    DiagnosticResult(
                        passed=False,
                        message="Connection failed",
                        detail="Check the endpoint address and proxy settings.",
                    )
                )
                return results

            # Step 2: Authentication check
            try:
                api_key = config.get_api_key()
            except ValueError:
                results.append(
                    DiagnosticResult(
                        passed=False,
                        message="Authentication: could not load API key",
                        detail="Check the API key file and its permissions.",
                    )
                )
                return results

            headers = {"Authorization": f"Bearer {api_key}"}

            # Step 3: Test /chat/completions endpoint
            try:
                chat_response = client.post(
                    f"{config.base_url}/chat/completions",
                    json={
                        "model": config.model,
                        "messages": [{"role": "user", "content": "test"}],
                        "max_tokens": 1,
                    },
                    headers=headers,
                )
            except httpx.TimeoutException:
                results.append(
                    DiagnosticResult(
                        passed=False,
                        message="Request timeout",
                        detail="Endpoint did not respond in time",
                    )
                )
                return results

            if chat_response.status_code == 401:
                results.append(
                    DiagnosticResult(
                        passed=False,
                        message="Authentication failed",
                        detail="Invalid API key",
                    )
                )
                return results
            elif chat_response.status_code == 403:
                results.append(
                    DiagnosticResult(
                        passed=False,
                        message="Authentication failed",
                        detail="API key does not have access to this endpoint",
                    )
                )
                return results

            results.append(
                DiagnosticResult(
                    passed=True,
                    message="Authentication valid",
                )
            )

            if chat_response.status_code == 404:
                results.append(
                    DiagnosticResult(
                        passed=False,
                        message="Endpoint does not support /chat/completions",
                        detail="Got 404. Check that base_url points to an OpenAI-compatible API.",
                    )
                )
                return results

            if chat_response.status_code >= 400:
                # Error bodies and transport exceptions can echo URLs and
                # Authorization headers. Keep only a status and safe guidance.
                results.append(
                    DiagnosticResult(
                        passed=False,
                        message=f"API error: {chat_response.status_code}",
                        detail="Check the model name and endpoint configuration.",
                    )
                )
                return results

            # Success!
            results.append(
                DiagnosticResult(
                    passed=True,
                    message="Endpoint supports /chat/completions",
                )
            )

            # Step 4: Check context_window availability if "auto"
            if config.context_window == "auto":
                try:
                    models_response = client.get(
                        f"{config.base_url}/models",
                        headers=headers,
                    )
                    if models_response.status_code == 200:
                        context_length = model_context_length(models_response.json(), config.model)
                        if context_length is not None:
                            results.append(
                                DiagnosticResult(
                                    passed=True,
                                    message=f"context_window: auto → {context_length:,} tokens",
                                    detail=f"Fetched from /models for {config.model}",
                                )
                            )
                        else:
                            results.append(
                                DiagnosticResult(
                                    passed=False,
                                    message="context_window: auto (unavailable)",
                                    detail=(
                                        f"/models endpoint does not provide context_length "
                                        f"for model '{config.model}'. "
                                        "Set context_window to an explicit value in chatty.toml."
                                    ),
                                )
                            )
                    else:
                        results.append(
                            DiagnosticResult(
                                passed=False,
                                message="context_window: auto (check failed)",
                                detail=f"/models returned {models_response.status_code}",
                            )
                        )
                except Exception:
                    results.append(
                        DiagnosticResult(
                            passed=False,
                            message="context_window: auto (check failed)",
                            detail="Could not read the model information.",
                        )
                    )
            else:
                # Explicit value configured
                results.append(
                    DiagnosticResult(
                        passed=True,
                        message=f"context_window: {config.context_window:,} tokens",
                        detail="Explicit value configured",
                    )
                )

    except Exception:
        results.append(
            DiagnosticResult(
                passed=False,
                message="Unexpected error",
                detail="Check the endpoint and request settings.",
            )
        )

    return results


def _model_status(model: HubModel, cache: Path) -> DiagnosticResult:
    try:
        ready = model.ready(cache)
    except ImportError:
        return DiagnosticResult(
            False, f"{model.repo}: indexing dependencies missing", "Install chatty-cli[index]."
        )
    except (ValueError, OSError) as exc:
        return DiagnosticResult(False, f"{model.repo}: cache unreadable", str(exc))
    status = "ready" if ready else "missing or incomplete"
    command = "chatty models --download" + (" --with-pdf" if model == PDF_MODEL else "")
    return DiagnosticResult(
        ready,
        f"{model.repo}: {status} (~{model.download_mb} MB download, cache: {cache / 'hub'})",
        None if ready else f"Run {command}.",
    )


def check_models(workspace: Path, *, with_pdf: bool = False) -> list[DiagnosticResult]:
    cache = model_cache(workspace)
    return [_model_status(model, cache) for model in required_models(with_pdf)]


def _tesseract_status(
    executable: Path, tessdata: Path | None, language: str, rasterizer: bool
) -> str:
    def output(arguments: list[str]) -> list[str]:
        return (
            subprocess.check_output(
                [str(executable), *arguments], stderr=subprocess.STDOUT, timeout=5
            )
            .decode("utf-8", "replace")
            .splitlines()
        )

    try:
        version = output(["--version"])
        label = version[0] if version else "installed"
        if not rasterizer:
            return f"{label} (missing PDF rasterizer)"
        languages = output(
            ["--list-langs", *(["--tessdata-dir", str(tessdata)] if tessdata else [])]
        )
        missing = set(language.split("+")).difference(languages)
        if missing:
            return f"{label} (missing language data: {', '.join(sorted(missing))})"
        return f"{label} (ready)"
    except (OSError, subprocess.SubprocessError):
        return "unavailable (could not run tesseract)"


def ingestion_capabilities(workspace: Path, *, skip_network: bool) -> list[str]:
    """Describe optional tools without making them prerequisites for chat or retrieval."""
    vision = False
    tesseract = "missing"
    url = os.environ.get("GROBID_URL", "").strip()
    try:
        from text_fetch.config import get_ocr_lang, get_setting, load_config
        from text_fetch.corpus_ocr import (
            find_tesseract,
            is_rasterizer_available,
            is_vision_available,
        )
    except ImportError:
        tesseract = "unavailable (install chatty-cli[index])"
    else:
        config = load_config()
        if not url and config.config_path:
            # Only probe an explicitly configured endpoint. text-fetch supplies
            # a localhost default even when the user's TOML has no GROBID section.
            try:
                with Path(config.config_path).open("rb") as stream:
                    grobid = tomllib.load(stream).get("grobid")
                value = grobid.get("url") if isinstance(grobid, dict) else None
                url = value.strip() if isinstance(value, str) else ""
            except (OSError, ValueError):
                pass
        rasterizer = is_rasterizer_available()
        vision = rasterizer and is_vision_available()
        command = get_setting("ocr.tesseract_cmd", config=config)
        installation = find_tesseract(
            tesseract_cmd=command, tessdata_dir=get_setting("ocr.tessdata_dir", config=config)
        )
        if installation:
            if (
                command
                and config.config_path
                and Path(config.config_path) == Path.cwd() / "text-fetch.toml"
                and not os.environ.get("TEXT_FETCH_TESSERACT_CMD")
            ):
                tesseract = "configured by text-fetch.toml (unverified)"
            else:
                tesseract = _tesseract_status(
                    installation.executable,
                    installation.tessdata_dir,
                    get_ocr_lang(config=config),
                    rasterizer,
                )
    checks = [
        f"Apple Vision: {'ready' if vision else 'missing'}",
        f"Tesseract: {tesseract}",
        _model_status(PDF_MODEL, model_cache(workspace)).message,
    ]
    if url:
        status = "connectivity check skipped"
        if not skip_network:
            try:
                response = httpx.get(f"{url.rstrip('/')}/api/isalive", timeout=5.0)
                status = (
                    "reachable" if response.status_code == 200 else f"HTTP {response.status_code}"
                )
            except (httpx.HTTPError, httpx.InvalidURL):
                status = "unreachable"
        checks.append(f"GROBID: {status}")
    return checks


def check_retrieval(workspace: Path) -> list[DiagnosticResult]:
    checks = check_models(workspace)
    missing = missing_indices(workspace)
    if missing:
        state = "missing" if len(missing) == 2 else "partial"
        indices = DiagnosticResult(
            False,
            f"FAISS indices {state} in {workspace / 'indices'}",
            f"Missing {', '.join(missing)}. Run chatty index --example or chatty index YOUR_FOLDER.",
        )
    else:
        indices = DiagnosticResult(
            True, f"Both FAISS index files present in {workspace / 'indices'}"
        )
    db = database_path(workspace)
    if not db.is_file():
        database = DiagnosticResult(
            False, f"SQLite database missing: {db}", "Run chatty index with your source folder."
        )
    else:
        try:
            with closing(open_readonly_db(db)) as conn:
                check_retrieval_tables(conn)
        except (sqlite3.Error, OSError) as exc:
            database = DiagnosticResult(
                False,
                f"SQLite retrieval tables unreadable: {db}",
                f"{exc}. Restore a working corpus backup or index your sources in a new workspace.",
            )
        else:
            database = DiagnosticResult(True, f"SQLite retrieval tables readable: {db}")
    return [*checks, indices, database]


def run_doctor(
    config_with_sources: ConfigWithSources,
    *,
    verbose: bool = False,  # noqa: ARG001 - reserved for future use
    skip_connectivity: bool = False,
    retrieval_only: bool = False,
    workspace: Path | None = None,
) -> DoctorResult:
    """Run all diagnostic checks and return aggregated result."""
    config = config_with_sources.config
    retrieval_required = (
        retrieval_only or workspace is not None or config.rag_provider.lower() == "litkit"
    )
    target_workspace = (
        workspace.expanduser().resolve()
        if workspace is not None
        else config.get_rag_workspace().resolve()
    )
    retrieval_checks = check_retrieval(target_workspace)
    ingestion = ingestion_capabilities(
        target_workspace, skip_network=skip_connectivity or retrieval_only
    )
    retrieval_ok = all(check.passed for check in retrieval_checks)
    if retrieval_only:
        return DoctorResult(
            EXIT_OK if retrieval_ok else EXIT_MISSING_CONFIG,
            [],
            [],
            retrieval_checks,
            ingestion=ingestion,
        )
    config_checks = check_config(config_with_sources)

    # Determine if we should skip connectivity
    config_passed = all(
        c.passed for c in config_checks if "base_url" in c.message or "api_key" in c.message
    )

    if skip_connectivity or not config_passed:
        connectivity_checks = []
        exit_code = EXIT_MISSING_CONFIG if not config_passed else EXIT_OK
    else:
        connectivity_checks = check_connectivity(config_with_sources)

        # Determine exit code from connectivity results
        if not connectivity_checks:
            exit_code = EXIT_OK
        elif any("TLS" in c.message and not c.passed for c in connectivity_checks) or any(
            "Connection" in c.message and not c.passed for c in connectivity_checks
        ):
            exit_code = EXIT_NETWORK_FAILURE
        elif any("Authentication" in c.message and not c.passed for c in connectivity_checks):
            exit_code = EXIT_AUTH_FAILURE
        elif any("does not support" in c.message for c in connectivity_checks) or any(
            "API error" in c.message for c in connectivity_checks
        ):
            exit_code = EXIT_API_INCOMPATIBLE
        elif all(c.passed for c in connectivity_checks):
            exit_code = EXIT_OK
        else:
            exit_code = EXIT_NETWORK_FAILURE

    return DoctorResult(
        exit_code=exit_code
        if exit_code or retrieval_ok or not retrieval_required
        else EXIT_MISSING_CONFIG,
        retrieval_optional=not retrieval_required,
        ingestion=ingestion,
        retrieval_checks=retrieval_checks,
        config_checks=config_checks,
        connectivity_checks=connectivity_checks,
    )


def _should_show_detail(check: DiagnosticResult, verbose: bool) -> bool:
    """Determine if we should show the detail for a check."""
    if not check.detail:
        return False
    return verbose or not check.passed


def format_doctor_result(result: DoctorResult, *, verbose: bool = False) -> str:
    """Format doctor result for display."""
    lines: list[str] = []

    if result.ingestion:
        lines.append("Ingestion Capabilities:")
        lines.extend(f"  {message}" for message in result.ingestion)

    for heading, checks in (
        (
            "Local retrieval (optional for chat)"
            if result.retrieval_optional
            else "Local retrieval",
            result.retrieval_checks,
        ),
        ("LLM configuration", result.config_checks),
        ("Connectivity", result.connectivity_checks),
    ):
        if not checks:
            continue
        if lines:
            lines.append("")
        lines.append(f"{heading}:")
        for check in checks:
            symbol = "✓" if check.passed else "✗"
            lines.append(f"  {symbol} {check.message}")
            if _should_show_detail(check, verbose):
                lines.append(f"    {check.detail}")

    lines.append("")
    if result.exit_code == EXIT_OK:
        if result.retrieval_optional and any(not check.passed for check in result.retrieval_checks):
            lines.append("LLM checks passed. Local retrieval needs setup.")
        else:
            lines.append("All checks passed.")
    else:
        lines.append(f"Some checks failed (exit code {result.exit_code}).")

    return "\n".join(lines)


def doctor_result_to_dict(
    result: DoctorResult,
    *,
    workspace: Path,
    corpus: str | None = None,
) -> dict[str, Any]:
    """Serialize a DoctorResult into a stable JSON-friendly dictionary."""

    def serialize_checks(checks: list[DiagnosticResult]) -> list[dict[str, Any]]:
        return [
            {
                "passed": check.passed,
                "message": check.message,
                "detail": check.detail,
            }
            for check in checks
        ]

    return {
        "ok": result.exit_code == EXIT_OK,
        "exit_code": result.exit_code,
        "corpus": corpus,
        "workspace": str(workspace),
        "hf_cache": str(model_cache(workspace)),
        "retrieval_optional": result.retrieval_optional,
        "ingestion": result.ingestion,
        "retrieval_checks": serialize_checks(result.retrieval_checks),
        "config_checks": serialize_checks(result.config_checks),
        "connectivity_checks": serialize_checks(result.connectivity_checks),
    }
