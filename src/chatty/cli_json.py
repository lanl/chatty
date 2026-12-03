"""Structured JSON output, deterministic exit codes, and CLI error payloads."""

from __future__ import annotations

import json
import sys
from typing import Any, NoReturn

import typer

# Deterministic CLI exit codes for machine-readable agent workflows.
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_NOT_FOUND = 3
EXIT_INDEX_NOT_BUILT = 4
EXIT_CONFLICT = 5
EXIT_OFFLINE = 6
EXIT_CLAIM_NOT_SUPPORTED = 7


class StructuredCLIError(Exception):
    """Base error carrying a machine-readable error code and deterministic exit code."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        exit_code: int = EXIT_ERROR,
        details: dict[str, Any] | None = None,
        remedies: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.exit_code = exit_code
        self.details: dict[str, Any] = details or {}
        self.remedies = remedies or []

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "error": {
                "code": self.code,
                "message": self.message,
            }
        }
        if self.details:
            payload["error"]["details"] = self.details
        if self.remedies:
            payload["error"]["remedies"] = self.remedies
        return payload


def emit_json(payload: Any) -> None:
    """Emit a deterministic JSON payload to stdout."""
    typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))


def emit_error(
    code: str,
    message: str,
    *,
    as_json: bool,
    exit_code: int = EXIT_ERROR,
    details: dict[str, Any] | None = None,
    remedies: list[dict[str, Any]] | None = None,
) -> NoReturn:
    """Emit an error to stderr (structured JSON when as_json=True) and exit."""
    if as_json:
        err = StructuredCLIError(
            code, message, exit_code=exit_code, details=details, remedies=remedies
        )
        typer.echo(json.dumps(err.to_dict(), ensure_ascii=False), err=True)
    else:
        typer.echo(f"Error [{code}]: {message}", err=True)
    raise typer.Exit(exit_code)


def is_interactive_stdin() -> bool:
    """Return True only when stdin is an interactive terminal."""
    try:
        return sys.stdin.isatty()
    except Exception:
        return False
