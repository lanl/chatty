"""Structured JSON output, deterministic exit codes, and CLI error payloads."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from copy import copy
from difflib import get_close_matches
from enum import Enum
from typing import TYPE_CHECKING, Any, NoReturn

import typer
from typer.core import TyperGroup

if TYPE_CHECKING:
    import click
    from click import exceptions as parser_errors
else:
    # Typer began bundling its own Click parser in 0.26.
    try:
        from typer._click import exceptions as parser_errors
    except ImportError:
        from click import exceptions as parser_errors

# Deterministic CLI exit codes for machine-readable agent workflows.
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_NOT_FOUND = 3
EXIT_INDEX_NOT_BUILT = 4
EXIT_CONFLICT = 5
EXIT_OFFLINE = 6
EXIT_CLAIM_NOT_SUPPORTED = 7
EXIT_CONFIRMATION_REQUIRED = 8

# The exit status of every structured error code in the suite. An error code
# exits with the same status in chatty, text-fetch and LitKit, so an agent can
# read statuses the same way whichever tool it runs. Codes that only another
# tool emits are listed so that no tool gives their status another meaning.
# Add codes, but don't renumber them. tests/test_exit_codes.py checks chatty's
# call sites and the other tools' tables against this one.
SUITE_EXIT_CODES: dict[str, int] = {
    # Unclassified failures; read the message.
    "error": EXIT_ERROR,  # text-fetch
    "internal_error": EXIT_ERROR,
    "checkpoint_unreadable": EXIT_ERROR,
    "collection_failed": EXIT_ERROR,
    "corrupt_corpus": EXIT_ERROR,
    "corrupt_job_record": EXIT_ERROR,
    "dependency_missing": EXIT_ERROR,
    "endpoint_error": EXIT_ERROR,
    "invalid_config": EXIT_ERROR,
    "invalid_model_response": EXIT_ERROR,
    "job_record_failed": EXIT_ERROR,
    "output_too_large": EXIT_ERROR,
    "scheduler_error": EXIT_ERROR,
    "scheduler_unavailable": EXIT_ERROR,
    "source_error": EXIT_ERROR,
    # Fix the arguments.
    "invalid_argument": EXIT_USAGE,
    "usage_error": EXIT_USAGE,  # text-fetch
    "cap_required": EXIT_USAGE,  # text-fetch
    "context_too_small": EXIT_USAGE,
    "not_found": EXIT_NOT_FOUND,
    "index_not_built": EXIT_INDEX_NOT_BUILT,
    # The target's state conflicts with the request.
    "already_exists": EXIT_CONFLICT,
    "ambiguous_identifier": EXIT_CONFLICT,
    "collection_in_progress": EXIT_CONFLICT,
    "index_in_progress": EXIT_CONFLICT,
    "read_only": EXIT_CONFLICT,
    "stale_handle": EXIT_CONFLICT,
    "stale_job": EXIT_CONFLICT,
    "offline_mode": EXIT_OFFLINE,
    "claim_not_supported": EXIT_CLAIM_NOT_SUPPORTED,
    "confirmation_required": EXIT_CONFIRMATION_REQUIRED,
    # Network failures (text-fetch, and chatty doctor's 10 and 11)
    "rate_limited": 9,
    "auth_required": 10,
    "network_error": 11,
    "interrupted": 130,  # text-fetch, Ctrl-C
    # chatty doctor: the test /chat/completions request returned an HTTP error.
    "endpoint_incompatible": 12,
}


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


def versioned(payload: dict[str, Any]) -> dict[str, Any]:
    """Version the response independently of any on-disk corpus schema_version."""
    return {**payload, "response_schema_version": 1}


MCP_MAX_BYTES = 64 * 1024


def emit_mcp_ask(report: dict[str, Any]) -> None:
    """Fit a single generated answer into the MCP subprocess pipe, if possible."""

    def encode(payload: dict[str, Any]) -> bytes:
        return json.dumps(versioned(payload), ensure_ascii=False, separators=(",", ":")).encode()

    data = encode(report)
    coverage = report.get("coverage")
    if len(data) > MCP_MAX_BYTES and coverage and coverage.get("visible_passages"):
        summary = {**coverage, "visible_passages": [], "visible_passages_omitted": True}
        data = encode({**report, "coverage": summary})
    if len(data) > MCP_MAX_BYTES:
        emit_error(
            "output_too_large",
            "The answer exceeds 64 KiB. Use chatty ask --json to export the full record.",
            as_json=True,
        )
    # Avoid platform-specific newline translation at the exact byte limit.
    typer.echo(data, nl=False)


def emit_json(payload: dict[str, Any]) -> None:
    """Emit a deterministic JSON payload to stdout."""
    payload = versioned(payload)
    # ASCII escapes keep redirected JSON valid UTF-8 on Windows code pages.
    if sys.stdout.isatty():
        typer.echo(json.dumps(payload, indent=2))
    else:
        typer.echo(json.dumps(payload, separators=(",", ":")))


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
        typer.echo(json.dumps(versioned(err.to_dict())), err=True)
    else:
        typer.echo(f"Error [{code}]: {message}", err=True)
    raise typer.Exit(exit_code)


def close_names(value: str, candidates: Iterable[str]) -> list[str]:
    """Prefer completions of a partial name, followed by similar spellings."""
    if not value:
        return []
    names = sorted(set(candidates))
    folded = value.casefold()
    prefixes = [name for name in names if name.casefold().startswith(folded)]
    spellings = {name.casefold(): name for name in names}
    similar = [spellings[match] for match in get_close_matches(folded, spellings, n=3)]
    return list(dict.fromkeys([*prefixes, *similar]))[:3]


@contextmanager
def _json_usage_errors(ctx: click.Context) -> Iterator[None]:
    try:
        yield
    except parser_errors.UsageError as exc:
        args: list[str] = list(ctx.meta["chatty.argv"])
        flags = args[: args.index("--")] if "--" in args else args
        if "--json" not in flags:
            raise
        details: dict[str, Any] = {}
        remedies: list[dict[str, Any]] = []
        command_ctx = exc.ctx
        if command_ctx is None:
            command = ctx.meta["chatty.command"]
            command_ctx = command.context_class(command, parent=ctx)
        params = command_ctx.command.get_params(command_ctx)
        opts: dict[str, Any] = {}
        if any(p.name == "as_json" for p in params):
            # Tokenize once more without conversion or callbacks. An unknown option
            # must not hide a later --json or turn a literal argument into a flag.
            probe = copy(command_ctx)
            probe.resilient_parsing = True
            parser = command_ctx.command.make_parser(probe)
            parser.ignore_unknown_options = True
            # A malformed boolean assignment must not prevent a subsequent
            # standalone --json flag from being seen. Keep its argument slot.
            flags_without_values = {
                opt for p in params if getattr(p, "is_flag", False) for opt in p.opts
            }
            tokens = [
                "" if "=" in arg and arg.partition("=")[0] in flags_without_values else arg
                for arg in args
            ]
            opts, _, _ = parser.parse_args(tokens)
            if not opts.get("as_json"):
                raise
        param = exc.param if isinstance(exc, parser_errors.BadParameter) else None
        if isinstance(exc, parser_errors.NoSuchOption | parser_errors.BadOptionUsage):
            details["option"] = exc.option_name
            param = next((p for p in params if exc.option_name in p.opts), None)
            if isinstance(exc, parser_errors.NoSuchOption):
                remedies = [{"kind": "use_option", "option": s} for s in exc.possibilities or ()]
        if param is not None:
            option = param.opts[0]
            details["option"] = option
            details["value"] = (
                None
                if isinstance(exc, parser_errors.MissingParameter | parser_errors.BadOptionUsage)
                or param.name is None
                else opts.get(param.name)
            )
            descriptor = getattr(param, "type_descriptor", None) or getattr(param, "type", None)
            options = getattr(descriptor, "choices", None)
            if options:
                choices = [item.value if isinstance(item, Enum) else item for item in options]
                details["allowed_values"] = choices
                remedies = [
                    {"kind": "use_value", "option": option, "value": match}
                    for match in close_names(str(details["value"] or ""), choices)
                ]
        elif (
            not details
            and isinstance(command_ctx.command, TyperGroup)
            and args
            and not args[0].startswith("-")
        ):
            names = command_ctx.command.list_commands(command_ctx)
            if args[0] not in names:
                details.update(option="command", value=args[0], allowed_values=names)
                remedies = [
                    {"kind": "use_command", "command": name} for name in close_names(args[0], names)
                ]
        emit_error(
            "invalid_argument",
            exc.format_message(),
            as_json=True,
            exit_code=EXIT_USAGE,
            details=details,
            remedies=remedies,
        )


class JSONUsageGroup(TyperGroup):
    """Preserve normal Typer help and render parser failures in the requested format."""

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        ctx.meta.update({"chatty.argv": tuple(args), "chatty.command": self})
        with _json_usage_errors(ctx):
            return super().parse_args(ctx, args)

    def resolve_command(
        self, ctx: click.Context, args: list[str]
    ) -> tuple[str | None, click.Command | None, list[str]]:
        name, command, remaining = super().resolve_command(ctx, args)
        ctx.meta.update({"chatty.argv": tuple(remaining), "chatty.command": command or self})
        return name, command, remaining

    def invoke(self, ctx: click.Context) -> Any:
        with _json_usage_errors(ctx):
            return super().invoke(ctx)


def is_interactive_stdin() -> bool:
    """Return True only when stdin is an interactive terminal."""
    try:
        return sys.stdin.isatty()
    except Exception:
        return False
