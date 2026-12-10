"""An error code exits with the same status in chatty, text-fetch and LitKit."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from chatty import cli_json, diagnostics
from chatty.cli_json import EXIT_ERROR, SUITE_EXIT_CODES

ROOT = Path(__file__).resolve().parents[1]
CODE = re.compile(r"[a-z]+(?:_[a-z]+)*")
# Callables whose error code is the first argument and whose exit status
# defaults to EXIT_ERROR.
STRUCTURED = {"emit_error", "StructuredCLIError", "RetrievalError", "CorpusError"}


def _status(node: ast.expr) -> int:
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if isinstance(node, ast.Name) and node.id.startswith("EXIT_"):
        return int(getattr(cli_json, node.id))
    raise AssertionError(f"Unrecognized exit status expression: {ast.unparse(node)}")


def _literal_codes(node: ast.expr) -> list[str]:
    """The codes of a literal or a conditional choice between literals."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value] if CODE.fullmatch(node.value) else []
    if isinstance(node, ast.IfExp):
        body, orelse = _literal_codes(node.body), _literal_codes(node.orelse)
        return body + orelse if body and orelse else []
    return []


def _passes_through(code: ast.expr, status: ast.expr | None) -> bool:
    """Re-raising another error's code with its own status (exc.code, exc.exit_code)."""
    return (
        isinstance(code, ast.Attribute)
        and code.attr == "code"
        and isinstance(status, ast.Attribute)
        and status.attr == "exit_code"
    )


def _call_sites() -> list[tuple[str, str, int]]:
    """Every (location, code, status) pair chatty can raise or emit."""
    sites = []
    unrecognized = []
    for path in sorted((ROOT / "src" / "chatty").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            where = f"{path.relative_to(ROOT)}:{getattr(node, 'lineno', 0)}"
            # `code, code_exit = "dependency_missing", EXIT_ERROR`, later passed on.
            if (
                isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Tuple)
                and len(node.value.elts) == 2
                and _literal_codes(node.value.elts[0])
                and isinstance(node.value.elts[1], ast.Name)
                and node.value.elts[1].id.startswith("EXIT_")
            ):
                code = _literal_codes(node.value.elts[0])[0]
                sites.append((where, code, _status(node.value.elts[1])))
                continue
            if not isinstance(node, ast.Call) or not node.args:
                continue
            name = getattr(node.func, "id", getattr(node.func, "attr", ""))
            given = [k.value for k in node.keywords if k.arg == "exit_code"]
            status = given[0] if given else None
            codes = _literal_codes(node.args[0])
            # Subclasses with their own __init__ pass a literal code to super().__init__.
            if name == "__init__" and codes:
                pass
            elif not given and name not in STRUCTURED:
                continue
            if codes:
                value = EXIT_ERROR if status is None else _status(status)
                sites.extend((where, code, value) for code in codes)
            elif _passes_through(node.args[0], status):
                continue
            elif (
                isinstance(node.args[0], ast.Name)
                and isinstance(status, ast.Name)
                and not status.id.startswith("EXIT_")
            ):
                continue  # A (code, status) pair from a tuple assignment, checked above.
            else:
                unrecognized.append(where)
    assert unrecognized == [], "Use a literal code so its status can be checked"
    return sites


def test_every_chatty_error_exits_with_the_suite_status_of_its_code() -> None:
    sites = _call_sites()
    assert len(sites) > 50  # The scan still finds chatty's error call sites.
    wrong = [
        (where, code, status)
        for where, code, status in sites
        if SUITE_EXIT_CODES.get(code) != status
    ]
    assert wrong == [], "Add the code to SUITE_EXIT_CODES or use its status"


def test_agent_guide_table_matches_the_suite_table() -> None:
    guide = (ROOT / "docs" / "agent-skill" / "SKILL.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| (\d+) \| (.+?) \|", guide, flags=re.MULTILINE)
    documented = {
        code: int(status) for status, codes in rows for code in re.findall(r"`([a-z_]+)`", codes)
    }
    assert documented, "The agent guide no longer has an exit table"
    assert {code: SUITE_EXIT_CODES.get(code) for code in documented} == documented
    # Every status chatty itself can exit with is documented.
    chatty_statuses = {status for _, _, status in _call_sites()} | set(DOCTOR.values())
    assert chatty_statuses <= set(documented.values())


# chatty doctor writes a report instead of a structured error, but exits with
# the suite status of the code each failure matches.
DOCTOR_CODES = {
    "EXIT_MISSING_CONFIG": "invalid_config",
    "EXIT_AUTH_FAILURE": "auth_required",
    "EXIT_NETWORK_FAILURE": "network_error",
    "EXIT_API_INCOMPATIBLE": "endpoint_incompatible",
}
DOCTOR = {name: SUITE_EXIT_CODES[code] for name, code in DOCTOR_CODES.items()}


def test_doctor_exits_with_the_suite_status_of_each_failure() -> None:
    statuses = {
        name: value
        for name, value in vars(diagnostics).items()
        if name.startswith("EXIT_") and name != "EXIT_OK"
    }
    assert statuses == DOCTOR, "Map each new doctor status to a suite code in DOCTOR_CODES"
    assert statuses == {
        "EXIT_MISSING_CONFIG": 1,
        "EXIT_AUTH_FAILURE": 10,
        "EXIT_NETWORK_FAILURE": 11,
        "EXIT_API_INCOMPATIBLE": 12,
    }
    assert diagnostics.EXIT_OK == 0


def test_text_fetch_uses_the_suite_table() -> None:
    agent = pytest.importorskip("text_fetch.cli._agent")
    assert {code: SUITE_EXIT_CODES.get(code) for code in agent.EXIT_CODES} == agent.EXIT_CODES


def test_litkit_uses_the_suite_table() -> None:
    commands = pytest.importorskip("litkit.retrieval.cli_commands")
    table = commands.EXIT_CODES
    assert {code: SUITE_EXIT_CODES.get(code) for code in table} == table


def test_statuses_are_not_renumbered() -> None:
    # A frozen copy: change a status only as a coordinated, breaking change to
    # chatty, text-fetch and LitKit.
    assert SUITE_EXIT_CODES == {
        "error": 1,
        "internal_error": 1,
        "checkpoint_unreadable": 1,
        "collection_failed": 1,
        "corrupt_corpus": 1,
        "corrupt_job_record": 1,
        "dependency_missing": 1,
        "endpoint_error": 1,
        "invalid_config": 1,
        "invalid_model_response": 1,
        "job_record_failed": 1,
        "scheduler_error": 1,
        "scheduler_unavailable": 1,
        "source_error": 1,
        "invalid_argument": 2,
        "usage_error": 2,
        "cap_required": 2,
        "context_too_small": 2,
        "not_found": 3,
        "index_not_built": 4,
        "already_exists": 5,
        "ambiguous_identifier": 5,
        "collection_in_progress": 5,
        "index_in_progress": 5,
        "read_only": 5,
        "stale_handle": 5,
        "stale_job": 5,
        "offline_mode": 6,
        "claim_not_supported": 7,
        "confirmation_required": 8,
        "rate_limited": 9,
        "auth_required": 10,
        "network_error": 11,
        "interrupted": 130,
        "endpoint_incompatible": 12,
    }
