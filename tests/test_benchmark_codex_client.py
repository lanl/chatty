"""The #211 driver reads commands, exits and the final answer from Codex events."""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest


@pytest.fixture
def codex_client(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import codex_client

    yield codex_client
    sys.modules.pop("codex_client", None)


@pytest.fixture
def driver(codex_client: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Mock]:
    out = tmp_path / "sessions"
    monkeypatch.setenv("CODEX_API_KEY", "synthetic")
    monkeypatch.setattr(sys, "argv", ["codex_client.py", str(out), "--model", "test"])
    inspect = subprocess.CompletedProcess([], 0, stdout="sha256:123\n")
    monkeypatch.setattr(subprocess, "run", Mock(return_value=inspect))
    run = Mock(
        return_value={
            "task": "tennis",
            "condition": "stock",
            "events": [],
            "elapsed": 1.0,
            "exit": 0,
        }
    )
    monkeypatch.setattr(codex_client, "SESSIONS", [("tennis", "stock")])
    monkeypatch.setattr(codex_client, "run", run)
    return out, run


def test_private_session_files(codex_client: Any, driver: tuple[Path, Mock]) -> None:
    out, _ = driver
    previous = os.umask(0o022)
    try:
        codex_client.main()
    finally:
        os.umask(previous)
    if os.name == "posix":
        assert out.stat().st_mode & 0o077 == 0
        assert all(path.stat().st_mode & 0o077 == 0 for path in out.iterdir())


def test_resume_rebuilds_missing_summary_without_repeating_a_session(
    codex_client: Any, driver: tuple[Path, Mock]
) -> None:
    out, run = driver
    codex_client.main()
    summary = out / "1-tennis-stock.summary.json"
    expected = json.loads(summary.read_bytes())
    summary.unlink()
    codex_client.main()
    assert json.loads(summary.read_bytes()) == expected
    run.assert_called_once_with("sha256:123", "tennis", "stock", "test", "medium", 300)


def test_concurrent_invocation_cannot_repeat_a_session(
    codex_client: Any, driver: tuple[Path, Mock]
) -> None:
    _, run = driver

    def second_invocation(*_args: Any) -> dict[str, Any]:
        run.side_effect = None
        with pytest.raises(SystemExit, match="in use"):
            codex_client.main()
        return dict(run.return_value)

    run.side_effect = second_invocation
    codex_client.main()
    codex_client.main()
    assert run.call_count == 1


def test_resume_rejects_incomplete_records(codex_client: Any, driver: tuple[Path, Mock]) -> None:
    out, run = driver
    out.mkdir()
    raw = out / "1-tennis-stock.json"
    raw.write_text('{"task":', encoding="utf-8")
    with pytest.raises(SystemExit, match="config.json"):
        codex_client.main()
    assert not (out / "config.json").exists()
    raw.unlink()
    codex_client.main()
    raw.write_text('{"task":', encoding="utf-8")
    with pytest.raises(SystemExit, match=raw.name):
        codex_client.main()
    raw.write_text('{"task":"tennis","condition":"stock"}', encoding="utf-8")
    with pytest.raises(SystemExit, match=raw.name):
        codex_client.main()
    raw.unlink()
    with pytest.raises(SystemExit, match=raw.name):
        codex_client.main()
    assert run.call_count == 1


def _completed(item: dict[str, Any]) -> dict[str, Any]:
    return {"type": "item.completed", "item": item}


def _command(number: int, command: str, exit_code: int, output: str = "") -> dict[str, Any]:
    item = {"id": f"item_{number}", "type": "command_execution", "command": command}
    return _completed({**item, "exit_code": exit_code, "aggregated_output": output})


def test_summary_counts_searches_and_passages_in_a_shell_execution(codex_client: Any) -> None:
    two = 'chatty retrieve "stove" --corpus demo; chatty retrieve "price" --corpus demo'
    empty = '{"corpus":"demo","results":[]}'
    three = '{"corpus":"demo","results":[{"rank":1},{"rank":2},{"rank":3}]}'
    events = [
        _completed(
            {"id": "item_0", "type": "agent_message", "text": "I'll look.", "phase": "commentary"}
        ),
        _command(1, "ls sources", 0),
        _command(2, two, 1, empty + "\n" + three + "\nsh: pdftotext: not found"),
        _completed(
            {"id": "item_3", "type": "agent_message", "text": "None.", "phase": "final_answer"}
        ),
        {"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 2}},
    ]
    session = {"task": "price", "condition": "hint", "elapsed": 3.0, "exit": 0, "events": events}
    summary = codex_client.summarize(session)
    assert summary["first_action"] == "ls sources"
    assert summary["commands"] == [("ls sources", 0), (two, 1)]
    assert (summary["retrieve_calls"], summary["passages_returned"]) == (2, 3)
    assert summary["answer"] == "None."
    assert summary["usage"] == {"input_tokens": 10, "output_tokens": 2}


def test_summary_of_an_interrupted_session_has_no_answer(codex_client: Any) -> None:
    search = {"id": "item_1", "type": "command_execution", "command": "chatty retrieve x"}
    events = [
        _completed(
            {"id": "item_0", "type": "agent_message", "text": "I'll look.", "phase": "commentary"}
        ),
        {"type": "item.started", "item": search},
    ]
    session = {
        "task": "tennis",
        "condition": "hint",
        "elapsed": 300.0,
        "exit": None,
        "events": events,
    }
    summary = codex_client.summarize(session)
    assert (summary["first_action"], summary["answer"], summary["commands"]) == (
        "chatty retrieve x",
        None,
        [],
    )


def test_a_truncated_event_stream_keeps_the_complete_events(codex_client: Any) -> None:
    stdout = '{"type": "thread.started"}\n{"type": "item.comp'
    assert codex_client._events(stdout) == [{"type": "thread.started"}]


def test_unicode_line_separator_in_an_answer_stays_in_its_event(codex_client: Any) -> None:
    event = _completed({"type": "agent_message", "text": "First\u2028second"})
    assert codex_client._events(json.dumps(event, ensure_ascii=False) + "\n") == [event]
