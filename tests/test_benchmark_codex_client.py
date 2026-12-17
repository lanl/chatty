"""The #211 driver reads commands, exits and the final answer from Codex events."""

import sys
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def codex_client(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import codex_client

    yield codex_client
    sys.modules.pop("codex_client", None)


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
