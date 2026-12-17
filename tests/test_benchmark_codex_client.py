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


def test_summary_keeps_every_command_and_the_last_answer(codex_client: Any) -> None:
    search = 'chatty retrieve "tennis courts" --corpus demo --mode exact --json'
    events = [
        {"type": "thread.started"},
        _completed({"type": "reasoning", "text": "plan"}),
        _completed({"type": "agent_message", "text": "I'll look.", "phase": "commentary"}),
        _completed({"type": "command_execution", "command": "ls sources", "exit_code": 0}),
        _completed({"type": "command_execution", "command": search, "exit_code": 7}),
        _completed({"type": "agent_message", "text": "Five.", "phase": "final_answer"}),
        {"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 2}},
    ]
    session = {"task": "tennis", "condition": "hint", "elapsed": 3.0, "exit": 0, "events": events}
    summary = codex_client.summarize(session)
    assert summary["first_action"] == "ls sources"
    assert summary["commands"] == [("ls sources", 0), (search, 7)]
    assert summary["chatty_calls"] == 1
    assert summary["answer"] == "Five."
    assert summary["usage"] == {"input_tokens": 10, "output_tokens": 2}


def test_summary_records_an_immediate_answer_and_a_failed_session(codex_client: Any) -> None:
    answered = {"task": "price", "condition": "stock", "elapsed": 1.0, "exit": 0}
    answered["events"] = [
        _completed({"type": "agent_message", "text": "No price.", "phase": "final_answer"})
    ]
    assert codex_client.summarize(answered)["first_action"] == "answer"
    failed = {"task": "price", "condition": "stock", "elapsed": 300.0, "exit": None, "events": []}
    summary = codex_client.summarize(failed)
    assert (summary["first_action"], summary["answer"], summary["commands"]) == (None, None, [])
