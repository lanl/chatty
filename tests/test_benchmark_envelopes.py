"""Keep diagnostic reporting separate from the registered pilot scoring rules."""

import json
from pathlib import Path

import pytest


def test_rejected_json_objects_count_as_invalid_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from audit_envelopes import actions, claim_lists

    transcript = tmp_path / "transcript.jsonl"
    rows = [
        {"action": []},
        {"feedback": "Invalid action. Return just one JSON object with shell or submit."},
        {"action": ["commentary"]},
        {"feedback": "Invalid action. Return just one JSON object with shell or submit."},
        {"action": ["shell"]},
        {"feedback": "exit 0\\ntext"},
    ]
    transcript.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    assert actions(transcript) == {
        "actions": 3,
        "empty_or_unparsed_actions": 1,
        "invalid_actions": 2,
        "shell_executed": True,
        "receipt_recorded": False,
    }
    claim = {"source": "trial.xml", "quote": "reported value", "locator": {}}
    assert claim_lists({"status": {"claims": [claim]}}) == [claim]
