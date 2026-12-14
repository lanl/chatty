"""Exercise the local first-command diagnostic without using a model."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from chatty.cli import app


def test_first_command_classification_and_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    monkeypatch.chdir(tmp_path)
    import shell_discovery_check as study

    assert CliRunner().invoke(app, ["corpus", "create", "demo", "--example"]).exit_code == 0
    command = 'chatty retrieve "Black Beauties" --corpus demo --mode exact --limit 1 --max-chars 1400 --json'
    assert study.dispatch(command, "antiquated stoves") == "evidence"
    assert study.dispatch(command, "five tennis courts") == "no_evidence"
    with patch("shell_discovery_check.subprocess.run") as child:
        assert study.dispatch("ls sources/", "") == "other"
        for flag in (" --limit 1", " --max-chars 1400", " --limit 1 --max-chars 1400"):
            assert study.dispatch(command.replace(flag, ""), "") == "outside_template"
        for suffix in (" --queries /tmp/data", " && echo extra", " --corpus other", " --limit 1"):
            assert study.dispatch(command + suffix, "") == "outside_template"
        child.assert_not_called()

    output = tmp_path / "choices.jsonl"
    with patch.object(study, "first_command", side_effect=ValueError):
        study.run("local", output)
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert [row["hint"] for row in rows] == [False, True] * 2 + [True, False] * 2
    assert all(row["result"] == "ValueError" for row in rows)
    with pytest.raises(FileExistsError):
        study.run("local", output)
