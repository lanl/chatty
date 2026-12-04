"""Controller tests use a deterministic agent and public invented material."""

import json
import time
from pathlib import Path
from typing import Any

import pytest


def test_pair_order_and_fresh_receipts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from pilot import matrix, run_job, save

    tasks = [
        {"id": "demo", "category": "fact", "request": "What color is the dial?", "split": "pilot"}
    ]
    jobs = matrix(tasks, 19)
    assert jobs == matrix(tasks, 19)
    assert len({j["id"] for j in jobs}) == 6
    for left, right in zip(jobs[::2], jobs[1::2], strict=True):
        assert left["repetition"] == right["repetition"] and left["arm"] != right["arm"]
    spec = {
        "budgets": {
            "seconds": 3,
            "input_tokens": 200,
            "output_tokens": 40,
            "per_call_output": 20,
            "context_length": 50,
            "tool_calls": 3,
        }
    }
    values = [
        '{"done":false,"submit":{ "task" : "demo", "status":"answer","claims":[] }}',
        '{"submit":{"task":"demo","status":"not_found","reason":"Missing","searched":["manual"]}}',
    ]

    def scripted(
        _manifest: Any, _messages: Any, _limit: int, _seconds: float
    ) -> tuple[str, dict[str, int]]:
        return values.pop(0), {"prompt_tokens": 10, "completion_tokens": 5}

    results = run_job(jobs[0], tasks[0], {}, spec, "unused", tmp_path, time.monotonic(), scripted)
    assert results["termination"] == "completed"
    assert results["usage"]["output_tokens"] == 10
    receipts = [json.loads(x.read_bytes()) for x in sorted(tmp_path.glob("receipt-*"))]
    assert [r["sequence"] for r in receipts] == [1, 2]
    assert receipts[0]["answer"] == '{ "task" : "demo", "status":"answer","claims":[] }'
    assert 0 <= receipts[0]["elapsed"] <= receipts[1]["elapsed"]
    with pytest.raises(FileExistsError):
        save(tmp_path / "receipt-0001.json", {})
    assert (tmp_path / "transcript.jsonl").is_file()
