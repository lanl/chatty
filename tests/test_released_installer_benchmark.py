"""Keep user-visible failures and actual model evidence in the installer benchmark."""

import json
import subprocess
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import pytest

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"


def test_cli_abstention_survives_nonzero_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(BENCH))
    import released_installer_ask as driver

    answer = {
        "answer": "Insufficient evidence in the retrieved passages.",
        "citations": [],
        "verification": {"code": "insufficient_evidence"},
    }
    call = Mock(return_value=subprocess.CompletedProcess([], 7, json.dumps(answer).encode(), b""))
    monkeypatch.setattr(driver, "observe", lambda *_: nullcontext((1234, "test")))
    monkeypatch.setattr(subprocess, "run", call)
    job = {"model": "gemma", "question": "Test?", "start_monotonic": time.monotonic()}
    driver.run_ask(job, tmp_path, tmp_path, tmp_path, "image", 150)
    assert job["answer"] == answer
    assert job["exit"] == 7
    assert isinstance(job["receipt_seconds"], float) and job["receipt_seconds"] >= 0
    assert json.loads((tmp_path / "stdout").read_bytes()) == answer


def test_abstention_packet_only_contains_sources_delivered_to_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(BENCH))
    from released_installer_report import ask_case

    def request(text: str) -> dict[str, object]:
        content = json.dumps({"sources": [{"title": "Document", "text": text}]})
        return {"request": {"messages": [{"role": "user", "content": content}]}}

    case = ask_case(
        {"question": "Test?"},
        {"citations": []},
        [request("unseen"), {"http": 502}, request("seen"), {"http": 200}],
        {"requirements": [], "absence_sources": ["document"]},
    )
    assert case["evidence_for_abstention"] == ["Document\nseen"]
