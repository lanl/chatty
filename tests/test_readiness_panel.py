"""Deterministic checks for the expanded readiness protocol, with no live model."""

import asyncio
import json
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest


@pytest.fixture(autouse=True)
def benchmark_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))


def test_panel_is_paired_and_has_no_held_out_tasks() -> None:
    from readiness_panel import ARMS, plan

    rows = [row for model in ("gemma", "gpt", "muse") for row in plan(model, "Build")]
    assert len({r["id"] for r in rows}) == len(rows) == 204
    assert Counter(r["study"] for r in rows) == {"answer": 180, "citation": 12, "build": 12}
    for model in ("gemma", "gpt", "muse"):
        tasks = plan(model, "Build")
        assert tasks == [row for row in rows if row["model"] == model]
        for start in range(0, 60, 5):
            block = tasks[start : start + 5]
            assert {item["arm"] for item in block} == set(ARMS)
            assert len({(item["question"], item["rep"]) for item in block}) == 1
        assert Counter(item["arm"] for item in tasks[-4:]) == {"shell": 2, "mcp": 2}
        assert {r["task"] for r in tasks[:60]} == {
            "rowan-mount",
            "dry-efficiency",
            "recorder-cable",
            "splash-shield",
            "bench-and-recorder",
            "battery-rating",
        }


def test_hint_is_confined_to_one_shell_description(tmp_path: Path) -> None:
    import laptop_choice
    import readiness_panel as panel

    prompts = []
    for arm in ("shell", "hint", "shell"):
        record = {
            "arm": arm,
            "question": "Q",
            "model": "gemma",
            "start_monotonic": time.monotonic(),
        }
        with patch.object(laptop_choice, "research") as research:
            asyncio.run(
                laptop_choice.bounded_job(
                    record, "unused", tmp_path, {}, shell_hint=panel.HINT if arm == "hint" else ""
                )
            )
        prompts.append(research.call_args.args[2:4])
    assert prompts[0] == prompts[2]
    assert prompts[0][0] == prompts[1][0]
    base = prompts[0][1][0]["function"]
    assert prompts[1][1][0]["function"] == {**base, "description": base["description"] + panel.HINT}


@pytest.mark.parametrize("extractive", [False, True])
def test_ask_uses_the_frozen_image_and_requested_mode(tmp_path: Path, extractive: bool) -> None:
    import released_installer_ask as ask
    from readiness_panel import run_reading

    job: dict[str, Any] = {
        "study": "answer",
        "model": "gemma",
        "question": "Q",
        "arm": "extractive" if extractive else "ask",
        "start_monotonic": time.monotonic(),
    }
    with (
        patch.object(ask, "observe", return_value=nullcontext((1, "local"))),
        patch("released_installer_ask.subprocess.run") as run,
    ):
        run.return_value.stdout = b'{"answer":"A","citations":[],"verification":{}}'
        run.return_value.stderr = b""
        run.return_value.returncode = 0
        run_reading(job, tmp_path, tmp_path, tmp_path, "image", {})
    cmd = run.call_args.args[0]
    assert cmd[cmd.index("image") :] == ["image", "chatty", "ask", "Q", "--json"] + (
        ["--extractive"] if extractive else []
    )
    assert job["answer"]["answer"] == "A"


def test_extracts_only_observed_excerpts_and_delivered_cells() -> None:
    from readiness_panel import answer_case

    job = {"study": "answer", "question": "Q", "arm": "extractive"}
    ref = {"requirements": [], "absence_sources": ["manual"]}

    def request(text: str) -> dict[str, Any]:
        body = {"sources": [{"title": "manual", "excerpts": [{"text": text}]}]}
        return {"request": {"messages": [{"content": json.dumps(body)}]}}

    events = [request("ignored"), {"http": 400}, request("visible"), {"http": 200}]
    result: dict[str, Any] = {"answer": {"citations": []}}
    case = answer_case(job, result, events, ref)
    assert case
    assert case["evidence_for_abstention"] == ['["manual", [{"text": "visible"}]]']
    result["answer"]["citations"] = [
        {
            "handle": "trial.xml",
            "quote": "93.6",
            "table_row": "Dry rim",
            "table_column": "Efficiency (%)",
        }
    ]
    case = answer_case(job, result, events, ref)
    assert case and not case["evidence_for_abstention"]
    assert case["claims"][0]["statement"] == "Dry rim / Efficiency (%) — 93.6"
    assert case["claims"][0]["citation"] == {"document": "trial"}


def test_cli_deadline_counts_even_without_a_provider_timeout() -> None:
    from laptop_answer_report import summarize_arm

    rows = [{"result": {"status": "timeout"}, "events": [], "key": None}]
    summary, verified = summarize_arm("ask", rows, {}, {})
    assert verified == [False]
    assert summary["counts"]["jobs_with_timeout"] == 1


@pytest.mark.parametrize("selection", [0, 1])
def test_verify_preserves_either_choice_for_grading_without_a_hint(
    tmp_path: Path, selection: int
) -> None:
    from laptop_choice import bounded_job
    from readiness_panel import QUOTES, VERIFY_HANDLE, plan

    record = next(job for job in plan("gemma", "Build") if job["task"] == "verify")
    record["start_monotonic"] = time.monotonic()
    claim = {"statement": QUOTES[selection], "source": VERIFY_HANDLE, "quote": QUOTES[selection]}
    messages: list[dict[str, Any]] = []
    for i, quote in enumerate(QUOTES):
        command = f'chatty verify {VERIFY_HANDLE} --quote "{quote}" --corpus pilot'
        fn = {"name": "shell", "arguments": json.dumps({"command": command})}
        messages.append({"tool_calls": [{"id": str(i), "function": fn}]})
    messages.append({"content": json.dumps({"claims": [claim]})})
    replies = [
        httpx.Response(
            200, request=httpx.Request("POST", "http://test"), json={"choices": [{"message": m}]}
        )
        for m in messages
    ]
    verdicts = [f"exit 0\nsupported  {VERIFY_HANDLE}", f"exit 7\nunsupported  {VERIFY_HANDLE}"]
    with (
        patch("laptop_choice.shell", side_effect=verdicts),
        patch("laptop_choice.Provider.post", side_effect=replies) as post,
    ):
        asyncio.run(bounded_job(record, "unused", tmp_path, {}))
    assert post.call_count == 3
    assert record["answer"] == {"claims": [claim]}
