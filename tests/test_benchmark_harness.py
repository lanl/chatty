"""Controller tests use a deterministic agent and public invented material."""

import hashlib
import json
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest


@pytest.mark.parametrize("accepted", [True, False])
def test_worked_example_is_sampled_once_even_on_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, accepted: bool
) -> None:
    import shlex

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import discovery
    from pilot import native_action

    ledger = tmp_path / "practice-attempt.jsonl"
    spec = {
        "series": "test",
        "images": {"suite": "fixture"},
        "budgets": {"per_call_output": 60, "seconds": 10},
    }
    monkeypatch.setattr(discovery, "workspace", lambda *_: nullcontext("empty"))
    output = {"results": [{"handle": "file:gosling-los-alamos-excerpt.pdf#p:26"}]}
    monkeypatch.setattr(discovery, "docker", lambda *_: json.dumps(output).encode())
    calls = []

    def model(*_: Any) -> Any:
        calls.append(json.loads(ledger.read_text().splitlines()[0])["series"])
        command = shlex.join(discovery.PRACTICE) if accepted else "ls"
        return {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "a",
                    "type": "function",
                    "function": {"name": "shell", "arguments": json.dumps({"command": command})},
                }
            ],
        }, {"completion_tokens": 5}

    for _ in range(2):
        if accepted:
            lesson = discovery.practice(spec, "system", model, native_action, ledger)
            assert lesson["messages"][-1]["content"].startswith("exit 0\n")
        else:
            with pytest.raises(ValueError, match="practice"):
                discovery.practice(spec, "system", model, native_action, ledger)
    assert calls == ["test"]
    assert json.loads(ledger.read_text().splitlines()[1])["usage"]["completion_tokens"] == 5


def test_discovery_pair_has_identical_tasks_and_only_worked_sees_practice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from pilot import matrix, run_job

    task = {
        "id": "valve",
        "request": "What does the manual say?",
        "split": "pilot",
        "category": "fact",
    }
    collection = {**task, "id": "collect", "category": "collection"}
    jobs = matrix([task, collection], 47, worked_retrieval=True)
    assert len(jobs) == 6 and {job["task"] for job in jobs} == {"valve"}
    lesson = [{"role": "user", "content": "Unrelated practice exchange"}]
    prompts = {}
    for left, right in zip(jobs[::2], jobs[1::2], strict=True):
        assert left["repetition"] == right["repetition"] and {left["arm"], right["arm"]} == {
            "worked",
            "discovery",
        }
    for job in jobs[:2]:
        path = tmp_path / job["id"]
        path.mkdir()

        def model(
            _spec: Any, messages: list[dict[str, Any]], *_: Any, arm: str = job["arm"]
        ) -> Any:
            prompts[arm] = list(messages)
            raise ConnectionError("Stop after inspecting the evaluation prompt")

        run_job(
            job,
            task,
            {},
            {
                "answer_protocol": 2,
                "budgets": {
                    "seconds": 10,
                    "input_tokens": 100,
                    "output_tokens": 10,
                    "per_call_output": 10,
                    "context_length": 50,
                    "tool_calls": 1,
                },
            },
            "unused",
            path,
            time.monotonic(),
            model,
            lesson=lesson if job["arm"] == "worked" else None,
        )
    assert prompts["worked"][1:-1] == lesson and not prompts["discovery"][1:-1]
    request = prompts["discovery"][-1]
    assert request == prompts["worked"][-1] and "chatty retrieve" not in request["content"]


def test_cli_observation_keeps_failed_calls_and_excludes_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import discovery

    observed: dict[str, Any] = {
        "agents_md_read": True,
        "skill_file_read": False,
        "calls": [
            {"clock": 11.0, "tool": "chatty", "args": ["retrieve", "miss"], "exit": 4},
            {"clock": 12.0, "tool": "chatty", "args": ["skill"], "exit": 0},
            {"clock": 13.0, "tool": "chatty", "args": ["retrieve", "--help"], "exit": 0},
        ],
    }
    monkeypatch.setattr(discovery, "docker", lambda *_: json.dumps(observed).encode())
    row = discovery.observe_job("unused", 10.0)
    assert row["first_cli_seconds"] == 2.0 and row["skill_read"] and row["agents_md_read"]
    assert not row["retrieved"]
    observed["calls"].append(
        {"clock": 14.0, "tool": "chatty", "args": ["retrieve", "--", "--help"], "exit": 0}
    )
    assert discovery.observe_job("unused", 10.0)["retrieved"]


def test_missing_telemetry_preserves_evaluation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import discovery

    def lost(*_: Any) -> Any:
        raise FileNotFoundError("CLI trace unavailable")

    monkeypatch.setattr(discovery, "docker", lost)
    result = {"termination": "completed", "usage": {"tool_calls": 2}}
    discovery.record_observation(result, "unused", 0)
    assert result == {
        "termination": "completed",
        "usage": {"tool_calls": 2},
        "discovery": None,
        "observation_error": "CLI trace unavailable",
    }
    monkeypatch.setattr(
        discovery,
        "docker",
        lambda *_: b'{"calls":[null],"agents_md_read":false,"skill_file_read":false}',
    )
    discovery.record_observation(result, "unused", 0)
    assert result["discovery"] is None and result["termination"] == "completed"
    assert "Invalid CLI telemetry" in result["observation_error"]


def test_replay_summary_recovers_from_ledger_and_rejects_a_stale_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from pilot import registered_lesson

    summary = tmp_path / "lesson.json"
    attempt = tmp_path / "practice-attempt.jsonl"
    summary.write_bytes(b"")
    example = {"messages": [{"role": "user", "content": "practice"}]}
    attempt.write_text(json.dumps({"lesson": example}) + "\n")
    messages, digest = registered_lesson(tmp_path, {})
    assert (
        messages == example["messages"]
        and hashlib.sha256(summary.read_bytes()).hexdigest() == digest
    )
    attempt.write_text(json.dumps({"error": "interrupted"}) + "\n")
    with pytest.raises(ValueError, match="unsuccessful"):
        registered_lesson(tmp_path, {})


@pytest.mark.parametrize(
    "transport,series_name",
    [("json-text", "2026-12-04-local-pilot"), ("native-functions", "2026-12-04-native-tools")],
)
def test_registration_freezes_the_worked_example_seen_by_both_arms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, transport: str, series_name: str
) -> None:
    root = Path(__file__).resolve().parents[1] / "benchmarks"
    monkeypatch.syspath_prepend(str(root))
    from answer_protocol import envelope_status
    from pilot import NATIVE_SYSTEM, NATIVE_TOOLS, SYSTEM, canonical, freeze, run_job

    series = root / "series" / series_name
    spec = json.loads((series / "spec.json").read_bytes())
    frozen = json.loads((series / "run" / "manifest.json").read_bytes())
    for filename in ("sqlite/litkit.sqlite3", "indices/chunks.faiss", "indices/papers.faiss"):
        path = tmp_path / filename
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"fixture")
    handles = tmp_path / "handles.json"
    handles.write_text("{}")
    task = {"id": "dial", "request": "Read the dial.", "split": "pilot", "category": "fact"}

    def register(**fields: Any) -> dict[str, Any]:
        return freeze({**spec, **fields}, [task], {}, tmp_path, handles)

    assert register(answer_protocol=1)["prompt_sha256"] == frozen["prompt_sha256"]
    with pytest.raises(ValueError, match="answer_protocol"):
        register(answer_protocol=True)
    manifest = register()
    assert manifest["measurement_policy"] == 2
    assert register(measurement_policy=1)["measurement_policy"] == 1
    with pytest.raises(ValueError, match="measurement_policy"):
        register(measurement_policy=True)
    assert manifest["answer_protocol"] == 2 and manifest["prompt_sha256"] != frozen["prompt_sha256"]
    for name in ("score.py", "answer_protocol.py"):
        assert (
            manifest["script_sha256"][name]
            == hashlib.sha256((root / name).read_bytes()).hexdigest()
        )

    def offline_model(*_args: Any) -> Any:
        raise ConnectionError("No provider is used for prompt inspection")

    for arm in ("raw", "suite"):
        out = tmp_path / arm
        out.mkdir()
        result = run_job(
            {"id": "dial-" + arm, "arm": arm},
            task,
            {},
            manifest,
            "unused",
            out,
            time.monotonic(),
            offline_model,
        )
        assert result["termination"] == "provider_error"
        messages = json.loads((out / "transcript.jsonl").read_bytes().splitlines()[0])["messages"]
        instructions = messages[1]["content"].split("\n", 3)[3]
        example = json.loads(
            next(line for line in instructions.splitlines() if line.startswith("{"))
        )
        assert envelope_status(example, example["task"]) == "valid"
        assert example["task"] != task["id"] and example["claims"][0]["source"] == "handbook"
        material = (
            canonical([NATIVE_SYSTEM, instructions, NATIVE_TOOLS])
            if transport == "native-functions"
            else (SYSTEM + instructions).encode()
        )
        assert manifest["prompt_sha256"] == hashlib.sha256(material).hexdigest()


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


def test_native_function_results_reach_model_and_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from pilot import run_job

    task = {"id": "dial", "request": "Read the label", "category": "fact"}
    job = {"id": "dial-raw-1", "arm": "raw"}
    spec = {
        "tool_protocol": "native-functions",
        "budgets": {
            "seconds": 10,
            "input_tokens": 256,
            "output_tokens": 100,
            "per_call_output": 20,
            "context_length": 32,
            "tool_calls": 2,
        },
    }
    raw = '{ "task":"dial","status":"not_found","reason":"No label","searched":["manual"] }'

    def model(
        _spec: Any, messages: Any, _limit: int, _timeout: float
    ) -> tuple[dict[str, Any], dict[str, int]]:
        if len(messages) == 2:
            name, args = "shell", '{"command":"cat manual"}'
        else:
            assert messages[-1] == {
                "role": "tool",
                "tool_call_id": "id-shell",
                "content": "exit 0\nUnlabelled",
            }
            name, args = "submit", json.dumps({"answer": raw, "done": True})
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "id-" + name,
                    "type": "function",
                    "function": {"name": name, "arguments": args},
                }
            ],
        }, {"prompt_tokens": 10, "completion_tokens": 5}

    monkeypatch.setattr("pilot.shell", lambda *_: "exit 0\nUnlabelled")
    assert (
        run_job(job, task, {}, spec, "unused", tmp_path, time.monotonic(), model)["termination"]
        == "completed"
    )
    assert json.loads((tmp_path / "receipt-0001.json").read_bytes())["answer"] == raw
