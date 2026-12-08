"""Exercise the paired evidence interfaces without contacting a model or the network."""

import json
import time
from pathlib import Path
from typing import Any

import pytest


@pytest.mark.parametrize(
    "arm,tool,field", [("shell", "shell", "command"), ("search", "retrieve", "query")]
)
def test_assigned_evidence_then_plain_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arm: str, tool: str, field: str
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import direct_search
    from pilot import NATIVE_TOOLS, save

    calls: list[tuple[str, str]] = []
    value = "--help"

    def invoke(
        _container: str, name: str, argument: str, _seconds: float, _handles: Any
    ) -> dict[str, Any]:
        calls.append((name, argument))
        return {
            "feedback": "public evidence",
            "tool_success": True,
            "passages": int(arm == "search"),
        }

    monkeypatch.setattr(direct_search, "evidence_call", invoke)
    choices = []
    receipt = '{"task":"paper","status":"not_found","reason":"unclear","searched":["paper"]}'

    def model(_manifest: Any, options: Any, _seconds: float) -> dict[str, Any]:
        choices.append(options["tool_choice"])
        assert [r["function"]["name"] for r in options["tools"]] == [tool]
        name = tool if len(choices) == 2 else "wrong_tool"
        message: dict[str, Any] = (
            {"content": receipt}
            if len(choices) == 3
            else {
                "tool_calls": [
                    {
                        "id": str(len(choices)),
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps({field: value})},
                    }
                ]
            }
        )
        if len(choices) == 3:
            assert options["messages"][-2]["content"] == "public evidence"
        return {
            "choices": [{"message": message, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "completion_tokens_details": {"reasoning_tokens": 2},
            },
        }

    manifest = {
        "budgets": {
            "seconds": 200,
            "context_length": 8192,
            "per_call_output": 30,
            "input_tokens": 65536,
            "output_tokens": 200,
            "tool_calls": 2,
        }
    }
    record = direct_search.run_job(
        {"id": "paired", "arm": arm},
        {"id": "paper", "request": "What did it report?"},
        {},
        manifest,
        "offline",
        tmp_path,
        time.monotonic(),
        {},
        NATIVE_TOOLS[0],
        model,
        save,
    )
    assert choices == ["required", "required", "none"] and calls == [(tool, value)]
    assert (
        record["termination"] == "completed"
        and json.loads((tmp_path / "receipt-0001.json").read_text())["answer"] == receipt
    )
    assert record["usage"] == direct_search.recover_usage(tmp_path)
    assert record["usage"]["successful_calls"] == 1 and record["usage"]["evidence_calls"] == 1
    assert record["usage"]["rejected_actions"] == 1 and record["usage"]["tool_errors"] == 0
    assert record["usage"]["reasoning_tokens"] == 6 and record["usage"]["tool_calls"] == 2


def test_direct_query_passes_literal_argument_and_returns_catalog_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import direct_search

    def invoke(*args: str, timeout: float) -> bytes:
        assert args[-2:] == ("--", "--help") and timeout == 12
        return json.dumps(
            {
                "results": [
                    {
                        "evidence_handle": "x",
                        "paper_title": "A",
                        "section": "M",
                        "page": None,
                        "text": "original",
                    }
                ]
            }
        ).encode()

    monkeypatch.setattr(direct_search, "docker", invoke)
    result = direct_search.retrieve("offline", "--help", 12, {"x": {"source": "public-source"}})
    assert result["passages"] == [
        {
            "source": "public-source",
            "evidence_handle": "x",
            "title": "A",
            "section": "M",
            "page": None,
            "text": "original",
        }
    ]


def test_provider_requires_registered_loaded_instance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import direct_search

    config = {"context_length": 8192, "parallel": 4}
    manifest = {
        "model": "test",
        "model_variant": "test@q4",
        "load_config": config,
        "budgets": {"context_length": 8192},
    }
    model = {
        "key": "test",
        "selected_variant": "test@q4",
        "loaded_instances": [{"id": "test", "config": config}],
    }
    assert direct_search.verify_provider(manifest, {"models": [model]})["config"] == config
    with pytest.raises(ValueError, match="configuration"):
        direct_search.verify_provider(manifest, {"models": [{**model, "loaded_instances": []}]})
    with pytest.raises(ValueError, match="context"):
        direct_search.verify_provider(
            {**manifest, "budgets": {"context_length": 4096}}, {"models": [model]}
        )


@pytest.mark.parametrize("partial", ["", '{"task":'])
def test_reserved_answer_after_a_truncated_research_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, partial: str
) -> None:
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import direct_search
    from pilot import NATIVE_TOOLS, save

    choices: list[str] = []
    now = 0.0

    def clock() -> float:
        nonlocal now
        result = now
        now += 0.001
        return result

    monkeypatch.setattr(direct_search, "time", SimpleNamespace(monotonic=clock))
    monkeypatch.setattr(
        direct_search, "evidence_call", lambda *_: {"feedback": "a passage", "tool_success": True}
    )
    answer = '{"task":"toy","status":"not_found","reason":"r","searched":["q"]}'

    def model(_spec: Any, options: Any, _seconds: float) -> dict[str, Any]:
        nonlocal now
        choices.append(options["tool_choice"])
        finish = "stop"
        msg: dict[str, Any] = {"content": answer}
        if len(choices) == 1:
            msg = {
                "tool_calls": [
                    {
                        "type": "function",
                        "id": "1",
                        "function": {"name": "retrieve", "arguments": '{"query":"q"}'},
                    }
                ]
            }
        elif len(choices) == 2:
            msg = {"content": partial}
            finish = "length"
        else:
            now = 239.9999
        return {
            "choices": [{"message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": 8, "completion_tokens": 5},
        }

    spec = {
        "budgets": {
            "seconds": 240,
            "input_tokens": 65536,
            "output_tokens": 200,
            "context_length": 8192,
            "per_call_output": 30,
            "tool_calls": 12,
        }
    }
    record = direct_search.run_job(
        {"id": "t", "arm": "search"},
        {"id": "toy", "request": "q"},
        {},
        spec,
        "unused",
        tmp_path,
        0,
        {},
        NATIVE_TOOLS[0],
        model,
        save,
    )
    receipts = [json.loads(p.read_text()) for p in sorted(tmp_path.glob("receipt-*.json"))]
    assert choices == ["required", "auto", "none"] and record["termination"] == "completed"
    assert [r["answer"] for r in receipts] == ([partial, answer] if partial else [answer])
    assert (
        receipts[-1]["elapsed"] == 239.9999
        and receipts[-1]["elapsed"] <= spec["budgets"]["seconds"]
    )
    assert (
        direct_search.recover_usage(tmp_path) == record["usage"]
        and record["usage"]["length_stops"] == 1
    )


def test_window_retains_bounded_latest_evidence_and_complete_older_exchanges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import direct_search

    base = [{"role": "system", "content": "system"}, {"role": "user", "content": "task"}]
    turns: list[list[dict[str, Any]]] = [
        [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": str(i),
                        "type": "function",
                        "function": {"name": "shell", "arguments": '{"command":"ls"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": str(i), "content": str(i) * 2000},
        ]
        for i in range(5)
    ]
    original = json.dumps(turns)
    messages, desc = direct_search.fit_window(base, turns, 4, True, direct_search.SEARCH, 5120)
    assert messages[:2] == base and messages[-1]["content"] == direct_search.FINAL
    assert turns[4][-1] in messages and desc["omitted_turns"] and desc["input_upper_bound"] <= 5120
    turns[4][-1]["content"] = "🦉" * 3000
    messages, desc = direct_search.fit_window(base, turns, 4, False, direct_search.SEARCH, 5120)
    n = desc["excerpt"]["retained_characters"]
    assert (
        0 < n < 3000
        and messages[-1]["content"].startswith("🦉" * n)
        and messages[-1]["role"] == "tool"
        and desc["input_upper_bound"] <= 5120
    )
    assert (
        json.dumps(turns[:4]) == json.dumps(json.loads(original)[:4])
        and len(turns[4][-1]["content"]) == 3000
    )


def test_atomic_receipts_are_complete_and_never_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from pilot import save

    path = tmp_path / "result.json"
    with pytest.raises(TypeError):
        save(path, object())
    assert not path.exists()
    save(path, {"round": 1})
    with pytest.raises(FileExistsError):
        save(path, {"round": 2})
    assert json.loads(path.read_text()) == {"round": 1}


@pytest.mark.parametrize("paraphrase", [False, True])
def test_requested_table_cell_requires_submitted_locator_in_both_grading_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, paraphrase: bool
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from score import score_claim

    original = tmp_path / "fixture.xml"
    original.write_text(
        "<article><body><sec><title>Sizes</title><table-wrap><label>Table 1</label><table><tr><th>Row</th><th>Length</th></tr><tr><td>A</td><td>17</td></tr><tr><td>B</td><td>23</td></tr></table></table-wrap></sec></body></article>"
    )
    a = {"label": "Table 1", "row": "A", "column": "Length"}
    b = {**a, "row": "B"}
    loc = {"xml_section": ["Sizes"], "table": a}
    source = {"paper": {"path": str(original)}}
    handles = {
        "fixture": {"source": "paper", "locators": [loc, {**loc, "table": b}], "text": "A 17 B 23"}
    }
    key = {
        "claims": [{"source": "paper", "locator": loc, "quote": "17", "answer": "Length A is 17."}]
    }
    claim = {
        "source": "paper",
        "locator": {"handle": "fixture"},
        "quote": "17",
        "statement": "A has length 17." if paraphrase else "Length A is 17.",
    }
    decisions = {
        "row": {
            "verdict": "supported",
            "reason": "The cited original supports the paraphrase.",
            "key_index": 0,
        }
    }
    assert score_claim(claim, key, source, handles, decisions, "row")["verdict"] == "supported"
    strict = {**key, "require_table_cell": True}
    assert score_claim(claim, strict, source, handles, decisions, "row")["verdict"] == "incomplete"
    for explicit in (loc, {"handle": "fixture", "table": a}):
        assert (
            score_claim({**claim, "locator": explicit}, strict, source, handles, decisions, "row")[
                "verdict"
            ]
            == "supported"
        )


def test_large_query_and_feedback_keep_the_real_passage_and_tool_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import direct_search

    base = [{"role": "system", "content": "system"}, {"role": "user", "content": "question"}]
    query = "instrument calibration " * 250
    text = "The cited observation. " * 600
    call: dict[str, Any] = {
        "id": "same-id",
        "type": "function",
        "function": {"name": "retrieve", "arguments": json.dumps({"query": query})},
    }
    feedback = json.dumps(
        {"passages": [{"source": "study", "evidence_handle": "handle", "text": text}]}
    )
    turn: list[dict[str, Any]] = [
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "same-id", "content": feedback},
    ]
    request, window = direct_search.fit_window(base, [turn], 0, True, direct_search.SEARCH, 5100)
    msg, obs = request[2:4]
    assert msg["tool_calls"][0]["id"] == obs["tool_call_id"] == "same-id" and obs["role"] == "tool"
    assert (
        "argument truncated" in json.loads(msg["tool_calls"][0]["function"]["arguments"])["query"]
    )
    hit = json.loads(obs["content"])["passages"][0]
    assert (
        hit["source"] == "study"
        and hit["evidence_handle"] == "handle"
        and hit["text"].startswith("The cited observation.")
    )
    assert window["input_upper_bound"] <= 5100 and window["excerpt"]["feedback_truncated"]
    assert json.loads(call["function"]["arguments"])["query"] == query


def test_exploratory_fence_diagnostic_accepts_only_one_complete_object(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from audit_fences import fenced_object

    fence = "```"
    payload = ' { "task" : "toy" }\r\n'
    assert fenced_object(fence + "JSON\r\n" + payload + fence + "\r\n") == payload
    assert fenced_object(fence + "\n{}\n" + fence) == "{}\n"
    for interior in (
        "[]",
        "{}{}",
        '{"x":1,"x":2}',
        '{"x":NaN}',
        "before {}",
        fence + "\n{}\n" + fence,
    ):
        assert fenced_object(fence + "json\n" + interior + "\n" + fence) is None
    assert fenced_object("explanation\n" + fence + "json\n{}\n" + fence) is None
    assert fenced_object(fence + "json\n{}\n" + fence + "\nafter") is None
