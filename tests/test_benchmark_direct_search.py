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
            "context_length": 40,
            "per_call_output": 30,
            "input_tokens": 400,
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
