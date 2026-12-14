"""Regression cases for the voluntary research and evidence-only final protocol."""

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest


@pytest.fixture(autouse=True)
def benchmark_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))


def retrieve_call(ident: str, query: str) -> dict[str, Any]:
    return {
        "id": ident,
        "function": {"name": "retrieve", "arguments": json.dumps({"query": query})},
    }


def test_serial_search_budget_then_provenance_preserving_final(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import laptop_choice as worker
    from laptop_choice_evidence import request_evidence
    from laptop_grading import packet
    from laptop_study import SPEC, Provider, request_input_bound

    searches: list[str] = []
    requests: list[dict[str, Any]] = []
    calls = [retrieve_call(str(i), f"q{i}") for i in range(7)]
    first_quote = "The filter aperture is 80 µm."
    second_quote = "The indicator turns blue."

    async def search(_session: Any, q: str, seconds: float) -> tuple[str, int, bool]:
        assert 0 < seconds <= 105
        searches.append(q)
        i = int(q[1:])
        text = [first_quote, second_quote, "Other section.", "Appendix.", "Scale."][i]
        hit = {"source": f"log{i}.md", "handle": f"H{i}", "text": text + " λ" * 1100}
        return json.dumps({"passages": [hit]}, ensure_ascii=False), 1, True

    async def post(_provider: Provider, payload: dict[str, Any], **limits: int) -> httpx.Response:
        requests.append(payload)
        assert payload["reasoning_effort"] == "low"
        if len(requests) == 1:
            assert payload["tool_choice"] == "auto" and limits == {
                "reserve_seconds": 45,
                "reserve_output": 2048,
            }
            message: dict[str, Any] = {"tool_calls": calls}
        else:
            assert len(requests) == 2
            assert limits == {"reserve_seconds": 0, "reserve_output": 0}
            assert not {"tools", "tool_choice", "parallel_tool_calls"} & payload.keys()
            assert all(m["role"] in {"user", "system"} for m in payload["messages"])
            assert payload["response_format"]["json_schema"]["strict"]
            assert (
                request_input_bound(payload) <= SPEC["context"] - SPEC["choice"]["per_call_output"]
            )
            evidence = request_evidence(payload)
            assert [e["id"] for e in evidence] == [f"action_{i + 1}" for i in range(5)]
            assert [json.loads(e["arguments"])["query"] for e in evidence] == searches
            assert all(
                0 < len(json.loads(e["output"])["passages"][0]["text"]) < 2200 for e in evidence
            )
            message = {
                "content": json.dumps(
                    {
                        "claims": [
                            {"statement": first_quote, "source": "H0", "quote": first_quote},
                            {"statement": second_quote, "source": "log1.md", "quote": second_quote},
                        ]
                    }
                )
            }
        return httpx.Response(
            200,
            request=httpx.Request("POST", "http://test"),
            json={"choices": [{"message": message}]},
        )

    monkeypatch.setitem(SPEC["models"], "test", "meta/muse-glimmer")
    monkeypatch.setattr(Provider, "post", post)
    monkeypatch.setattr(worker, "mcp_search", search)
    provider = Provider("choice", "test", tmp_path / "log")
    record: dict[str, Any] = {
        "actions": [],
        "first_choice": None,
        "start_monotonic": time.monotonic(),
    }
    asyncio.run(
        worker.research(
            record,
            provider,
            [{"role": "user", "content": "Which aperture and indicator?"}],
            [],
            object(),
            "unused",
            {},
        )
    )
    assert searches == [f"q{i}" for i in range(5)]
    assert record["final_reason"] == "action_limit" and record["terminal_reason"] == "answer"
    assert [a["provider_id"] for a in record["actions"]] == [str(i) for i in range(5)]
    assert [a["shown_handles"] for a in record["actions"]] == [[f"H{i}"] for i in range(5)]
    log = [json.loads(line) for line in (tmp_path / "log").read_text().splitlines()]
    assert [event["skipped_calls"] for event in log if "skipped_calls" in event] == [calls[5:]]

    # Only the accepted final includes this batch's output. The grader sees exactly that window.
    job = {"study": "choice", "question": "Is the material specified?"}
    ref = {"absence_sources": ["log0"], "requirements": []}
    result: dict[str, Any] = {"answer": {"claims": []}}
    events: list[dict[str, Any]] = [{"request": requests[-1]}, {"http": 400}]
    denied = packet(job, result, events, ref)
    assert denied and not denied["evidence_for_abstention"]
    accepted = packet(job, result, [*events, {"request": requests[-1]}, {"http": 200}], ref)
    assert accepted and accepted["evidence_for_abstention"] == [
        e["arguments"] + "\n" + e["output"] for e in request_evidence(requests[-1])
    ]


@pytest.mark.parametrize("grounded", [True, False])
def test_repair_a_malformed_final_after_genuine_followup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, grounded: bool
) -> None:
    import laptop_choice as worker
    from laptop_choice_evidence import request_evidence
    from laptop_study import Provider

    seen: list[str] = []
    bodies: list[dict[str, Any]] = []

    async def search(_session: Any, q: str, _seconds: float) -> tuple[str, int, bool]:
        seen.append(q)
        return (
            json.dumps(
                {"passages": [{"handle": q, "source": q + ".txt", "text": "Reported by " + q}]}
            ),
            1,
            True,
        )

    tool_text = '{"tool_calls":[{"function":{"name":"shell","arguments":"malformed"}}]}'

    async def post(_provider: Provider, payload: dict[str, Any], **_limits: int) -> httpx.Response:
        assert "reasoning_effort" not in payload
        if len(bodies) < 2:
            assert "response_format" not in payload and payload["tool_choice"] == "auto"
            if bodies:
                assert [e["tool"] for e in request_evidence(payload)] == ["retrieve"]
            q = ["left", "right"][len(bodies)]
            msg: dict[str, Any] = {"tool_calls": [retrieve_call("same-id", q)]}
        elif len(bodies) == 2:
            msg = {"content": tool_text}
        else:
            assert len(bodies) == 3
            assert "tools" not in payload and tool_text not in str(payload)
            msg = {
                "content": json.dumps(
                    {
                        "claims": [
                            {
                                "statement": "Left finding",
                                "source": "left.txt",
                                "quote": "Reported by left",
                            },
                            {
                                "statement": "Right finding",
                                "source": "right.txt" if grounded else "left.txt",
                                "quote": "Reported by right",
                            },
                        ]
                    }
                )
            }
        bodies.append(payload)
        return httpx.Response(
            200, request=httpx.Request("POST", "http://test"), json={"choices": [{"message": msg}]}
        )

    monkeypatch.setattr(worker, "mcp_search", search)
    monkeypatch.setattr(Provider, "post", post)
    record: dict[str, Any] = {
        "first_choice": None,
        "actions": [],
        "start_monotonic": time.monotonic(),
    }
    asyncio.run(
        worker.research(
            record,
            Provider("choice", "gemma", tmp_path / "log"),
            [{"role": "user", "content": "Compare both reports."}],
            [],
            object(),
            "unused",
            {},
        )
    )
    assert seen == ["left", "right"]
    assert record["intermediate_answer"] == tool_text and record["final_reason"] == "invalid_answer"
    if grounded:
        assert len(record["answer"]["claims"]) == 2 and record["terminal_reason"] == "answer"
    else:
        assert record["answer"] is None and record["terminal_reason"] == "ungrounded_answer"
        assert "Reported by right" in record["raw_answer"]


def test_rejects_mixed_batch_and_skips_ambiguous_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import laptop_choice as worker
    from laptop_study import Provider

    searched = []

    async def search(_session: Any, q: str, _seconds: float) -> tuple[str, int, bool]:
        searched.append(q)
        return '{"passages":[]}', 0, True

    monkeypatch.setattr(worker, "mcp_search", search)

    def unexpected(*_args: Any, **_kwargs: Any) -> str:
        raise AssertionError("An action in a rejected batch was executed")

    monkeypatch.setattr(worker, "shell", unexpected)
    mixed = [
        retrieve_call("a", "skip"),
        {"id": "b", "function": {"name": "shell", "arguments": '{"command":"date"}'}},
    ]
    record: dict[str, Any] = {"actions": []}
    turns: list[list[dict[str, Any]]] = []
    provider = Provider("choice", "gpt", tmp_path / "log")
    asyncio.run(worker.dispatch(mixed, record, provider, turns, object(), "unused", {}))
    batch = [
        retrieve_call("a", "first"),
        retrieve_call("a", "duplicate"),
        retrieve_call("", "missing"),
        retrieve_call("z", "last"),
    ]
    asyncio.run(worker.dispatch(batch, record, provider, turns, object(), "unused", {}))
    assert searched == ["first", "last"]
    assert [a.get("error") for a in record["actions"]] == [
        "mixed_batch",
        None,
        "invalid_call_id",
        "invalid_call_id",
        None,
    ]


def test_shell_quotation_must_be_visible_and_match_the_claimed_original() -> None:
    from laptop_choice_evidence import quotes_grounded
    from laptop_study import HANDLES

    handle, hit = next(
        (h, v)
        for h, v in HANDLES.items()
        if h.startswith("evidence:") and v["source"] == "service" and "40 µm" in v["text"]
    )
    quote = "40 µm screen"
    answer = {"claims": [{"source": handle, "statement": "40 micrometers", "quote": quote}]}
    evidence = [{"tool": "shell", "output": "exit 0\n" + hit["text"]}]
    assert quotes_grounded(answer, evidence)
    assert not quotes_grounded(answer, [{"tool": "shell", "output": "exit 0\nNo such match"}])
    answer["claims"][0]["source"] = "field-recorder.pdf"
    assert not quotes_grounded(answer, evidence)


@pytest.mark.parametrize(
    ("source", "quote"),
    [
        ("trial.xml", "<tr>\n<td>Dry rim</td>\n<td>93.6</td>\n</tr>"),
        (
            "field-recorder.pdf",
            "(Transit lock) Tj T* (For transport, align the blue arrow with the slot.)",
        ),
    ],
)
def test_shell_can_quote_literal_originals(source: str, quote: str) -> None:
    from laptop_choice_evidence import quotes_grounded

    claim = {"source": source, "quote": quote}
    evidence = [{"tool": "shell", "output": "exit 0\n" + quote}]
    assert quotes_grounded({"claims": [claim]}, evidence)
    assert not quotes_grounded({"claims": [claim]}, [{"tool": "shell", "output": "exit 0\n"}])
    claim["source"] = "field.xml"
    assert not quotes_grounded({"claims": [claim]}, evidence)


def test_shell_checks_complete_json_strings_before_the_output_cutoff() -> None:
    from laptop_choice_evidence import quotes_grounded
    from laptop_study import HANDLES

    handle = "pmcid:PMC900000101#chunk:2"
    table = HANDLES[handle]["text"]
    assert "\n" in table and "93.6" in table
    answer = {"claims": [{"source": handle, "quote": table}]}

    def check(output: str) -> bool:
        return bool(quotes_grounded(answer, [{"tool": "shell", "output": "exit 0\n" + output}]))

    first = json.dumps({"text": table})
    assert check('{"results":[' + first + ',{"text":"Other\n[output truncated]')
    assert not check('{"results":[' + first.split("93.6")[0] + "\n[output truncated]")
    assert not check(json.dumps({"text": table.splitlines()}))
    assert not check(json.dumps({"text": table.replace("\n", r"\n")}))
    assert not check('{"bad":"\\q"}')
    answer["claims"][0]["source"] = "field.xml"
    assert not check(first)


def test_literal_evidence_does_not_expand_handles_or_accept_pdf_metadata() -> None:
    from laptop_choice_evidence import shell_source_contains

    assert not shell_source_contains("pmcid:PMC900000101#chunk:2", "<td>Dry rim</td>")
    assert not shell_source_contains("field-recorder.pdf", "%PDF-1.4")
    assert not shell_source_contains("../trial.xml", "<td>Dry rim</td>")


@pytest.mark.parametrize("error_kind", ["http", "deadline"])
def test_research_rejection_and_terminal_synthesis_failure_stay_distinct(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error_kind: str
) -> None:
    from laptop_choice import bounded_job
    from laptop_study import Provider, plan

    job = next(j for j in plan("choice", "gemma") if j["arm"] == "shell")
    job["start_monotonic"] = time.monotonic()
    seen = []

    async def post(_provider: Provider, payload: dict[str, Any], **limits: int) -> httpx.Response:
        seen.append(limits["reserve_seconds"])
        if "response_format" in payload and error_kind == "deadline":
            raise TimeoutError("synthesis deadline")
        return httpx.Response(400, request=httpx.Request("POST", "http://test"))

    monkeypatch.setattr(Provider, "post", post)
    with pytest.raises(TimeoutError if error_kind == "deadline" else httpx.HTTPStatusError):
        asyncio.run(bounded_job(job, "unused", tmp_path, {}))
    assert seen == [45, 0]
    assert job["final_reason"] == "research_http_400"
    assert job["terminal_reason"] == ("deadline" if error_kind == "deadline" else "http_400")


def test_research_and_final_account_for_the_schema_within_the_same_input_budget() -> None:
    from laptop_choice_evidence import final_request
    from laptop_study import request_input_bound

    body = final_request([{"role": "user", "content": "Measure."}], [], 6500)
    assert request_input_bound(body) > request_input_bound({"messages": body["messages"]})


@pytest.mark.parametrize("repair", ["native", "repeats_text", "empty_response"])
def test_one_tool_enabled_clarification_before_any_source_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, repair: str
) -> None:
    import laptop_choice as worker
    from discovery import CORPUS
    from laptop_study import Provider, plan

    calls: list[str] = []
    modes: list[str] = []
    tool_text = (
        "<|start|>assistant<|channel|>commentary to=functions.shell<|constrain|>json"
        '<|message|>{"command":"cat /inputs/fake.txt"}'
    )
    first = "" if repair == "empty_response" else tool_text
    source_quote = "Empty the collector before resetting the event counter."

    def shell(container: str, command: str, seconds: float, **options: Any) -> str:
        assert container == "offline-worker" and options["cwd"] == CORPUS
        assert 0 < seconds <= 105 and command == "cat /inputs/service.md"
        calls.append(command)
        return "exit 0\n" + source_quote

    async def post(_provider: Provider, payload: dict[str, Any], **limits: int) -> httpx.Response:
        mode = payload.get("tool_choice", "synthesis")
        modes.append(mode)
        assert limits["reserve_seconds"] == (0 if mode == "synthesis" else 45)
        assert limits["reserve_output"] == (0 if mode == "synthesis" else 2048)
        messages = payload["messages"]
        assert tool_text not in str(messages) and "fake.txt" not in str(messages)
        if len(modes) == 1:
            msg: dict[str, Any] = {"content": first}
        elif len(modes) == 2:
            assert mode == "auto" and messages[-1]["content"] == worker.CLARIFY
            if repair == "native":
                msg = {
                    "tool_calls": [
                        {
                            "id": "actual",
                            "function": {
                                "name": "shell",
                                "arguments": '{"command":"cat /inputs/service.md"}',
                            },
                        }
                    ]
                }
            else:
                msg = {"content": tool_text}
        else:
            assert len(modes) == 3
            if repair == "native":
                assert mode == "auto" and any(
                    m.get("role") == "tool" and source_quote in m["content"] for m in messages
                )
                msg = {
                    "content": json.dumps(
                        {
                            "claims": [
                                {
                                    "statement": source_quote,
                                    "source": "service.md",
                                    "quote": source_quote,
                                }
                            ]
                        }
                    )
                }
            else:
                assert (
                    mode == "synthesis" and "tools" not in payload and "response_format" in payload
                )
                msg = {"content": '{"claims":[]}'}
        return httpx.Response(
            200, request=httpx.Request("POST", "http://test"), json={"choices": [{"message": msg}]}
        )

    monkeypatch.setattr(worker, "shell", shell)
    monkeypatch.setattr(Provider, "post", post)
    job = next(j for j in plan("choice", "gpt") if j["arm"] == "shell")
    job["start_monotonic"] = time.monotonic()
    asyncio.run(worker.bounded_job(job, "offline-worker", tmp_path, {}))
    assert job["first_choice"] == ("answer" if first else "no_action")
    assert job["clarification_reason"] == ("invalid_answer" if first else "missing_answer")
    assert job["intermediate_answer"] == first
    if repair == "native":
        assert calls == ["cat /inputs/service.md"] and len(job["actions"]) == 1
        assert job["answer"]["claims"][0]["quote"] == source_quote and "final_reason" not in job
    else:
        assert not calls and not job["actions"]
        assert job["answer"] == {"claims": []} and job["final_reason"] == "invalid_answer"


def test_final_tool_text_cannot_reopen_exhausted_research(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import laptop_choice as worker
    from laptop_study import SPEC, Provider, plan

    modes: list[str] = []

    async def post(_provider: Provider, payload: dict[str, Any], **_limits: int) -> httpx.Response:
        mode = payload.get("tool_choice", "synthesis")
        modes.append(mode)
        if mode == "auto":
            msg: dict[str, Any] = {
                "tool_calls": [
                    {
                        "id": "native",
                        "function": {"name": "shell", "arguments": '{"command":"pwd"}'},
                    }
                ]
            }
        else:
            msg = {"content": '{"tool_calls":[{"function":{"name":"shell","arguments":"pwd"}}]}'}
        return httpx.Response(
            200, request=httpx.Request("POST", "http://test"), json={"choices": [{"message": msg}]}
        )

    monkeypatch.setitem(SPEC["choice"], "tool_calls", 1)
    monkeypatch.setattr(worker, "shell", lambda *_args, **_kwargs: "exit 0\n")
    monkeypatch.setattr(Provider, "post", post)
    job = next(j for j in plan("choice", "gpt") if j["arm"] == "shell")
    job["start_monotonic"] = time.monotonic()
    asyncio.run(worker.bounded_job(job, "offline-worker", tmp_path, {}))
    assert modes == ["auto", "synthesis"] and len(job["actions"]) == 1
    assert "clarification_reason" not in job and job["final_reason"] == "action_limit"
    assert job["terminal_reason"] == "invalid_answer" and job["answer"] is None
