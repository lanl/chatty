"""Check paired study accounting and fixed evidence through the production answer path."""

import asyncio
import json
import tarfile
import time
from pathlib import Path
from typing import Any

import httpx
import pytest


def test_laptop_jobs_pair_every_question_and_keep_failed_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from laptop_study import new_job, plan

    jobs = plan("fixed", "gemma")
    assert len(jobs) == len({j["id"] for j in jobs}) == 24
    for a, b in zip(jobs[::2], jobs[1::2], strict=True):
        assert (a["task"], a["rep"]) == (b["task"], b["rep"])
        assert {a["arm"], b["arm"]} == {"stock", "candidate"}
    with new_job(tmp_path, jobs[0]) as record:
        assert record is not None
        raise RuntimeError("interrupted provider")
    assert json.loads((tmp_path / jobs[0]["id"] / "result.json").read_text())["status"] == "error"
    with new_job(tmp_path, jobs[0]) as retry:
        assert retry is None


def test_fixed_evidence_hits_the_real_verifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import laptop_fixed
    from laptop_study import BENCH, HANDLES, Provider, plan

    handle = next(
        k
        for k, v in HANDLES.items()
        if k.startswith("evidence:") and v["text"].startswith("Fit a 40")
    )
    with tarfile.open(BENCH / "series/2026-12-08-worked-retrieval/index.tar.gz") as archive:
        archive.extract("index/sqlite/litkit.sqlite3", tmp_path, filter="data")

    async def posted(_provider: Provider, body: dict[str, Any]) -> httpx.Response:
        msg = json.loads(body["messages"][-1]["content"])
        assert len(msg["sources"]) == 1 and msg["sources"][0]["text"] == HANDLES[handle]["text"]
        data = {
            "claims": [
                {"statement": "Fit this screen.", "handle": "S1", "quote": "Fit a 40 µm screen"}
            ]
        }
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(data)}}]})

    monkeypatch.setattr(Provider, "post", posted)
    monkeypatch.setattr(laptop_fixed, "verify_revision", lambda *_args: None)
    result = asyncio.run(
        laptop_fixed.worker(
            {
                "job": plan("fixed", "gemma")[0],
                "deadline": time.monotonic() + 120,
                "index": str(tmp_path / "index"),
                "log": str(tmp_path / "calls.jsonl"),
                "packet": [handle],
            }
        )
    )
    assert result["answer"]["ok"]
    assert result["answer"]["citations"][0]["handle"] == handle


def test_interrupted_laptop_job_recovers_reported_usage_without_resampling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from laptop_study import new_job, plan

    job = plan("fixed", "gemma")[0]
    folder = tmp_path / job["id"]
    folder.mkdir()
    (folder / "provider.jsonl").write_bytes(
        b'{"request":{}}\n{"http":200,"response":{"usage":{"prompt_tokens":31,"completion_tokens":8}}}\n{"request":'
    )
    with new_job(tmp_path, job) as outcome:
        assert outcome is None
    result = json.loads((folder / "result.json").read_text())
    assert (
        result["status"] == "interrupted"
        and result["input_tokens"] == 31
        and result["output_tokens"] == 8
    )


def test_coverage_requires_both_the_original_location_and_visible_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from laptop_coverage import coverage, fuse
    from laptop_study import HANDLES

    handle = next(
        k
        for k, v in HANDLES.items()
        if k.startswith("evidence:") and v["text"].startswith("Fit a 40")
    )
    actual = HANDLES[handle]
    req = {
        "source": actual["source"],
        "locator": actual["locators"][0],
        "anchors": ["40 μm screen"],
    }
    assert coverage([{"evidence_handle": handle, "text": actual["text"]}], [req]) == [True]
    assert coverage([{"evidence_handle": handle, "text": "Fit a"}], [req]) == [False]
    assert coverage(
        [{"evidence_handle": handle, "text": actual["text"]}], [dict(req, source="wrong")]
    ) == [False]
    assert [
        r["evidence_handle"]
        for r in fuse(
            [{"evidence_handle": "a"}, {"evidence_handle": "b"}], [{"evidence_handle": "b"}]
        )
    ] == ["b", "a"]


def test_free_choice_accepts_an_immediate_answer_without_tool_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from laptop_choice import decode, run_job
    from laptop_study import Provider, plan

    job = next(j for j in plan("choice", "gpt") if j["arm"] == "shell")
    job["start_monotonic"] = time.monotonic()

    async def respond(_provider: Provider, body: dict[str, Any], **_limits: int) -> httpx.Response:
        assert body["tool_choice"] == "auto" and [t["function"]["name"] for t in body["tools"]] == [
            "shell"
        ]
        system = body["messages"][0]
        assert system["role"] == "system"
        example, abstention = [
            line for line in system["content"].splitlines() if line.startswith("{")
        ]
        answer = decode(example)
        assert answer is not None
        (claim,) = answer["claims"]
        assert set(claim) == {"statement", "source", "quote"}
        claim["verbatim_quote"] = claim.pop("quote")
        assert decode(json.dumps(answer)) is None
        assert decode(abstention) == {"claims": []}
        return httpx.Response(
            200,
            request=httpx.Request("POST", "http://example.test"),
            json={"choices": [{"finish_reason": "stop", "message": {"content": abstention}}]},
        )

    monkeypatch.setattr(Provider, "post", respond)
    asyncio.run(run_job(job, "unused", tmp_path, {}))
    assert (
        job["first_choice"] == "answer" and job["actions"] == [] and job["answer"] == {"claims": []}
    )


@pytest.mark.parametrize("budget", [1200, 19])
def test_native_source_reader_visits_each_indexed_manual_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, budget: int
) -> None:
    from types import SimpleNamespace

    from chatty.rag.retrieval import get_chunk_context, get_paper

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from laptop_inspection import read_source
    from laptop_study import BENCH, HANDLES, SOURCES

    with tarfile.open(BENCH / "series/2026-12-08-worked-retrieval/index.tar.gz") as archive:
        archive.extract("index/sqlite/litkit.sqlite3", tmp_path, filter="data")
    index = tmp_path / "index"

    class Session:
        async def call_tool(self, name: str, args: dict[str, Any]) -> Any:
            if name == "paper":
                payload = get_paper(index, args["handle"], max_chars=args["max_chars"])
            else:
                assert name == "context" and args["window"] == 0
                payload = get_chunk_context(
                    index, args["handle"], args["ordinal"], window=0, max_chars=args["max_chars"]
                )
            return SimpleNamespace(isError=False, structuredContent=payload)

    session: Any = Session()
    source = "field-recorder.pdf"
    offset: int | None = 0
    observed: dict[str, str] = {}
    pages = set()
    while offset is not None:
        raw, count, ok = asyncio.run(
            read_source(session, source, offset, 1, HANDLES, SOURCES, budget)
        )
        assert ok and count
        reply = json.loads(raw)
        assert reply["source"] == "field-recorder.pdf" and reply["scope"] == "indexed passages"
        assert sum(len(p["text"]) for p in reply["passages"]) <= budget
        for p in reply["passages"]:
            pages.add(p["page"])
            source = p["handle"]
            observed[source] = observed.get(source, "") + p["text"]
        assert reply["next_offset"] is None or reply["next_offset"] > offset
        offset = reply["next_offset"]
    assert {1, 2, 3} <= pages
    assert observed == {
        h: v["text"]
        for h, v in HANDLES.items()
        if h.startswith("evidence:") and v["source"] == "manual"
    }
    for invalid in ("../field-recorder.pdf", source + "x"):
        assert not asyncio.run(read_source(session, invalid, 0, 1, HANDLES, SOURCES, budget))[2]


def test_trimmed_source_read_preserves_the_visible_range_and_resume_offset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from laptop_choice import choose_messages

    function = {"name": "read_source", "arguments": '{"offset":23,"source":"manual.pdf"}'}
    exchange: list[dict[str, Any]] = [
        {
            "role": "assistant",
            "content": "thinking " * 500,
            "tool_calls": [{"id": "call", "type": "function", "function": function}],
        },
        {
            "role": "tool",
            "tool_call_id": "call",
            "content": json.dumps(
                {
                    "source": "manual.pdf",
                    "scope": "indexed passages",
                    "next_offset": None,
                    "passages": [{"page": 3, "handle": "example", "text": "λ" * 1150}],
                }
            ),
        },
    ]
    messages = choose_messages(
        [{"role": "user", "content": "Inspect the manual."}], [exchange], [], True
    )
    shown = json.loads(next(m["content"] for m in messages if m["role"] == "tool"))
    assert shown["source"] == "manual.pdf" and shown["truncated"]
    (passage,) = shown["passages"]
    assert passage["handle"] == "example" and 0 < len(passage["text"]) < 1150
    assert shown["next_offset"] == 23 + len(passage["text"])


def test_choice_refuses_to_mix_answer_prompts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from laptop_choice import check_choice_prompt

    (tmp_path / "choice-gpt-old-job").mkdir()
    with pytest.raises(ValueError, match="fresh"):
        check_choice_prompt(tmp_path)
    fresh = tmp_path / "new"
    fresh.mkdir()
    check_choice_prompt(fresh)
    with pytest.raises(ValueError, match="fresh"):
        check_choice_prompt(fresh, inspect_sources=True)
    inspection = tmp_path / "inspection"
    inspection.mkdir()
    check_choice_prompt(inspection, inspect_sources=True)
    with pytest.raises(ValueError, match="fresh"):
        check_choice_prompt(inspection)
    (fresh / "choice-gpt-new-job").mkdir()
    check_choice_prompt(fresh)
    (fresh / "choice-system.txt").write_text("different prompt")
    with pytest.raises(ValueError, match="fresh"):
        check_choice_prompt(fresh)


def test_choice_recovers_a_final_answer_after_research_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from laptop_choice import run_job
    from laptop_study import Provider, plan

    job = next(j for j in plan("choice", "gemma") if j["arm"] == "shell")
    job["start_monotonic"] = time.monotonic()
    choices = []

    async def respond(_provider: Provider, body: dict[str, Any], **_limits: int) -> httpx.Response:
        choices.append(body.get("tool_choice"))
        if len(choices) == 1:
            raise TimeoutError("research slice")
        return httpx.Response(
            200,
            request=httpx.Request("POST", "http://example.test"),
            json={"choices": [{"finish_reason": "stop", "message": {"content": '{"claims":[]}'}}]},
        )

    monkeypatch.setattr(Provider, "post", respond)
    asyncio.run(run_job(job, "unused", tmp_path, {}))
    assert choices == ["auto", None] and job["answer"] == {"claims": []}
    assert job["first_choice"] == "no_action"


def test_empty_truncated_choice_is_no_action_and_preserves_fitting_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from laptop_choice import choose_messages, run_job, shell_handles
    from laptop_study import Provider, plan

    job = next(j for j in plan("choice", "gpt") if j["arm"] == "shell")
    job["start_monotonic"] = time.monotonic()

    async def empty(_provider: Provider, _body: dict[str, Any], **_limits: int) -> httpx.Response:
        return httpx.Response(
            200,
            request=httpx.Request("POST", "http://example.test"),
            json={"choices": [{"finish_reason": "length", "message": {"content": None}}]},
        )

    monkeypatch.setattr(Provider, "post", empty)
    asyncio.run(run_job(job, "unused", tmp_path, {}))
    assert job["first_choice"] == "no_action" and "receipt_seconds" not in job
    exchange: list[dict[str, Any]] = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call",
                    "type": "function",
                    "function": {"name": "shell", "arguments": '{"command":"read"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call", "content": "Title [chunk 12]\n" + ("α" * 2300)},
    ]
    messages = choose_messages([{"role": "user", "content": "Question"}], [exchange], [], True)
    shown = next(m["content"] for m in messages if m["role"] == "tool")
    assert 0 < len(shown) < len(exchange[1]["content"]) and shell_handles(shown, {12: "known"}) == [
        "known"
    ]


def test_nested_extra_input_is_excluded_and_interrupt_is_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import laptop_coverage
    from laptop_coverage import verify_source_files
    from laptop_study import digest, new_job

    sources = {
        str(i): {"path": f"{i}.txt", "sha256": digest(b"x"), "split": "pilot"} for i in range(7)
    }
    monkeypatch.setattr(laptop_coverage, "SOURCES", sources)
    for source in sources.values():
        (tmp_path / source["path"]).write_bytes(b"x")
    verify_source_files(tmp_path)
    (tmp_path / "extra").mkdir()
    with pytest.raises(ValueError, match="Unexpected"):
        verify_source_files(tmp_path)
    with pytest.raises(KeyboardInterrupt), new_job(tmp_path, {"id": "interrupted"}) as record:
        assert record is not None
        raise KeyboardInterrupt
    assert json.loads((tmp_path / "interrupted/result.json").read_text())["status"] == "interrupted"


@pytest.mark.parametrize("stalled", [False, True])
def test_mcp_transport_failure_and_stalled_handshake(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stalled: bool
) -> None:
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    mcp = pytest.importorskip("mcp")
    import mcp.client.stdio as client_module

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from laptop_choice import SYSTEM, bounded_job
    from laptop_study import SPEC, Provider, plan

    @asynccontextmanager
    async def stdio(_params: Any) -> Any:
        yield (None, None)

    class Session:
        async def initialize(self) -> None:
            if stalled:
                await asyncio.Event().wait()

        async def list_tools(self) -> Any:
            return SimpleNamespace(tools=[SimpleNamespace(name="retrieve", description="Search")])

        async def call_tool(self, *_args: Any) -> Any:
            raise ConnectionError("transport closed")

    @asynccontextmanager
    async def session(*_args: Any) -> Any:
        yield Session()

    choices = []

    async def respond(_provider: Provider, body: dict[str, Any], **_limits: int) -> httpx.Response:
        assert body["messages"][0] == {"role": "system", "content": SYSTEM}
        choices.append(body.get("tool_choice"))
        message: dict[str, Any] = {"content": '{"claims":[]}'}
        if len(choices) == 1:
            message = {
                "tool_calls": [
                    {"id": "r", "function": {"name": "retrieve", "arguments": '{"query":"x"}'}}
                ]
            }
        return httpx.Response(
            200,
            request=httpx.Request("POST", "http://example.test"),
            json={"choices": [{"finish_reason": "stop", "message": message}]},
        )

    job = next(j for j in plan("choice", "gpt") if j["arm"] == "mcp")
    monkeypatch.setattr(client_module, "stdio_client", stdio)
    monkeypatch.setattr(mcp, "ClientSession", session)
    monkeypatch.setattr(Provider, "post", respond)
    if stalled:
        monkeypatch.setitem(SPEC["choice"], "seconds", 0.05)
    job["start_monotonic"] = time.monotonic()
    if stalled:
        with pytest.raises(TimeoutError):
            asyncio.run(bounded_job(job, "unused", tmp_path, {}))
        assert not choices
    else:
        asyncio.run(bounded_job(job, "unused", tmp_path, {}))
        assert choices == ["auto", None] and job["answer"] == {"claims": []}
        assert job["actions"][0]["error"] == "ConnectionError" and not job["actions"][0]["success"]


def test_coverage_report_counts_absence_and_equivalent_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import laptop_coverage_report as mod

    monkeypatch.setattr(mod, "QUESTIONS", [{"id": k, "question": k} for k in ("fact", "absence")])
    h = "evidence:test"
    monkeypatch.setattr(
        mod,
        "HANDLES",
        {h: {"text": "An equivalent fact.", "locators": [{"page": 2}], "source": "manual"}},
    )
    refs = {
        "fact": {
            "requirements": [{"fact": "required fact", "source": "manual", "locator": {"page": 2}}]
        },
        "absence": {"requirements": [], "absence_sources": ["manual"]},
    }
    for task in refs:
        folder = tmp_path / f"coverage-{task}-current"
        folder.mkdir()
        record: dict[str, Any] = {
            stage: [{"evidence_handle": h, "text": "An equivalent fact."}] for stage in mod.STAGES
        }
        record.update(
            status="completed",
            stage_matches={k: [False] for k in mod.STAGES},
            absence_visibility={
                k: {"manual": {"any": True, "all_unshortened": False}} for k in mod.STAGES
            },
            counts={"candidates": 1, "prompt": 1},
            prompt_text_chars=19,
            queries=["q"],
            query_rankings=[[]],
            retrieval_seconds=1,
        )
        (folder / "result.json").write_text(json.dumps(record))
    first, pending = mod.report(tmp_path, refs, {})
    assert len(pending) == 1 and first["current"]["counts"]["prompt_all_requirements"] == 0
    out, pending = mod.report(
        tmp_path, refs, {next(iter(pending)): {"supported": True, "reason": "Same meaning."}}
    )
    counts = out["current"]["counts"]
    assert not pending and counts["planned_factual"] == counts["planned_absence"] == 1
    assert counts["prompt_all_requirements"] == counts["prompt_absence_source_seen"] == 1
    assert counts["prompt_absence_all_source_chunks"] == 0 and out["wider"]["counts"]["errors"] == 2


def test_reused_provider_call_ids_keep_each_observation_separate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import laptop_choice
    from laptop_study import Provider, plan

    turn = 0

    async def respond(_provider: Provider, _body: dict[str, Any], **_limits: int) -> httpx.Response:
        nonlocal turn
        turn += 1
        msg: dict[str, Any] = {"content": " "}
        if turn < 3:
            msg = {
                "tool_calls": [
                    {
                        "id": "reused",
                        "function": {
                            "name": "shell",
                            "arguments": json.dumps({"command": str(turn)}),
                        },
                    }
                ]
            }
        return httpx.Response(
            200,
            request=httpx.Request("POST", "http://example.test"),
            json={"choices": [{"message": msg, "finish_reason": "stop"}]},
        )

    monkeypatch.setattr(Provider, "post", respond)
    monkeypatch.setattr(
        laptop_choice, "shell", lambda _c, cmd, _s, **_kw: f"exit 0\nTitle [chunk {cmd}]\npassage"
    )
    job = next(j for j in plan("choice", "gemma") if j["arm"] == "shell")
    job["start_monotonic"] = time.monotonic()
    asyncio.run(laptop_choice.run_job(job, "unused", tmp_path, {1: "A", 2: "B"}))
    assert [a["shown_handles"] for a in job["actions"]] == [["A"], ["B"]]
    assert job["status"] == "missing_answer" and "receipt_seconds" not in job


def test_followup_timeout_counts_both_queries_and_elapsed_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import laptop_coverage as runner
    import laptop_coverage_report as reducer
    from laptop_study import new_job

    calls = []

    def retrieve(*args: str, **_kw: Any) -> str:
        calls.append(args[-1])
        if len(calls) == 2:
            raise TimeoutError("second query")
        return json.dumps({"results": [{"paper_title": "Title"}]})

    monkeypatch.setattr(runner, "docker", retrieve)
    monkeypatch.setattr(reducer, "QUESTIONS", [{"id": "q", "question": "q"}])
    refs = {"q": {"requirements": [{"fact": "f"}]}}
    with new_job(tmp_path, {"id": "coverage-q-followup", "arm": "followup", "question": "q"}) as r:
        assert r is not None
        r.update(runner.run_policy("unused", r, refs["q"]))
    report, _ = reducer.report(tmp_path, refs, {})
    row = report["followup"]
    assert len(calls) == row["queries"] == 2 and row["completed_queries"] == 1
    assert row["counts"]["errors"] == row["timed_jobs"] == 1
    assert row["median_retrieval_seconds"] >= 0 and row["jobs_with_unknown_query_counts"] == 0
    assert report["current"]["jobs_with_unknown_query_counts"] == 1
