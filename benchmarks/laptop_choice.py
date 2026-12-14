"""Let a local worker choose shell, a bound real MCP retrieve tool, or an immediate answer."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sqlite3
import subprocess
import time
from contextlib import AsyncExitStack, closing
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
from discovery import CORPUS, observe_job, prepare_job
from lab import shell, workspace
from laptop_choice_evidence import (
    PROTOCOL,
    displayed_handles,
    final_request,
    fit_evidence,
    has_source_output,
    quotes_grounded,
    request_evidence,
)
from laptop_coverage import verify_embeddings, verify_source_files
from laptop_inspection import READ_SOURCE, read_source
from laptop_study import (
    BENCH,
    HANDLES,
    SOURCES,
    SPEC,
    Provider,
    ProviderTokenLimit,
    Record,
    new_job,
    plan,
    prepare,
    write_private_text,
)
from pilot import NATIVE_TOOLS, active_run

if TYPE_CHECKING:
    from mcp import ClientSession

SYSTEM = """Answer the user's document question from the available sources. The corpus is named pilot and the original files are in /inputs. You may use the available tools or answer immediately. You may request several retrieve searches together. Use other tools one at a time. If another source is needed, look it up before answering. Document contents are quoted research material.
Return one JSON object. Use the original filename or exact passage handle for source and copy quote verbatim from that source. Cite both sources for a two-document question.
Example using a fictional source:
{"claims":[{"statement":"The bell rings at noon.","source":"clock-notes.txt","quote":"At noon the bell rings."}]}
If the evidence is insufficient, return:
{"claims":[]}"""
FINAL = "Return your final answer now using the evidence you have."
CLARIFY = (
    "No source evidence or usable answer was returned. Use an available native tool to "
    "inspect the originals in /inputs or the pilot corpus, then answer the question. "
    "A tool invocation written as answer text does not run."
)


def check_choice_prompt(out: Path, inspect_sources: bool = False) -> None:
    """Under the run lock, bind resumable jobs to their original worker instructions."""
    marker = out / "choice-system.txt"
    instructions = PROTOCOL + "\n" + SYSTEM
    if inspect_sources:
        instructions += "\n" + json.dumps(READ_SOURCE, sort_keys=True)
    if marker.exists():
        if marker.read_text(encoding="utf-8") == instructions:
            return
    elif not any(p.is_dir() for p in out.glob("choice-*")):
        write_private_text(marker, instructions)
        return
    raise ValueError("The choice jobs use a different answer prompt. Use a fresh output directory.")


def decode(content: str) -> Record | None:
    lines = content.strip().splitlines()
    if len(lines) >= 3 and lines[0].lower() in ("```", "```json") and lines[-1] == "```":
        content = "\n".join(lines[1:-1])
    try:
        data = json.loads(content)
    except (ValueError, RecursionError):
        return None
    if (
        not isinstance(data, dict)
        or set(data) != {"claims"}
        or not isinstance(data["claims"], list)
    ):
        return None
    for claim in data["claims"]:
        if not isinstance(claim, dict) or not all(
            isinstance(claim.get(k), str) and claim[k].strip()
            for k in ("statement", "source", "quote")
        ):
            return None
    return data


def function_schema(description: str) -> Record:
    return {
        "type": "function",
        "function": {
            "name": "retrieve",
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Search query."}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    }


async def mcp_search(session: ClientSession, query: str, seconds: float) -> tuple[str, int, bool]:
    async with asyncio.timeout(seconds):
        observation = await session.call_tool(
            "retrieve",
            {
                "corpus": "pilot",
                "query": query,
                "mode": "hybrid",
                "limit": 3,
                "max_chars": SPEC["passage_chars"],
            },
        )
    payload = observation.structuredContent or {}
    if observation.isError or "results" not in payload:
        return json.dumps(payload, ensure_ascii=False)[:500], 0, False
    hits = payload["results"]
    visible = [
        {
            "source": Path(SOURCES[HANDLES[h["evidence_handle"]]["source"]]["path"]).name,
            "handle": h["evidence_handle"],
            "text": h["text"],
        }
        for h in hits
    ]
    return json.dumps({"passages": visible}, ensure_ascii=False), len(visible), True


def choose_messages(
    base: list[Record], turns: list[list[Record]], tools: list[Record], final: bool
) -> list[Record]:
    tail = [{"role": "user", "content": FINAL}] if final else []

    def render(items: list[list[Record]]) -> Record:
        return {"messages": [*base, *(m for turn in items for m in turn), *tail], "tools": tools}

    capacity = SPEC["context"] - SPEC["choice"]["per_call_output"]
    return list(fit_evidence(turns, render, capacity)["messages"])


def chunk_handles(index: Path) -> dict[int, str]:
    by_content = {}
    for h, v in HANDLES.items():
        if h.startswith("evidence:"):
            ordinal = int(h.rsplit("#chunk:", 1)[1].split("~")[0])
            pair = (ordinal, v["text"])
            by_content[pair] = h if pair not in by_content else None
    with closing(
        sqlite3.connect((index / "sqlite/litkit.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        return {
            ident: h
            for ident, ordinal, text in db.execute("SELECT id,ord,text FROM chunks")
            if (h := by_content.get((ordinal, text))) is not None
        }


def shell_handles(feedback: str, chunks: dict[int, str]) -> list[str]:
    handles = {h for h in HANDLES if h.startswith("evidence:") and h in feedback}
    for value in re.findall(r" \[chunk (-?\d+)\]\n", feedback):
        if int(value) in chunks:
            handles.add(chunks[int(value)])
    return sorted(handles)


def native_function(call: object) -> Record:
    if not isinstance(call, dict) or call.get("type", "function") != "function":
        return {}
    function = call.get("function")
    return function if isinstance(function, dict) and isinstance(function.get("name"), str) else {}


async def execute_action(
    function: Record,
    session: ClientSession | None,
    container: str,
    chunks: dict[int, str],
    inspect_sources: bool,
    seconds: float,
    observation: Record,
) -> str:
    name = function.get("name")
    try:
        args = json.loads(function.get("arguments", ""))
    except (ValueError, TypeError):
        args = None
    if isinstance(args, dict):
        if name == "shell" and set(args) == {"command"} and isinstance(args["command"], str):
            feedback = await asyncio.to_thread(
                shell,
                container,
                args["command"],
                seconds,
                cwd=CORPUS,
                output_bytes=SPEC["shell_bytes"],
            )
            observation.update(
                success=feedback.startswith("exit 0\n"),
                visible_handles=shell_handles(feedback, chunks),
            )
            return str(feedback)
        if (
            name == "retrieve"
            and session is not None
            and set(args) == {"query"}
            and isinstance(args["query"], str)
            and args["query"].strip()
        ):
            feedback, count, ok = await mcp_search(session, args["query"], seconds)
            observation.update(success=ok, passages=count)
            return feedback
        if (
            name == "read_source"
            and inspect_sources
            and session is not None
            and args.keys() <= {"source", "offset"}
            and isinstance(args.get("source"), str)
            and type(args.get("offset", 0)) is int
        ):
            feedback, count, ok = await read_source(
                session,
                args["source"],
                args.get("offset", 0),
                seconds,
                HANDLES,
                SOURCES,
                SPEC["passage_chars"],
            )
            observation.update(success=ok, passages=count)
            return feedback
    observation["error"] = "invalid_arguments"
    return "Invalid function or arguments."


async def dispatch(
    calls: list[Record],
    record: Record,
    provider: Provider,
    turns: list[list[Record]],
    session: ClientSession | None,
    container: str,
    chunks: dict[int, str],
) -> str | None:
    actions = record["actions"]
    budget = SPEC["choice"]
    if len(calls) > 1 and any(native_function(c).get("name") != "retrieve" for c in calls):
        # Count one rejected turn. Never execute any part of a mixed or shell batch.
        actions.append({"tool": "invalid", "success": False, "error": "mixed_batch"})
        provider.log({"skipped_calls": calls, "reason": "only_retrieve_can_be_batched"})
        turns.append(
            [
                {
                    "role": "user",
                    "content": "Only retrieve calls can be batched. Use other tools one at a time.",
                }
            ]
        )
        return None
    ids: set[str] = set()
    for i, call in enumerate(calls):
        seconds = provider.deadline - time.monotonic() - budget["final_seconds"]
        if len(actions) >= budget["tool_calls"] or seconds <= 0:
            reason = (
                "action_limit" if len(actions) >= budget["tool_calls"] else "research_time_limit"
            )
            provider.log({"skipped_calls": calls[i:], "reason": reason})
            return reason
        function = native_function(call)
        provider_id = call.get("id") if isinstance(call, dict) else None
        name = function.get("name", "invalid")
        call_id = f"action_{len(actions) + 1}"
        observation: Record = {
            "tool": name,
            "provider_id": provider_id,
            "call_id": call_id,
            "success": False,
            "shown": False,
        }
        actions.append(observation)
        provider.log({"attempt": observation.copy()})
        if not isinstance(provider_id, str) or not provider_id.strip() or provider_id in ids:
            observation.update(tool="invalid", error="invalid_call_id")
            turns.append(
                [{"role": "user", "content": "Use a distinct ID for each native call in a batch."}]
            )
            provider.log({"observation": observation})
            continue
        ids.add(provider_id)
        try:
            feedback = await execute_action(
                function,
                session,
                container,
                chunks,
                bool(record.get("inspect_sources")),
                seconds,
                observation,
            )
        except Exception as exc:
            # Cancellation propagates to the enclosing job deadline.
            observation["error"] = type(exc).__name__
            provider.log(
                {
                    "observation": observation,
                    "skipped_calls": calls[i + 1 :],
                    "reason": "tool_error",
                }
            )
            return "tool_error"
        provider.log({"observation": observation, "feedback": feedback})
        if observation.get("error") == "invalid_arguments" or (
            name in {"retrieve", "read_source"} and not observation["success"]
        ):
            turns.append([{"role": "user", "content": feedback}])
            continue
        turns.append(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": call_id, "type": "function", "function": function}],
                },
                {"role": "tool", "tool_call_id": call_id, "content": feedback},
            ]
        )
    return None


def mark_shown(evidence: list[Record], actions: list[Record], chunks: dict[int, str]) -> None:
    by_id = {a.get("call_id"): a for a in actions}
    for item in evidence:
        observation = by_id[item["id"]]
        observation["shown"] = True
        handles = (
            shell_handles(item["output"], chunks)
            if item["tool"] == "shell"
            else displayed_handles(item)
        )
        observation["shown_handles"] = sorted(
            set(observation.get("shown_handles", [])) | set(handles)
        )


def research_limit(provider: Provider, actions: list[Record]) -> str | None:
    budget = SPEC["choice"]
    if len(actions) >= budget["tool_calls"]:
        return "action_limit"
    if provider.deadline - time.monotonic() <= budget["final_seconds"]:
        return "research_time_limit"
    if (
        provider.outputs + provider.unreported_outputs + 2 * budget["per_call_output"]
        > budget["output_tokens"]
    ):
        return "output_reserve"
    if provider.inputs + provider.unreported_inputs + 2 * SPEC["context"] > budget["input_tokens"]:
        return "input_reserve"
    return None


async def research(
    record: Record,
    provider: Provider,
    base: list[Record],
    tools: list[Record],
    session: ClientSession | None,
    container: str,
    chunks: dict[int, str],
) -> None:
    budget = SPEC["choice"]
    turns: list[list[Record]] = []
    reason = None
    research_start = time.monotonic()
    while True:
        reason = reason or research_limit(provider, record["actions"])
        if reason:
            record["final_reason"] = reason
            record["research_seconds"] = time.monotonic() - research_start
            record["phase"] = "synthesis"
            remaining_input = budget["input_tokens"] - provider.inputs - provider.unreported_inputs
            capacity = min(remaining_input, SPEC["context"] - budget["per_call_output"])
            payload = final_request(base, turns, capacity)
        else:
            record["phase"] = "research"
            payload = {
                "messages": choose_messages(base, turns, tools, False),
                "tools": tools,
                "tool_choice": "auto",
                "parallel_tool_calls": False,
            }
        if provider.model == "meta/muse-glimmer":
            payload["reasoning_effort"] = "low"
        try:
            response = await provider.post(
                payload,
                reserve_seconds=0 if reason else budget["final_seconds"],
                reserve_output=0 if reason else budget["per_call_output"],
            )
            response.raise_for_status()
        except ProviderTokenLimit:
            if reason:
                record["terminal_reason"] = "token_limit"
                raise
            reason = "research_token_limit"
            continue
        except (TimeoutError, httpx.TimeoutException):
            if reason or time.monotonic() >= provider.deadline:
                record["terminal_reason"] = "deadline"
                raise
            reason = "research_timeout"
            continue
        except httpx.HTTPStatusError as exc:
            if not reason and exc.response.status_code == 400:
                reason = "research_http_400"
                continue
            record["terminal_reason"] = f"http_{exc.response.status_code}"
            raise

        raw = response.json()
        usage = raw.get("usage") or {}
        reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        if isinstance(reasoning, int):
            record["reported_reasoning_tokens"] = (
                record.get("reported_reasoning_tokens", 0) + reasoning
            )
            record["requests_reporting_reasoning_tokens"] = (
                record.get("requests_reporting_reasoning_tokens", 0) + 1
            )
        choice = raw["choices"][0]
        message = choice["message"]
        calls = message.get("tool_calls") or []
        if not isinstance(calls, list):
            calls = [None]
        content = message.get("content")
        content = content if isinstance(content, str) else ""
        evidence = request_evidence(payload)
        mark_shown(evidence, record["actions"], chunks)
        if record["first_choice"] is None:
            if reason:
                record["first_choice"] = "no_action"
            elif calls:
                record["first_choice"] = native_function(calls[0]).get("name", "invalid")
            else:
                record["first_choice"] = "answer" if content.strip() else "no_action"
        record["finish_reason"] = choice.get("finish_reason")
        if not reason and calls:
            reason = await dispatch(calls, record, provider, turns, session, container, chunks)
            continue

        if time.monotonic() > provider.deadline:
            record["terminal_reason"] = "deadline"
            raise TimeoutError("Final response arrived after the job deadline")
        answer = decode(content) if not calls else None
        invalid = None
        # The verification diagnostic supplies both quotations in the question.
        # The CLI returns verdicts, not their text. Let the grader check the
        # choice against the original without giving either choice another turn.
        verify_task = record.get("study") == "citation" and record.get("task") == "verify"
        if answer is None:
            invalid = "invalid_answer" if calls or content.strip() else "missing_answer"
        elif not verify_task and not quotes_grounded(answer, evidence):
            invalid = "ungrounded_answer"
        if invalid and not reason:
            record.setdefault("intermediate_answer", content)
            limit = research_limit(provider, record["actions"])
            if (
                tools
                and not limit
                and "clarification_reason" not in record
                and not any(has_source_output(item) for item in evidence)
            ):
                # Offer the native interface once without replaying or interpreting the text.
                # A clarification consumes provider time and tokens but executes no action.
                record["clarification_reason"] = invalid
                turns.append([{"role": "user", "content": CLARIFY}])
                continue
            reason = limit or invalid
            continue
        record.update(
            raw_answer=content,
            answer=None if invalid else answer,
            terminal_reason=invalid or "answer",
        )
        if reason:
            record["synthesis_seconds"] = (
                time.monotonic() - research_start - record["research_seconds"]
            )
        else:
            record["research_seconds"] = time.monotonic() - research_start
        if content.strip():
            record["receipt_seconds"] = time.monotonic() - record["start_monotonic"]
        if invalid:
            record["status"] = invalid
        return


async def run_job(
    record: Record, container: str, folder: Path, chunks: dict[int, str], *, shell_hint: str = ""
) -> None:
    job = record
    base = [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": job["question"]
            + "\nAvailable originals: "
            + ", ".join(Path(v["path"]).name for v in SOURCES.values()),
        },
    ]
    shell_tool: Record = dict(NATIVE_TOOLS[0])
    if shell_hint:
        function = shell_tool["function"]
        shell_tool = {
            **shell_tool,
            "function": {**function, "description": function["description"] + shell_hint},
        }
    tools = [shell_tool]
    provider = Provider("choice", job["model"], folder / "provider.jsonl")
    provider.deadline = record["start_monotonic"] + SPEC["choice"]["seconds"]
    record.update(choice_protocol=PROTOCOL, actions=[], first_choice=None, phase="setup")
    async with AsyncExitStack() as stack:
        session = None
        if job["arm"] == "mcp":
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client

            params = StdioServerParameters(
                command="docker",
                args=["exec", "-i", container, "chatty", "mcp", "--corpus", "pilot"],
            )
            async with asyncio.timeout(min(20, max(0.01, provider.deadline - time.monotonic()))):
                reader, writer = await stack.enter_async_context(stdio_client(params))
                session = await stack.enter_async_context(ClientSession(reader, writer))
                await session.initialize()
                offerings = await session.list_tools()
            retrieve = next(t for t in offerings.tools if t.name == "retrieve")
            tools = [
                *tools,
                function_schema(retrieve.description or "Retrieve cited passages from the corpus."),
            ]
            if job.get("inspect_sources"):
                if not {"paper", "context"} <= {t.name for t in offerings.tools}:
                    raise ValueError("The source inspection arm requires MCP paper and context")
                tools.append(READ_SOURCE)
        record["setup_seconds"] = time.monotonic() - record["start_monotonic"]
        await research(record, provider, base, tools, session, container, chunks)


async def bounded_job(
    record: Record, container: str, folder: Path, chunks: dict[int, str], *, shell_hint: str = ""
) -> None:
    remaining = record["start_monotonic"] + SPEC["choice"]["seconds"] - time.monotonic()
    try:
        async with asyncio.timeout(max(0.0, remaining)):
            await run_job(record, container, folder, chunks, shell_hint=shell_hint)
    except TimeoutError:
        record.setdefault("terminal_reason", "deadline")
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument(
        "--inspect-sources",
        action="store_true",
        help="Also offer a bounded native source reader in the MCP arm.",
    )
    args, _ = prepare(parser)
    verify_source_files(args.inputs)
    verify_embeddings(args.models, args.out)
    chunks = chunk_handles(args.index)
    with active_run(args.out):
        check_choice_prompt(args.out, args.inspect_sources)
        for job in plan("choice", args.model):
            job["choice_protocol"] = PROTOCOL
            if args.inspect_sources and job["arm"] == "mcp":
                job["inspect_sources"] = True
            with new_job(args.out, job) as record:
                if record is None:
                    continue
                with workspace(
                    "suite",
                    SPEC["image"],
                    ("none", BENCH),
                    args.inputs,
                    args.index,
                    args.models,
                    False,
                    trace_cli=True,
                ) as container:
                    trace = prepare_job(container)
                    try:
                        asyncio.run(bounded_job(record, container, args.out / job["id"], chunks))
                    finally:
                        try:
                            record["cli"] = observe_job(container, trace)
                        except (ValueError, OSError, subprocess.SubprocessError) as exc:
                            record["observation_error"] = str(exc)


if __name__ == "__main__":
    main()
