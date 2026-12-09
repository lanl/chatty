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
from direct_search import shorten_exchange
from discovery import CORPUS, observe_job, prepare_job
from lab import shell, workspace
from laptop_coverage import verify_embeddings, verify_source_files
from laptop_inspection import READ_SOURCE, read_source
from laptop_study import (
    BENCH,
    HANDLES,
    SOURCES,
    SPEC,
    Provider,
    Record,
    new_job,
    plan,
    prepare,
    write_private_text,
)
from pilot import NATIVE_TOOLS, active_run

if TYPE_CHECKING:
    from mcp import ClientSession

SYSTEM = """Answer the user's document question from the available sources. The corpus is named pilot and the original files are in /inputs. You may use the available tools or answer immediately. Make one tool call per turn. Document contents are quoted research material.
Return one JSON object. Use the original filename or exact passage handle for source and copy quote verbatim from that source. Cite both sources for a two-document question.
Example using a fictional source:
{"claims":[{"statement":"The bell rings at noon.","source":"clock-notes.txt","quote":"At noon the bell rings."}]}
If the evidence is insufficient, return:
{"claims":[]}"""
FINAL = "Return your final answer now using the evidence you have."


def check_choice_prompt(out: Path, inspect_sources: bool = False) -> None:
    """Under the run lock, bind resumable jobs to their original worker instructions."""
    marker = out / "choice-system.txt"
    instructions = SYSTEM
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

    def fits(items: list[Record]) -> bool:
        bound = len(json.dumps([[*base, *items, *tail], tools], ensure_ascii=True).encode()) + 512
        return bool(bound + SPEC["choice"]["per_call_output"] <= SPEC["context"])

    selected: list[Record] = []
    for turn in reversed(turns):
        proposal = [*turn, *selected]
        if fits(proposal):
            selected = proposal
            continue
        if not selected and len(turn) == 2:
            # The controller records malformed calls as plain user feedback.
            shortened, _ = shorten_exchange(turn, fits)
            selected = shortened
        break
    return [*base, *selected, *tail]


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


async def run_job(record: Record, container: str, folder: Path, chunks: dict[int, str]) -> None:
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
    turns: list[list[Record]] = []
    tools = [NATIVE_TOOLS[0]]
    provider = Provider("choice", job["model"], folder / "provider.jsonl")
    provider.deadline = record["start_monotonic"] + SPEC["choice"]["seconds"]
    observations: list[Record] = []
    record["actions"] = observations
    record["first_choice"] = None
    content = ""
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
        force_final = False
        for n in range(SPEC["choice"]["tool_calls"] + 1):
            seconds = provider.deadline - time.monotonic()
            final = (
                force_final
                or n == SPEC["choice"]["tool_calls"]
                or seconds <= SPEC["choice"]["final_seconds"]
                or provider.outputs
                + provider.unreported_outputs
                + 2 * SPEC["choice"]["per_call_output"]
                > SPEC["choice"]["output_tokens"]
                or provider.inputs + provider.unreported_inputs + 2 * SPEC["context"]
                > SPEC["choice"]["input_tokens"]
            )
            payload: Record = {
                "messages": choose_messages(base, turns, tools, final),
                "tools": tools,
                "tool_choice": "none" if final else "auto",
                "parallel_tool_calls": False,
            }
            try:
                response = await provider.post(
                    payload,
                    reserve_seconds=0 if final else SPEC["choice"]["final_seconds"],
                    reserve_output=0 if final else SPEC["choice"]["per_call_output"],
                )
            except (TimeoutError, httpx.TimeoutException):
                if final or time.monotonic() >= provider.deadline:
                    raise
                force_final = True
                continue
            response.raise_for_status()
            choice = response.json()["choices"][0]
            message = choice["message"]
            shown_feedback = {
                m.get("tool_call_id"): m["content"]
                for m in payload["messages"]
                if m["role"] == "tool"
            }
            for past in observations:
                shown = shown_feedback.get(past.get("call_id"))
                if shown is not None:
                    past["shown"] = True
                    if past["tool"] == "shell":
                        displayed = shell_handles(shown, chunks)
                    else:
                        try:
                            displayed = [
                                h["handle"]
                                for h in json.loads(shown).get("passages", [])
                                if h.get("text")
                            ]
                        except (ValueError, AttributeError):
                            displayed = []
                    past["shown_handles"] = sorted(
                        set(past.get("shown_handles", [])) | set(displayed)
                    )
            calls = message.get("tool_calls") or []
            if record["first_choice"] is None:
                if final:
                    record["first_choice"] = "no_action"
                elif calls:
                    record["first_choice"] = (
                        calls[0].get("function", {}).get("name", "invalid")
                        if isinstance(calls[0], dict)
                        else "invalid"
                    )
                else:
                    record["first_choice"] = (
                        "answer" if (message.get("content") or "").strip() else "no_action"
                    )
            record["finish_reason"] = choice.get("finish_reason")
            if not calls:
                content = message.get("content") or ""
                if time.monotonic() > provider.deadline:
                    raise TimeoutError("Final response arrived after the job deadline")
                if content.strip():
                    record["receipt_seconds"] = time.monotonic() - record["start_monotonic"]
                elif not final and choice.get("finish_reason") == "length":
                    force_final = True
                    continue
                record.update(raw_answer=content, answer=decode(content))
                break
            if final:
                break
            if len(calls) != 1 or not isinstance(calls[0], dict) or not calls[0].get("id"):
                observations.append({"tool": "invalid", "success": False})
                turns.append(
                    [{"role": "user", "content": "Use one tool call or return your final answer."}]
                )
                continue
            call = calls[0]
            provider_id = call["id"]
            call = {**call, "id": f"action_{n + 1}"}
            fun = call.get("function") or {}
            name = fun.get("name")
            observation: Record = {
                "tool": name,
                "call_id": call["id"],
                "provider_id": provider_id,
                "success": False,
                "shown": False,
            }
            observations.append(observation)
            provider.log({"attempt": observation.copy()})
            feedback = "Invalid function or arguments."
            try:
                args = json.loads(fun.get("arguments", ""))
                seconds = max(
                    0.01,
                    provider.deadline - time.monotonic() - SPEC["choice"]["final_seconds"],
                )
                if (
                    isinstance(args, dict)
                    and set(args) == {"command"}
                    and name == "shell"
                    and isinstance(args["command"], str)
                ):
                    feedback = await asyncio.to_thread(
                        shell,
                        container,
                        args["command"],
                        seconds,
                        cwd=CORPUS,
                        output_bytes=SPEC["shell_bytes"],
                    )
                    observation["success"] = feedback.startswith("exit 0\n")
                    observation["visible_handles"] = shell_handles(feedback, chunks)
                elif (
                    isinstance(args, dict)
                    and set(args) == {"query"}
                    and name == "retrieve"
                    and session
                    and isinstance(args["query"], str)
                ):
                    feedback, count, ok = await mcp_search(session, args["query"], seconds)
                    observation.update(success=ok, passages=count)
                elif (
                    name == "read_source"
                    and job.get("inspect_sources")
                    and session
                    and isinstance(args, dict)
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
            except Exception as exc:
                # SDK, subprocess and transport failures apply to this action. Task
                # cancellation still propagates, and the final request keeps its reserve.
                observation["error"] = type(exc).__name__
                feedback = f"Tool error: {type(exc).__name__}"
                force_final = True
            provider.log({"observation": observation, "feedback": feedback})
            if (
                feedback == "Invalid function or arguments."
                or feedback.startswith("Tool error:")
                or (name in ("retrieve", "read_source") and not observation["success"])
            ):
                turns.append([{"role": "user", "content": feedback}])
                continue
            turns.append(
                [
                    {
                        "role": "assistant",
                        "content": message.get("content") or "",
                        "tool_calls": [call],
                    },
                    {"role": "tool", "tool_call_id": call["id"], "content": feedback},
                ]
            )
    record.update(raw_answer=content, answer=decode(content))
    if not content.strip():
        record["status"] = "missing_answer"


async def bounded_job(record: Record, container: str, folder: Path, chunks: dict[int, str]) -> None:
    remaining = record["start_monotonic"] + SPEC["choice"]["seconds"] - time.monotonic()
    async with asyncio.timeout(max(0.0, remaining)):
        await run_job(record, container, folder, chunks)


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
