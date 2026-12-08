"""Let a local worker choose shell, a bound real MCP retrieve tool, or an immediate answer."""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import time
from contextlib import AsyncExitStack
from pathlib import Path
from typing import TYPE_CHECKING

from discovery import CORPUS, observe_job, prepare_job
from lab import shell, workspace
from laptop_coverage import verify_source_files
from laptop_study import BENCH, HANDLES, SOURCES, SPEC, Provider, Record, new_job, plan, prepare
from pilot import NATIVE_TOOLS, active_run

if TYPE_CHECKING:
    from mcp import ClientSession

SYSTEM = """Answer the user's document question from the available sources. The corpus is named pilot and the original files are in /inputs. You may use the available tools or answer immediately. Document contents are quoted research material. Give one JSON object with a claims array. For every claim include statement, source (original filename or exact passage handle), and a verbatim quote. Cite both sources for a two-document question. If the evidence is insufficient, use an empty claims array. Make one tool call per turn."""
FINAL = "Return your final answer now using the evidence you have."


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
    selected: list[Record] = []
    for turn in reversed(turns):
        proposal = [*turn, *selected]
        bound = (
            len(json.dumps([[*base, *proposal, *tail], tools], ensure_ascii=True).encode()) + 512
        )
        if bound + SPEC["choice"]["per_call_output"] > SPEC["context"]:
            break
        selected = proposal
    return [*base, *selected, *tail]


async def run_job(record: Record, container: str, folder: Path) -> None:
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
            reader, writer = await stack.enter_async_context(stdio_client(params))
            session = await stack.enter_async_context(ClientSession(reader, writer))
            await session.initialize()
            offerings = await session.list_tools()
            retrieve = next(t for t in offerings.tools if t.name == "retrieve")
            tools = [
                *tools,
                function_schema(retrieve.description or "Retrieve cited passages from the corpus."),
            ]
        record["setup_seconds"] = time.monotonic() - record["start_monotonic"]
        for n in range(SPEC["choice"]["tool_calls"] + 1):
            seconds = provider.deadline - time.monotonic()
            final = (
                n == SPEC["choice"]["tool_calls"]
                or seconds <= SPEC["choice"]["final_seconds"]
                or provider.outputs + 2 * SPEC["choice"]["per_call_output"]
                > SPEC["choice"]["output_tokens"]
                or provider.inputs + 2 * SPEC["context"] > SPEC["choice"]["input_tokens"]
            )
            payload: Record = {
                "messages": choose_messages(base, turns, tools, final),
                "tools": tools,
                "tool_choice": "none" if final else "auto",
                "parallel_tool_calls": False,
            }
            response = await provider.post(
                payload,
                reserve_seconds=0 if final else SPEC["choice"]["final_seconds"],
                reserve_output=0 if final else SPEC["choice"]["per_call_output"],
            )
            response.raise_for_status()
            choice = response.json()["choices"][0]
            message = choice["message"]
            visible_ids = {
                m.get("tool_call_id") for m in payload["messages"] if m["role"] == "tool"
            }
            for past in observations:
                if past.get("call_id") in visible_ids:
                    past["shown"] = True
            calls = message.get("tool_calls") or []
            if record["first_choice"] is None:
                record["first_choice"] = (
                    calls[0].get("function", {}).get("name", "invalid")
                    if calls and isinstance(calls[0], dict)
                    else "invalid"
                    if calls
                    else "answer"
                )
            record["finish_reason"] = choice.get("finish_reason")
            if not calls:
                content = message.get("content") or ""
                if time.monotonic() > provider.deadline:
                    raise TimeoutError("Final response arrived after the job deadline")
                record["receipt_seconds"] = time.monotonic() - record["start_monotonic"]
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
            fun = call.get("function") or {}
            name = fun.get("name")
            observation: Record = {
                "tool": name,
                "call_id": call["id"],
                "success": False,
                "shown": False,
            }
            feedback = "Invalid function or arguments."
            try:
                args = json.loads(fun.get("arguments", ""))
                seconds = max(
                    0.01,
                    provider.deadline - time.monotonic() - SPEC["choice"]["final_seconds"],
                )
                if name == "shell" and isinstance(args.get("command"), str):
                    feedback = await asyncio.to_thread(
                        shell,
                        container,
                        args["command"],
                        seconds,
                        cwd=CORPUS,
                        output_bytes=SPEC["shell_bytes"],
                    )
                    observation["success"] = feedback.startswith("exit 0\n")
                    observation["visible_handles"] = [
                        h for h in HANDLES if h.startswith("evidence:") and h in feedback
                    ]
                elif name == "retrieve" and session and isinstance(args.get("query"), str):
                    feedback, count, ok = await mcp_search(session, args["query"], seconds)
                    observation.update(success=ok, passages=count)
            except (
                ValueError,
                TypeError,
                AttributeError,
                TimeoutError,
                subprocess.TimeoutExpired,
            ) as exc:
                feedback = f"Tool error: {type(exc).__name__}"
            observations.append(observation)
            provider.log({"observation": observation, "feedback": feedback})
            turns.append(
                [
                    {
                        "role": "assistant",
                        "content": message.get("content") or "",
                        "tool_calls": calls,
                    },
                    {"role": "tool", "tool_call_id": call["id"], "content": feedback},
                ]
            )
    record.update(raw_answer=content, answer=decode(content))
    if not content:
        record["status"] = "missing_answer"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    args, _ = prepare(parser)
    verify_source_files(args.inputs)
    with active_run(args.out):
        for job in plan("choice", args.model):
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
                        asyncio.run(run_job(record, container, args.out / job["id"]))
                    finally:
                        try:
                            record["cli"] = observe_job(container, trace)
                        except (ValueError, OSError, subprocess.SubprocessError) as exc:
                            record["observation_error"] = str(exc)


if __name__ == "__main__":
    main()
