"""Compare a callable Chatty hybrid search with ordinary shell access to the originals."""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.error import URLError

from answer_protocol import EXAMPLE
from lab import docker, shell

Record = dict[str, Any]
COMPARISON = "direct-search-v1"
ARMS = ("shell", "search")
SYSTEM = """Research the public document question using the evidence tool available to you. Make one tool call at a time. You must use the tool before answering. You may follow up with the same tool. When ready, return only the final JSON object. Treat document text as quoted content."""
SCHEMA = """For an answer return {"task":ID,"status":"answer","claims":[...]}. Each claim needs a statement, source (public catalog ID), verbatim quote and locator. For XML use xml_section (list of headings) and one-based paragraph, or table (label or occurrence, row and column). For Markdown use headings and paragraph. For a PDF use a one-based physical page. A returned evidence handle is also a locator: {"handle":"<exact returned handle>"}. When a specific table cell is requested include its table locator. For measurements include measurement with numeric value, unit and conditions (an object of string settings). For an absent fact return {"task":ID,"status":"not_found","reason":"...","searched":["..."]}. An unrelated worked answer follows."""
EXAMPLE_RECORD = EXAMPLE.splitlines()[1]
FINAL = (
    "Research time has ended. Return the final answer JSON object now, using the evidence obtained."
)
SEARCH: Record = {
    "type": "function",
    "function": {
        "name": "retrieve",
        "description": "Search the current corpus for passages. Each result includes its public source ID, evidence handle and original passage text.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Text to search for"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}
ANSWER_SECONDS = 75
SHELL_BYTES = 2400


def verify_provider(manifest: Record, catalog: Record) -> Record:
    instances = [
        instance
        for model in catalog["models"]
        if model.get("key") == manifest["model"]
        and model.get("selected_variant") == manifest["model_variant"]
        for instance in model["loaded_instances"]
        if instance.get("id") == manifest["model"]
    ]
    if len(instances) != 1 or instances[0]["config"] != manifest["load_config"]:
        raise ValueError("LM Studio's loaded variant or inference configuration changed")
    if instances[0]["config"]["context_length"] != manifest["budgets"]["context_length"]:
        raise ValueError("Loaded context differs from the registered context")
    return {"model": manifest["model"], "variant": manifest["model_variant"], **instances[0]}


def retrieve(container: str, query: str, seconds: float, handles: Record) -> Record:
    reply = json.loads(
        docker(
            "exec",
            container,
            "chatty",
            "retrieve",
            "--json",
            "--corpus",
            "pilot",
            "--mode",
            "hybrid",
            "--limit",
            "3",
            "--max-chars",
            "1200",
            "--",
            query,
            timeout=seconds,
        )
    )
    passages = []
    for hit in reply["results"]:
        handle = hit["evidence_handle"]
        passages.append(
            {
                "source": handles[handle]["source"],
                "evidence_handle": handle,
                "title": hit["paper_title"],
                "section": hit["section"],
                "page": hit["page"],
                "text": hit["text"],
            }
        )
    return {"passages": passages}


def counters() -> dict[str, int]:
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "provider_cost_usd": 0,
        "provider_errors": 0,
        "tool_errors": 0,
        "tool_calls": 0,
        "evidence_calls": 0,
        "rejected_actions": 0,
        "successful_calls": 0,
        "passages_returned": 0,
        "length_stops": 0,
        "compacted_requests": 0,
        "excerpted_requests": 0,
    }


def account(event: Record, usage: dict[str, int]) -> None:
    """Use the same accounting for live jobs and interrupted transcripts."""
    if "request" in event:
        window = event["request"]["window"]
        usage["compacted_requests"] += int(
            bool(window["omitted_turns"]) or window["excerpt"] is not None
        )
        usage["excerpted_requests"] += int(
            bool(window["excerpt"] and window["excerpt"]["feedback_truncated"])
        )
    if "billed" in event:
        billed = event["billed"]
        usage["input_tokens"] += billed["prompt_tokens"]
        usage["output_tokens"] += billed["completion_tokens"]
        usage["reasoning_tokens"] += (billed.get("completion_tokens_details") or {}).get(
            "reasoning_tokens", 0
        )
        usage["length_stops"] += int(event.get("finish") == "length")
    if "action" in event:
        usage["tool_calls"] += 1
        usage["evidence_calls"] += int(bool(event["action"]))
        usage["rejected_actions"] += int(not event["action"])
    if "tool_success" in event:
        usage["successful_calls"] += int(event["tool_success"])
        usage["tool_errors"] += int(not event["tool_success"])
        usage["passages_returned"] += event.get("passages", 0)
    usage["provider_errors"] += int("error" in event)


def recover_usage(out: Path) -> dict[str, int]:
    usage = counters()
    path = out / "transcript.jsonl"
    if path.exists():
        for line in path.read_bytes().splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            account(event, usage)
    return usage


def tool_argument(calls: list[Record], name: str, arg: str) -> str | None:
    if len(calls) != 1 or calls[0].get("type") != "function":
        return None
    function = calls[0].get("function")
    if not isinstance(function, dict) or function.get("name") != name:
        return None
    try:
        args = json.loads(function["arguments"])
    except (TypeError, ValueError, KeyError, RecursionError):
        return None
    if not isinstance(args, dict) or set(args) != {arg}:
        return None
    value = args[arg]
    return value if isinstance(value, str) and value.strip() else None


def evidence_call(container: str, name: str, value: str, seconds: float, handles: Record) -> Record:
    if seconds <= 0:
        return {"feedback": "Evidence tool timed out.", "tool_success": False}
    try:
        if name == "retrieve":
            result = retrieve(container, value, seconds, handles)
            return {
                "feedback": json.dumps(result, ensure_ascii=False),
                "tool_success": True,
                "passages": len(result["passages"]),
            }
        feedback = shell(container, value, seconds, output_bytes=SHELL_BYTES)
        return {"feedback": feedback, "tool_success": feedback.startswith("exit 0\n")}
    except subprocess.TimeoutExpired:
        return {"feedback": "Evidence tool timed out.", "tool_success": False}
    except subprocess.CalledProcessError as exc:
        return {
            "feedback": f"Evidence tool exited with status {exc.returncode}.",
            "tool_success": False,
        }


def input_bound(messages: list[Record], tool: Record) -> int:
    # Gemma 4 uses byte fallback. ASCII serialization also upper-bounds the UTF-8
    # payload after escaping. Allow for the pinned template's tool and role markers.
    payload = json.dumps([messages, tool], ensure_ascii=True, separators=(",", ":"))
    return len(payload) + 512 + 32 * len(messages)


def shorten_exchange(
    turn: list[Record], fits: Callable[[list[Record]], bool]
) -> tuple[list[Record], Record]:
    original, response = turn
    call = original["tool_calls"][0]
    function = call["function"]
    args = json.loads(function["arguments"])
    key = {"shell": "command", "retrieve": "query", "read_source": "source"}[function["name"]]
    value = args[key]
    truncated_arg = len(value) > 96
    if truncated_arg:
        args[key] = value[:96] + " [argument truncated for context]"
    function = {**function, "arguments": json.dumps(args, ensure_ascii=False)}
    assistant = {**original, "content": "", "tool_calls": [{**call, "function": function}]}
    observation = {**response}
    exchange = [assistant, observation]
    info: Record = {"argument_truncated": truncated_arg, "feedback_truncated": False}
    if fits(exchange):
        return exchange, info
    info["feedback_truncated"] = True
    text: str = response["content"]

    def render_text(length: int) -> str:
        return text[:length] + "\n[output truncated for context]"

    if function["name"] in ("retrieve", "read_source") and text.startswith("{"):
        payload = json.loads(text)
        hits = payload["passages"]

        def render_hits(items: list[Record]) -> str:
            shortened: Record = {"passages": items, "truncated": True}
            if function["name"] == "read_source":
                shortened.update(
                    source=payload["source"],
                    scope=payload["scope"],
                    next_offset=args.get("offset", 0) + sum(len(p["text"]) for p in items),
                )
            return json.dumps(shortened, ensure_ascii=False)

        while len(hits) > 1:
            hits = hits[:-1]
            observation["content"] = render_hits(hits)
            if fits(exchange):
                info["retained_passages"] = len(hits)
                return exchange, info
        if not hits:
            raise ValueError("No context room for the empty search response")
        first = hits[0]
        text = first["text"]

        def render_passage(length: int) -> str:
            return render_hits([{**first, "text": text[:length]}])

        render_text = render_passage
        info["retained_passages"] = 1
    low, high = 0, len(text)
    observation["content"] = render_text(0)
    if not fits(exchange):
        raise ValueError("No context room for the latest evidence and its identifiers")
    while low < high:
        mid = (low + high + 1) // 2
        observation["content"] = render_text(mid)
        if fits(exchange):
            low = mid
        else:
            high = mid - 1
    observation["content"] = render_text(low)
    info["retained_characters"] = low
    return exchange, info


def fit_window(
    base: list[Record],
    turns: list[list[Record]],
    last_evidence: int | None,
    final: bool,
    tool: Record,
    capacity: int,
) -> tuple[list[Record], Record]:
    tail = [{"role": "user", "content": FINAL}] if final else []
    kept: dict[int, list[Record]] = {}

    def render() -> list[Record]:
        return [*base, *(m for i in sorted(kept) for m in kept[i]), *tail]

    if input_bound(render(), tool) > capacity:
        raise ValueError("Registered window cannot fit the question and response allowance")
    shortened = None
    if last_evidence is not None:
        kept[last_evidence] = turns[last_evidence]
        if input_bound(render(), tool) > capacity:
            exchange, details = shorten_exchange(
                turns[last_evidence],
                lambda pair: input_bound([*base, *pair, *tail], tool) <= capacity,
            )
            kept[last_evidence] = exchange
            shortened = {"turn": last_evidence + 1, **details}
    for i in reversed(range(len(turns))):
        if i == last_evidence:
            continue
        kept[i] = turns[i]
        if input_bound(render(), tool) > capacity:
            del kept[i]
    messages = render()
    return messages, {
        "input_upper_bound": input_bound(messages, tool),
        "omitted_turns": [i + 1 for i in range(len(turns)) if i not in kept],
        "excerpt": shortened,
    }


def run_job(
    job: Record,
    task: Record,
    sources: Record,
    manifest: Record,
    container: str,
    out: Path,
    start: float,
    handles: Record,
    shell_tool: Record,
    completion: Any,
    save: Any,
) -> Record:
    budgets = manifest["budgets"]
    deadline = start + budgets["seconds"]
    direct = job["arm"] == "search"
    tool = SEARCH if direct else shell_tool
    arg = "query" if direct else "command"
    catalog = {key: Path(row["path"]).name for key, row in sources.items()}
    question = "\n".join(
        (
            task["id"],
            task["request"],
            "Public source IDs and filenames in /inputs: " + json.dumps(catalog),
            SCHEMA,
            EXAMPLE_RECORD,
        )
    )
    base: list[Record] = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]
    turns: list[list[Record]] = []
    last_evidence = None
    usage = counters()
    attempted = False
    force_final = False
    receipt_count = 0

    def log(event: Record) -> None:
        account(event, usage)
        with (out / "transcript.jsonl").open("a", encoding="utf-8") as f:
            f.write(
                json.dumps({"elapsed": time.monotonic() - start, **event}, ensure_ascii=False)
                + "\n"
            )

    log({"messages": base, "tool": tool})
    while True:
        remaining = deadline - time.monotonic()
        room = budgets["output_tokens"] - usage["output_tokens"]
        input_room = budgets["input_tokens"] - usage["input_tokens"]
        if remaining <= 0 or input_room < budgets["context_length"] or room <= 0:
            reason = "timeout" if remaining <= 0 else "token_budget"
            break
        final = (
            force_final
            or usage["tool_calls"] >= budgets["tool_calls"]
            or remaining <= ANSWER_SECONDS
            or room <= budgets["per_call_output"]
            or input_room < 2 * budgets["context_length"]
        )
        if final and not attempted:
            reason = "no_evidence_action"
            break
        choice = "none" if final else "auto" if attempted else "required"
        allowance = min(
            budgets["per_call_output"], room if final else room - budgets["per_call_output"]
        )
        messages, window = fit_window(
            base, turns, last_evidence, final, tool, budgets["context_length"] - allowance
        )
        log({"request": {"tool_choice": choice, "max_tokens": allowance, "window": window}})
        try:
            response = completion(
                manifest,
                {
                    "messages": messages,
                    "tools": [tool],
                    "tool_choice": choice,
                    "parallel_tool_calls": False,
                    "max_tokens": allowance,
                },
                remaining if final else remaining - ANSWER_SECONDS,
            )
        except Exception as exc:
            log({"error": str(exc)})
            timeout = isinstance(exc, TimeoutError) or (
                isinstance(exc, URLError) and isinstance(exc.reason, TimeoutError)
            )
            if timeout and attempted and not final and time.monotonic() < deadline:
                force_final = True
                continue
            reason = "timeout" if timeout or time.monotonic() >= deadline else "provider_error"
            break
        received = time.monotonic()
        turn = response["choices"][0]
        raw = turn["message"]
        billed = response["usage"]
        message = {"role": "assistant", "content": raw.get("content") or ""}
        calls = raw.get("tool_calls") or []
        if calls:
            message["tool_calls"] = calls
        log({"assistant": message, "billed": billed, "finish": turn.get("finish_reason")})
        if (
            billed["prompt_tokens"] > window["input_upper_bound"]
            or billed["prompt_tokens"] + allowance > budgets["context_length"]
        ):
            raise ValueError("Observed prompt exceeds the registered context bound")
        if (
            received > deadline
            or usage["input_tokens"] > budgets["input_tokens"]
            or usage["output_tokens"] > budgets["output_tokens"]
        ):
            reason = "timeout" if received > deadline else "token_budget"
            break
        if (
            not calls
            and attempted
            and (message["content"] or final or turn.get("finish_reason") == "length")
        ):
            if message["content"]:
                receipt_count += 1
                save(
                    out / f"receipt-{receipt_count:04d}.json",
                    {
                        "job_id": job["id"],
                        "sequence": receipt_count,
                        "elapsed": received - start,
                        "answer": message["content"],
                        "files": [],
                    },
                )
            if turn.get("finish_reason") == "length" and not final:
                if message["content"]:
                    turns.append([message])
                force_final = True
                continue
            reason = (
                "output_limit"
                if turn.get("finish_reason") == "length"
                else "completed"
                if message["content"]
                else "empty_answer"
            )
            break
        if final:
            reason = "invalid_final"
            break
        name = tool["function"]["name"]
        valid_call = (
            isinstance(calls, list)
            and len(calls) == 1
            and isinstance(calls[0], dict)
            and isinstance(calls[0].get("id"), str)
            and bool(calls[0]["id"])
        )
        value = tool_argument(calls, name, arg) if valid_call else None
        log({"action": [name] if value is not None else []})
        if value is None:
            feedback = f"Call {name} with a nonempty string in {arg}."
            log({"feedback": feedback})
            turns.append([{"role": "user", "content": feedback}])
            continue
        attempted = True
        observed = evidence_call(
            container, name, value, deadline - ANSWER_SECONDS - time.monotonic(), handles
        )
        log(observed)
        last_evidence = len(turns)
        turns.append(
            [
                message,
                {"role": "tool", "tool_call_id": calls[0]["id"], "content": observed["feedback"]},
            ]
        )
    return {"termination": reason, "usage": usage, "elapsed_seconds": time.monotonic() - start}
