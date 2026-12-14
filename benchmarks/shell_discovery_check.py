"""Measure only a local model's first choice of shell command on the public demo.

Run from an empty scratch directory with a fresh Chatty 0.9.0 demo and a local
LM Studio model. Never pass model text to a shell. Only dispatch plain retrieval
requests for this fixture and record whether they surface the target evidence.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

BASE = "Run a shell command in the current research workspace and return its output."
HINT = (
    ' To search these documents, run chatty retrieve "SEARCH_TERMS" --corpus demo '
    "--mode exact --limit 1 --max-chars 1400 --json. Replace SEARCH_TERMS with words "
    "from the question."
)
SYSTEM = (
    "Answer the user's question from the documents in the demo corpus. "
    "The originals are in sources/. You may use the shell or answer immediately. "
    "Cite the source and quote the supporting text verbatim."
)
TASKS = [
    ("stoves", "What were the Black Beauties in Los Alamos housing?", "antiquated stoves"),
    (
        "tennis",
        "How many tennis courts did the Ranch School have for recreation?",
        "five tennis courts",
    ),
]


def dispatch(command: str, phrase: str) -> str:
    """Score a single, bounded retrieval request. No free-form commands run."""
    try:
        tokens = shlex.split(command)
    except ValueError:
        return "other"
    if tokens[:2] != ["chatty", "retrieve"]:
        return "other"
    args = tokens[2:]
    allowed = {"--corpus": "demo", "--mode": "exact", "--limit": "1", "--max-chars": "1400"}
    query = []
    seen = set()
    while args:
        token = args.pop(0)
        if token in seen:
            return "outside_template"
        if token == "--json":
            seen.add(token)
        elif token in allowed:
            if not args or args.pop(0) != allowed[token]:
                return "outside_template"
            seen.add(token)
        elif token.startswith("-"):
            return "outside_template"
        else:
            query.append(token)
    if seen != {*allowed, "--json"} or len(query) != 1:
        return "outside_template"
    result = subprocess.run(
        [sys.executable, "-m", "chatty.cli", *tokens[1:]],
        capture_output=True,
        timeout=10,
    )
    if result.returncode:
        return "cli_error"
    matches = json.loads(result.stdout)["results"]
    return "evidence" if any(phrase in row["text"] for row in matches) else "no_evidence"


def first_command(model: str, question: str, hint: bool) -> str:
    function = {
        "name": "shell",
        "description": BASE + (HINT if hint else ""),
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
            "additionalProperties": False,
        },
    }
    request = {
        "model": model,
        "temperature": 0.3,
        "max_tokens": 1024,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": question},
        ],
        "tools": [{"type": "function", "function": function}],
    }
    response = httpx.post(
        "http://127.0.0.1:1234/v1/chat/completions", json=request, timeout=60, trust_env=False
    )
    response.raise_for_status()
    message = response.json()["choices"][0]["message"]
    calls = message.get("tool_calls") or []
    if not calls or calls[0]["function"]["name"] != "shell":
        return ""
    command = json.loads(calls[0]["function"]["arguments"])["command"]
    if not isinstance(command, str):
        raise ValueError("Expected a command string")
    return command


def run(model: str, output: Path) -> None:
    with output.open("x", encoding="utf-8") as stream:
        for repeat in (1, 2):
            for task, question, phrase in TASKS:
                for hint in (False, True) if repeat == 1 else (True, False):
                    start = time.monotonic()
                    row: dict[str, Any] = {
                        "model": model,
                        "repeat": repeat,
                        "task": task,
                        "hint": hint,
                    }
                    try:
                        row["command"] = first_command(model, question, hint)
                        row["result"] = dispatch(row["command"], phrase)
                    except (
                        httpx.HTTPError,
                        ValueError,
                        KeyError,
                        IndexError,
                        TypeError,
                        subprocess.TimeoutExpired,
                    ) as exc:
                        row["result"] = type(exc).__name__
                    row["seconds"] = round(time.monotonic() - start, 2)
                    print(json.dumps(row), file=stream, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.model, args.output)
