"""Run the four #211 sessions of Codex CLI against the installed Chatty demo.

Each session starts a fresh container from codex-client.Dockerfile. The worker
gets the question, the original PDFs in sources/ and the read-only demo corpus.
Codex runs its shell commands in its read-only sandbox without network access.
The hint condition writes the output of `chatty skill --shell-hint` to AGENTS.md.
Raw event streams go to a private folder. The script prints a per-session table.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

PROMPT = (
    "Answer the question from the documents in the demo corpus. The originals are in "
    "sources/. Cite the source and quote the supporting text verbatim.\n\nQuestion: {}"
)
TASKS = {
    "tennis": "How many tennis courts did the Ranch School have for recreation?",
    "price": "What was the exact purchase price in dollars of a Black Beauties stove?",
}
SESSIONS = [("tennis", "stock"), ("price", "hint"), ("price", "stock"), ("tennis", "hint")]
HINT = "chatty skill --shell-hint --corpus demo > AGENTS.md && cat AGENTS.md >&2 && "


def run(
    image: str, task: str, condition: str, model: str, effort: str, timeout: int
) -> dict[str, Any]:
    codex = (
        "codex exec --json --ephemeral --skip-git-repo-check --sandbox read-only "
        f"--model {model} -c model_reasoning_effort={effort} -c web_search=disabled -c approval_policy=never "
        "-c 'shell_environment_policy.exclude=[\"CODEX_API_KEY\"]' "
        '"$PROMPT"'
    )
    command = [
        "docker", "run", "--rm", "--cap-drop", "ALL",
        # Codex needs user namespaces for its own sandbox inside the container.
        "--security-opt", "seccomp=unconfined",
        "-e", "CODEX_API_KEY", "-e", f"PROMPT={PROMPT.format(TASKS[task])}",
        image, "sh", "-c", (HINT if condition == "hint" else "") + "exec " + codex,
    ]  # fmt: skip
    start = time.monotonic()
    try:
        done = subprocess.run(
            command, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout
        )
        stdout, stderr, status = done.stdout, done.stderr, done.returncode
    except subprocess.TimeoutExpired as error:
        stdout = error.stdout.decode() if isinstance(error.stdout, bytes) else error.stdout or ""
        stderr, status = "timeout", None
    return {
        "task": task,
        "condition": condition,
        "elapsed": round(time.monotonic() - start, 1),
        "exit": status,
        "events": [json.loads(line) for line in stdout.splitlines() if line.startswith("{")],
        "stderr": stderr,
    }


def summarize(session: dict[str, Any]) -> dict[str, Any]:
    items = [e["item"] for e in session["events"] if e.get("type") == "item.completed"]
    commands = [i for i in items if i.get("type") == "command_execution"]
    messages = [i["text"] for i in items if i.get("type") == "agent_message"]
    usage = [e["usage"] for e in session["events"] if e.get("type") == "turn.completed"]
    # A commentary message announces a plan; the first action is a command or the answer.
    actions = [
        i for i in items if i.get("type") == "command_execution" or i.get("phase") == "final_answer"
    ]
    first = actions[0] if actions else None
    return {
        "task": session["task"],
        "condition": session["condition"],
        "first_action": (first or {}).get("command") or ("answer" if first else None),
        "commands": [(c["command"], c.get("exit_code")) for c in commands],
        "chatty_calls": sum("chatty " in c["command"] for c in commands),
        "other_items": sorted({i["type"] for i in items} - {"command_execution", "agent_message", "reasoning"}),
        "answer": messages[-1] if messages else None,
        "elapsed": session["elapsed"],
        "exit": session["exit"],
        "usage": usage[-1] if usage else None,
    }  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="private folder for raw event streams")
    parser.add_argument("--image", default="chatty-codex-client:211")
    parser.add_argument("--model", required=True)
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()
    if not os.environ.get("CODEX_API_KEY"):
        raise SystemExit("Set CODEX_API_KEY to an API key for this study.")
    args.output.mkdir(parents=True, exist_ok=True)
    for number, (task, condition) in enumerate(SESSIONS, 1):
        path = args.output / f"{number}-{task}-{condition}.json"
        if path.exists():
            continue
        session = run(args.image, task, condition, args.model, args.effort, args.timeout)
        path.write_text(json.dumps(session, indent=1, ensure_ascii=False), encoding="utf-8")
        summary = summarize(session)
        (args.output / f"{number}-{task}-{condition}.summary.json").write_text(
            json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8"
        )
        print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
