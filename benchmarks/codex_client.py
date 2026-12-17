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
import re
import shlex
import subprocess
import sys
import tempfile
import time
import uuid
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
RETRIEVE = re.compile(r"\bchatty retrieve\b")
HINT = "chatty skill --shell-hint --corpus demo > AGENTS.md && cat AGENTS.md >&2 && "


def run(
    image: str, task: str, condition: str, model: str, effort: str, timeout: int
) -> dict[str, Any]:
    name = f"chatty-codex-211-{uuid.uuid4().hex[:12]}"
    codex = (
        "codex exec --json --ephemeral --skip-git-repo-check --sandbox read-only "
        f"--model {shlex.quote(model)} -c model_reasoning_effort={shlex.quote(effort)} "
        "-c web_search=disabled -c approval_policy=never "
        "-c 'shell_environment_policy.exclude=[\"CODEX_API_KEY\"]' "
        '"$PROMPT"'
    )
    command = [
        "docker", "run", "--rm", "--name", name, "--cap-drop", "ALL",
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
        # Killing the docker CLI leaves the container, and its model requests, running.
        subprocess.run(["docker", "kill", name], capture_output=True)
        stdout, stderr = _text(error.stdout), _text(error.stderr) + "\n[timeout]"
        status = None
    return {
        "task": task,
        "condition": condition,
        "elapsed": round(time.monotonic() - start, 1),
        "exit": status,
        "events": _events(stdout),
        "stderr": stderr,
    }


def _text(output: str | bytes | None) -> str:
    return output.decode(errors="replace") if isinstance(output, bytes) else output or ""


def _events(stdout: str) -> list[dict[str, Any]]:
    events = []
    for line in stdout.split("\n"):
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # A timeout can cut the last event short.
    return events


def summarize(session: dict[str, Any]) -> dict[str, Any]:
    items = [e["item"] for e in session["events"] if e.get("type") == "item.completed"]
    started = [e["item"] for e in session["events"] if e.get("type") == "item.started"]
    commands = [i for i in items if i.get("type") == "command_execution"]
    answers = [i["text"] for i in items if i.get("phase") == "final_answer"]
    usage = [e["usage"] for e in session["events"] if e.get("type") == "turn.completed"]
    # A commentary message announces a plan. A command counts once it starts.
    actions = [
        i
        for i in started + items
        if i.get("type") == "command_execution" or i.get("phase") == "final_answer"
    ]
    first = min(actions, key=lambda i: _order(session["events"], i["id"]), default=None)
    return {
        "task": session["task"],
        "condition": session["condition"],
        "first_action": (first or {}).get("command") or ("answer" if first else None),
        "commands": [(c["command"], c.get("exit_code")) for c in commands],
        "retrieve_calls": sum(len(RETRIEVE.findall(c["command"])) for c in commands),
        "passages_returned": sum(_passages(c.get("aggregated_output", "")) for c in commands),
        "other_items": sorted({i["type"] for i in items} - {"command_execution", "agent_message", "reasoning"}),
        "answer": answers[-1] if answers else None,
        "elapsed": session["elapsed"],
        "exit": session["exit"],
        "usage": usage[-1] if usage else None,
    }  # fmt: skip


def _passages(output: str) -> int:
    """Count the passages in each `chatty retrieve --json` report in a command's output."""
    count, decoder = 0, json.JSONDecoder()
    for match in re.finditer(r'\{\s*"corpus"\s*:', output):
        try:
            report = decoder.raw_decode(output, match.start())[0]
        except json.JSONDecodeError:
            continue  # Codex can cut long output short.
        results = report.get("results")
        count += len(results) if isinstance(results, list) else 0
    return count


def _order(events: list[dict[str, Any]], item_id: str) -> int:
    return next(n for n, e in enumerate(events) if e.get("item", {}).get("id") == item_id)


def _write_private(path: Path, record: dict[str, Any]) -> None:
    """Publish complete JSON with owner-only permissions, even in an existing folder."""
    fd, name = tempfile.mkstemp(dir=path.parent)
    pending = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(record, stream, indent=1, ensure_ascii=False)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def _read_record(path: Path) -> dict[str, Any]:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise SystemExit(f"Cannot resume from invalid JSON in {path}.") from error
    if not isinstance(record, dict):
        raise SystemExit(f"Expected a JSON object in {path}.")
    return record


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
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    # A second driver must not launch the same paid session while the first runs.
    fd = os.open(args.output / ".run.lock", os.O_RDWR | os.O_CREAT, 0o600)
    with os.fdopen(fd, "r+b") as lock:
        try:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise SystemExit(f"Cannot lock {args.output}. It may already be in use.") from error
        _sessions(args)


def _sessions(args: argparse.Namespace) -> None:
    config = {
        "image": subprocess.run(
            ["docker", "image", "inspect", args.image, "--format", "{{.Id}}"],
            capture_output=True, text=True, check=True,
        ).stdout.strip(),
        "model": args.model,
        "effort": args.effort,
        "timeout": args.timeout,
    }  # fmt: skip
    manifest = args.output / "config.json"
    if manifest.exists():
        if _read_record(manifest) != config:
            raise SystemExit(f"{args.output} holds sessions from a different configuration.")
    elif any(args.output.glob("[0-9]*-*.json")):
        raise SystemExit(f"Cannot resume sessions without {manifest}.")
    else:
        _write_private(manifest, config)
    for number, (task, condition) in enumerate(SESSIONS, 1):
        path = args.output / f"{number}-{task}-{condition}.json"
        summary_path = path.with_suffix(".summary.json")
        if path.exists():
            session = _read_record(path)
            if (session.get("task"), session.get("condition")) != (task, condition):
                raise SystemExit(f"Session does not match {path}.")
            if (
                not isinstance(session.get("events"), list)
                or not {"exit", "elapsed"} <= session.keys()
            ):
                raise SystemExit(f"Incomplete session in {path}.")
        elif summary_path.exists():
            raise SystemExit(f"Cannot resume without the original session {path}.")
        else:
            session = run(config["image"], task, condition, args.model, args.effort, args.timeout)
            _write_private(path, session)
        summary = summarize(session)
        _write_private(summary_path, summary)
        print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
