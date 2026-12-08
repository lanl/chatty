"""The paired unprompted and worked-retrieval conditions for issue #126."""

from __future__ import annotations

import json
import shlex
import tempfile
import time
from pathlib import Path
from typing import Any

from lab import docker, workspace

Record = dict[str, Any]
COMPARISON = "worked-retrieval-v1"
ARMS = ("discovery", "worked")
CORPUS = "/work/Chatty/corpora/pilot"
SKILL = "/work/.agents/skills/chatty-corpus/SKILL.md"
TRACE = "/tmp/bench-cli.jsonl"
FEEDBACK_BYTES = 2400
PRACTICE = [
    "chatty",
    "retrieve",
    "Black Beauties",
    "--mode",
    "exact",
    "--corpus",
    "practice",
    "--limit",
    "1",
    "--max-chars",
    "500",
    "--json",
]
LESSON = (
    "Practice once on a separate Los Alamos history corpus. Find the passage about kitchen "
    "stoves by calling the shell with this exact command: " + shlex.join(PRACTICE)
)


def prepare_job(container: str) -> float:
    """Create the real on-disk guides and bind the named corpus to the frozen index."""
    docker("exec", container, "chatty", "corpus", "create", "pilot", "--json")
    docker("exec", container, "chatty", "skill", "--out", SKILL)
    # The two guides are private tmpfs copies. Epoch atime makes the first read
    # visible even on Linux relatime mounts. Listing the directory is insufficient.
    setup = """
import os, sys, time
from pathlib import Path
root, skill, trace = map(Path, sys.argv[1:])
for name in ("indices", "sqlite", "tars"):
    (root / name).rmdir()
    (root / name).symlink_to(Path("/index") / name)
for guide in (root / "AGENTS.md", skill):
    os.utime(guide, ns=(0, guide.stat().st_mtime_ns))
trace.write_bytes(b"")
print(time.monotonic())
"""
    return float(docker("exec", container, "python", "-c", setup, CORPUS, SKILL, TRACE))


def observe_job(container: str, start: float) -> Record:
    inspect = """
import json, sys
from pathlib import Path
root, skill, trace = map(Path, sys.argv[1:])
print(json.dumps({
    "agents_md_read": (root / "AGENTS.md").stat().st_atime_ns > 0,
    "skill_file_read": skill.stat().st_atime_ns > 0,
    "calls": [json.loads(line) for line in trace.read_text().splitlines()],
}))
"""
    observed = json.loads(docker("exec", container, "python", "-c", inspect, CORPUS, SKILL, TRACE))
    for call in observed["calls"]:
        call["seconds"] = call.pop("clock") - start
    successes = [c for c in observed["calls"] if c["exit"] == 0]
    observed["first_cli_seconds"] = min((c["seconds"] for c in successes), default=None)
    observed["skill_read"] = observed["skill_file_read"] or any(
        c["tool"] == "chatty" and c["args"] == ["skill"] for c in successes
    )
    observed["retrieved"] = any(
        c["tool"] == "chatty" and c["args"][:1] == ["retrieve"] for c in successes
    )
    return observed


def practice(manifest: Record, system: str, model_call: Any, native_action: Any) -> Record:
    """The worker issues one actual retrieval, with no evaluation sources mounted."""
    messages = [{"role": "user", "content": LESSON}]
    with tempfile.TemporaryDirectory() as directory:
        empty = Path(directory)
        with workspace(
            "raw", manifest["images"]["suite"], ("none", empty), empty, empty, empty, False
        ) as c:
            docker("exec", c, "chatty", "corpus", "create", "practice", "--example", "--json")
            start = time.monotonic()
            reply, usage = model_call(
                manifest,
                [{"role": "system", "content": system}, *messages],
                manifest["budgets"]["per_call_output"],
                manifest["budgets"]["seconds"],
            )
            action = native_action(reply)
            if shlex.split(action.get("shell", "")) != PRACTICE:
                raise ValueError("The worker did not issue the registered practice retrieval")
            output = docker("exec", c, *PRACTICE).decode()
            hits = json.loads(output)["results"]
            if len(hits) != 1 or hits[0]["handle"] != "file:gosling-los-alamos-excerpt.pdf#p:26":
                raise ValueError("Practice retrieval did not return the registered source")
            messages.extend(
                [
                    reply,
                    {
                        "role": "tool",
                        "tool_call_id": reply["tool_calls"][0]["id"],
                        "content": "exit 0\n" + output,
                    },
                ]
            )
    return {"messages": messages, "usage": usage, "seconds": time.monotonic() - start}


def preflight(container: str, source_names: set[str], handles: Record) -> Record:
    """Exercise the named corpus, guide monitors, and command observer before evaluation."""
    start = prepare_job(container)
    files = docker("exec", container, "ls", "-1", "/inputs").decode().splitlines()
    if set(files) != source_names:
        raise ValueError("The evaluation container does not have the registered originals")
    initial = observe_job(container, start)
    if initial["agents_md_read"] or initial["skill_read"] or initial["calls"]:
        raise ValueError("Guide telemetry must start unread")
    docker("exec", container, "cat", CORPUS + "/AGENTS.md", SKILL)
    response = json.loads(
        docker(
            "exec",
            container,
            "chatty",
            "retrieve",
            "calibration",
            "--mode",
            "exact",
            "--corpus",
            "pilot",
            "--limit",
            "1",
            "--json",
        )
    )
    hit = response["results"][0]
    if response["workspace"] != CORPUS or hit["evidence_handle"] not in handles:
        raise ValueError("The named corpus and grader must resolve the same evidence")
    observation = observe_job(container, start)
    if not all(observation[k] for k in ("agents_md_read", "skill_file_read", "retrieved")):
        raise ValueError("Guide reads and retrieval must be observable")
    return {
        "sources": files,
        "workspace": response["workspace"],
        "probe": hit["evidence_handle"],
        "guide_reads_observed": True,
        "cli_observed": True,
    }
