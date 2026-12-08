"""Reconstruct the earlier Gemma final prompts for a retrospective exact-evidence diagnosis."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from direct_search import fit_window
from evidence import normalized
from laptop_study import digest
from validate_pack import load_pack


def replay(run: Path, sealed: Path, audit: Path) -> dict[str, int]:
    manifest = json.loads((run / "manifest.json").read_bytes())
    if (
        digest((sealed / "commitments.json").read_bytes()) != manifest["grading_commitments_sha256"]
        or digest((run / "handles.json").read_bytes()) != manifest["handles_sha256"]
    ):
        raise ValueError("Unregistered references or passage map")
    _, _, keys = load_pack(sealed)
    handles = json.loads((run / "handles.json").read_bytes())
    grades = {j["id"]: j["outcome"] for j in json.loads(audit.read_bytes())["jobs"]}
    counts: Counter[str] = Counter()
    for job in manifest["jobs"]:
        if job["arm"] != "search":
            continue
        reqs = keys[job["task"]].get("claims")
        if not reqs:
            counts["absence_jobs"] += 1
            continue
        turns: list[list[dict[str, Any]]] = []
        last = None
        returned_hits = []
        final_hits = None
        for line in (run / job["id"] / "transcript.jsonl").read_text().splitlines():
            event = json.loads(line)
            if "messages" in event:
                base, tool = event["messages"], event["tool"]
            elif "request" in event:
                req = event["request"]
                final = req["tool_choice"] == "none"
                messages, window = fit_window(
                    base,
                    turns,
                    last,
                    final,
                    tool,
                    manifest["budgets"]["context_length"] - req["max_tokens"],
                )
                if window != req["window"]:
                    raise ValueError("Reconstructed window differs from the original")
                shown = [
                    h
                    for m in messages
                    if m["role"] == "tool"
                    for h in json.loads(m["content"])["passages"]
                ]
            elif "assistant" in event:
                message = event["assistant"]
                if not message.get("tool_calls") and message["content"]:
                    final_hits = shown
                    if event["finish"] == "length" and not final:
                        turns.append([message])
            elif "feedback" in event:
                if event.get("tool_success"):
                    returned_hits.extend(json.loads(event["feedback"])["passages"])
                    last = len(turns)
                    turns.append(
                        [
                            message,
                            {
                                "role": "tool",
                                "tool_call_id": message["tool_calls"][0]["id"],
                                "content": event["feedback"],
                            },
                        ]
                    )
                elif "tool_success" not in event:
                    turns.append([{"role": "user", "content": event["feedback"]}])
                else:
                    raise ValueError(
                        "The original registered search series had no failed executed queries"
                    )
        counts["factual_jobs"] += 1

        def contains_all(rows: list[dict[str, Any]], required: list[dict[str, Any]]) -> bool:
            return all(
                any(
                    h["source"] == r["source"]
                    and r["locator"] in handles[h["evidence_handle"]]["locators"]
                    and normalized(r["quote"]) in normalized(h["text"])
                    for h in rows
                )
                for r in required
            )

        counts["all_reference_quotes_in_returned_feedback"] += int(
            contains_all(returned_hits, reqs)
        )
        reached = contains_all(final_hits or [], reqs)
        counts["all_reference_quotes_in_final_prompt"] += int(reached)
        counts["verified_with_all_reference_quotes"] += int(
            reached and grades[job["id"]] == "correct"
        )
        index_rows = [
            {"evidence_handle": h, **v} for h, v in handles.items() if h.startswith("evidence:")
        ]
        counts["all_reference_quotes_in_index"] += int(contains_all(index_rows, reqs))
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("run", "sealed", "audit"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(replay(args.run, args.sealed, args.audit), indent=2))
