"""Describe citations the registered pilot scorer could not grade."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from functools import cache
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

from evidence import normalized
from validate_pack import PACK, ROOT, read


@cache
def source_text(path: Path) -> tuple[str, ...]:
    if path.suffix == ".pdf":
        text = subprocess.check_output(["pdftotext", "-layout", str(path), "-"], encoding="utf-8")
        return (normalized(text),)
    text = path.read_text("utf-8")
    if path.suffix == ".xml":
        # Check literal markup as well as decoded JATS text across inline elements.
        parts = list(ElementTree.fromstring(text).itertext())
        return tuple(normalized(s) for s in (text, "".join(parts), " ".join(parts)))
    return (normalized(text),)


def claim_lists(value: Any) -> list[dict[str, Any]]:
    claims = []
    if isinstance(value, list):
        for item in value:
            claims.extend(claim_lists(item))
    if isinstance(value, dict):
        for name, item in value.items():
            if name == "claims" and isinstance(item, list):
                claims.extend(
                    c for c in item if isinstance(c, dict) and ("source" in c or "locator" in c)
                )
            else:
                claims.extend(claim_lists(item))
    return claims


def actions(path: Path) -> dict[str, int | bool]:
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    turns = [row["action"] for row in rows if "action" in row]
    feedback = [row["feedback"] for row in rows if "feedback" in row]
    return {
        "actions": len(turns),
        "empty_or_unparsed_actions": sum(not action for action in turns),
        "invalid_actions": sum(
            message.startswith(("Invalid action.", "Call exactly one shell or submit tool"))
            for message in feedback
        ),
        "shell_executed": any(message.startswith("exit ") for message in feedback),
        "receipt_recorded": any(path.parent.glob("receipt-*.json")),
    }


def describe(series: Path) -> dict[str, Any]:
    manifest = read(series / "run/manifest.json")
    scores = read(series / "scores.json")
    names: dict[str, Path] = {}
    for source in read(PACK / "sources.json"):
        path = ROOT / source["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["source_hashes"].get(
            source["id"]
        ):
            raise ValueError(f"The public source differs from the registration: {path.name}")
        for name in (source["id"], path.name, "/inputs/" + path.name, *source.get("aliases", [])):
            if name in names and names[name] != path:
                raise ValueError(f"Ambiguous public source alias: {name}")
            names[name] = path

    totals: dict[str, Counter[str]] = {"raw": Counter(), "suite": Counter()}
    receipts = []
    action_counts = {}
    for job in scores["jobs"]:
        action_counts[job["id"]] = actions(series / "run" / job["id"] / "transcript.jsonl")
        counts = totals[job["arm"]]
        for sequence, event in enumerate(job["events"], 1):
            receipt = read(series / "run" / job["id"] / f"receipt-{sequence:04d}.json")
            try:
                answer = json.loads(receipt["answer"])
            except (ValueError, RecursionError):
                answer = None
            status = answer.get("status") if isinstance(answer, dict) else None
            if not isinstance(answer, dict):
                envelope = "unreadable_or_non_object"
            elif answer.get("task") != job["task"]:
                envelope = "missing_or_wrong_task"
            elif status not in ("answer", "not_found", "collection"):
                envelope = "missing_or_wrong_status"
            else:
                envelope = "recognized_task_and_status"
            counts[envelope] += 1
            if envelope == "unreadable_or_non_object" and all(
                f'"{field}"' in receipt["answer"]
                for field in ("claims", "source", "quote", "locator")
            ):
                counts["unreadable_with_citation_fields"] += 1

            details = []
            if not event["claims"]:
                for claim in claim_lists(answer):
                    source, quote = claim.get("source"), claim.get("quote")
                    original = names.get(source) if isinstance(source, str) else None
                    if original is None:
                        result = "unresolved_source"
                    elif not isinstance(quote, str) or not normalized(quote):
                        result = "missing_quote"
                    elif any(normalized(quote) in text for text in source_text(original)):
                        result = "quote_found_in_source"
                    else:
                        result = "quote_absent_from_source_text"
                    counts[result] += 1
                    details.append(result)
            receipts.append(
                {
                    "job": job["id"],
                    "receipt": sequence,
                    "envelope": envelope,
                    "ungraded_citations": details,
                }
            )
    return {"per_arm": totals, "receipts": receipts, "actions": action_counts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", type=Path)
    print(json.dumps(describe(parser.parse_args().series), indent=2))
