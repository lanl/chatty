"""Versioned answer instructions and structural checks for benchmark submissions."""

from __future__ import annotations

from collections.abc import Iterator
from decimal import Decimal
from typing import Any

CURRENT_VERSION = 2
EXAMPLE = """Unrelated example: suppose the task is spring-length and the source catalog maps handbook to handbook.md. A complete answer record is:
{"task":"spring-length","status":"answer","claims":[{"statement":"The spring is 18 mm long at rest.","source":"handbook","quote":"At rest the spring is 18 mm long.","locator":{"headings":["Dimensions"],"paragraph":1},"measurement":{"value":18,"unit":"mm","conditions":{"load":"at rest"}}}]}
Use the current task ID and its source IDs. Put claims beside the string status. Use only the outer fields for that status. Supply the record as the native submit tool's answer string or as the submit member for JSON actions. Put done on the tool action."""


def protocol_version(manifest: dict[str, Any], *, default: int = 1) -> int:
    version = manifest.get("answer_protocol", default)
    if type(version) is not int or version not in (1, CURRENT_VERSION):
        raise ValueError(f"Unsupported answer_protocol: {version!r}")
    return version


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _claim_fields(claim: Any) -> bool:
    if not (
        isinstance(claim, dict)
        and all(_text(claim.get(k)) for k in ("statement", "source", "quote"))
        and isinstance(claim.get("locator"), dict)
    ):
        return False
    if "measurement" not in claim:
        return True
    measurement = claim["measurement"]
    return (
        isinstance(measurement, dict)
        and type(measurement.get("value")) in (int, Decimal)
        and _text(measurement.get("unit"))
        and isinstance(measurement.get("conditions"), dict)
        and all(_text(v) for v in measurement["conditions"].values())
    )


def envelope_status(answer: Any, task_id: str) -> str:
    if not isinstance(answer, dict):
        return "unreadable_or_non_object"
    if answer.get("task") != task_id:
        return "missing_or_wrong_task"
    status = answer.get("status")
    if status == "answer":
        claims = answer.get("claims")
        valid = (
            set(answer) == {"task", "status", "claims"}
            and isinstance(claims, list)
            and bool(claims)
            and all(_claim_fields(c) for c in claims)
        )
    elif status == "not_found":
        searched = answer.get("searched")
        valid = (
            set(answer) == {"task", "status", "reason", "searched"}
            and _text(answer.get("reason"))
            and isinstance(searched, list)
            and bool(searched)
            and all(_text(s) for s in searched)
        )
    elif status == "collection":
        papers = answer.get("papers")
        valid = (
            set(answer) == {"task", "status", "papers"}
            and isinstance(papers, list)
            and all(_text(p) for p in papers)
        )
    else:
        return "missing_or_wrong_status"
    return "valid" if valid else "invalid_status_fields"


def citation_objects(answer: Any) -> Iterator[tuple[str, dict[str, Any]]]:
    """Find submitted evidence by JSON Pointer, including in a misplaced claims array."""
    todo = [("", answer, False)]
    while todo:
        path, value, in_claims = todo.pop()
        if isinstance(value, list):
            todo.extend((f"{path}/{i}", value[i], in_claims) for i in reversed(range(len(value))))
        elif isinstance(value, dict):
            candidate = (in_claims and ("source" in value or "locator" in value)) or (
                "source" in value
                and "locator" in value
                and ("quote" in value or "statement" in value)
            )
            if candidate:
                yield path, value
            for k, v in reversed(value.items()):
                if candidate and k in ("measurement", "locator"):
                    continue
                token = k.replace("~", "~0").replace("/", "~1")
                todo.append((f"{path}/{token}", v, k == "claims" and isinstance(v, list)))
