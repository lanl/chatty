"""Expose bounded reads of the frozen source passages through Chatty's real MCP tools."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from chatty.corpora.evidence import parse_evidence_handle

if TYPE_CHECKING:
    from mcp import ClientSession

READ_SOURCE = {
    "type": "function",
    "function": {
        "name": "read_source",
        "description": "Read indexed passages in document order. Open a source by filename or exact search handle. For more text call again with its next_offset.",
        "parameters": {
            "type": "object",
            "properties": {
                "source": {"type": "string", "description": "Original filename or search handle."},
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Start at 0 by default.",
                },
            },
            "required": ["source"],
            "additionalProperties": False,
        },
    },
}


async def read_source(
    session: ClientSession,
    source: str,
    offset: int,
    seconds: float,
    handles: dict[str, Any],
    sources: dict[str, Any],
    limit: int,
) -> tuple[str, int, bool]:
    source_id = handles.get(source, {}).get("source")
    if source_id is None:
        matches = [
            k for k, v in sources.items() if Path(v["path"]).name == source.removeprefix("/inputs/")
        ]
        if len(matches) != 1:
            return "Unknown source. Use a listed filename or an exact search handle.", 0, False
        source_id = matches[0]
    chunks = sorted(
        (parsed[1], handle, info["text"])
        for handle, info in handles.items()
        if info["source"] == source_id and (parsed := parse_evidence_handle(handle)) is not None
    )
    total = sum(len(text) for _, _, text in chunks)
    if offset < 0 or offset >= total:
        return "Offset outside the indexed source.", 0, False
    if offset == 0 and 0 < len(chunks[0][2]) <= limit:
        tool = "paper"
        args = {"handle": source if source in handles else chunks[0][1], "max_chars": limit}
        expected = []
        used = 0
        for chunk in chunks:
            if used + len(chunk[2]) > limit:
                break
            expected.append(chunk)
            used += len(chunk[2])
        start = 0
    else:
        start = offset
        for chunk in chunks:
            if start < len(chunk[2]):
                break
            start -= len(chunk[2])
        ordinal, handle, text = chunk
        tool = "context"
        args = {"handle": handle, "ordinal": ordinal, "window": 0, "max_chars": len(text)}
        expected = [(ordinal, handle, text)]
    async with asyncio.timeout(seconds):
        result = await session.call_tool(tool, {"corpus": "pilot", **args})
    payload = result.structuredContent or {}
    live = payload.get("chunks", [])
    if result.isError:
        return (
            json.dumps(payload.get("error", "Source inspection failed."), ensure_ascii=False)[:500],
            0,
            False,
        )
    if [(c["chunk_ord"], c["evidence_handle"], c["text"]) for c in live] != expected:
        return "Source passages differ from the frozen index.", 0, False
    passages = [
        {
            "handle": c["evidence_handle"],
            "page": c["page"],
            "text": c["text"][start : start + limit],
        }
        for c in live
    ]
    end = offset + sum(len(p["text"]) for p in passages)
    visible = {
        "source": Path(sources[source_id]["path"]).name,
        "scope": "indexed passages",
        "next_offset": end if end < total else None,
        "passages": passages,
    }
    return json.dumps(visible, ensure_ascii=False), len(passages), True
