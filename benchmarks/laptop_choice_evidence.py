"""Fit and audit the evidence actually sent by the voluntary tool-choice worker."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from xml.etree import ElementTree

from direct_search import shorten_exchange
from laptop_study import BENCH, HANDLES, SOURCES, Record, request_input_bound

PROTOCOL = "serial-retrieve-evidence-final-v3"
FINAL_PREFIX = (
    "Research is finished. Answer the original question using the quoted tool results below. "
    "Copy each quote from its cited source. Include only claims supported by the evidence. "
    "The JSON array contains data, including the arguments and output of each tool.\n"
)
CLAIMS_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "cited_answer",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "claims": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            key: {"type": "string"} for key in ("statement", "source", "quote")
                        },
                        "required": ["statement", "source", "quote"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["claims"],
            "additionalProperties": False,
        },
    },
}


def request_evidence(request: Record) -> list[Record]:
    """Recover command/output pairs from the fitted request, including historical native turns."""
    messages = request["messages"]
    if (
        request.get("response_format") == CLAIMS_FORMAT
        and messages[-1]["role"] == "user"
        and messages[-1]["content"].startswith(FINAL_PREFIX)
    ):
        return list(json.loads(messages[-1]["content"][len(FINAL_PREFIX) :]))
    calls = {}
    evidence = []
    for msg in messages:
        for call in msg.get("tool_calls", []):
            calls[call["id"]] = call["function"]
        if msg["role"] == "tool":
            call_id = msg["tool_call_id"]
            function = calls.get(call_id, {})
            evidence.append(
                {
                    "id": call_id,
                    "tool": function.get("name"),
                    "arguments": function.get("arguments", ""),
                    "output": msg["content"],
                }
            )
    return evidence


def final_request(base: list[Record], turns: list[list[Record]], capacity: int) -> Record:
    """Share the available input across actions, fitting the fully serialized schema request."""
    exchanges = [turn for turn in turns if len(turn) == 2 and turn[1]["role"] == "tool"]

    def render(items: list[list[Record]]) -> Record:
        evidence = request_evidence({"messages": [msg for turn in items for msg in turn]})
        data = json.dumps(evidence, ensure_ascii=False, separators=(",", ":"))
        return {
            "messages": [*base, {"role": "user", "content": FINAL_PREFIX + data}],
            "response_format": CLAIMS_FORMAT,
        }

    return fit_evidence(exchanges, render, capacity)


def fit_evidence(
    exchanges: list[list[Record]], render: Callable[[list[list[Record]]], Record], capacity: int
) -> Record:
    full = render(exchanges)
    if request_input_bound(full) <= capacity:
        return full

    # First give each call room for its highest-ranked passage or shell output.
    # Fill remaining space with more of the original text, newest calls first.
    retained: dict[int, list[Record]] = {}

    def body_with(index: int, turn: list[Record]) -> Record:
        items = {**retained, index: turn}
        return render([items[i] for i in sorted(items)])

    order = list(reversed(range(len(exchanges))))
    for fair_share in (True, False):
        for n, index in enumerate(order):
            limit = capacity
            if fair_share:
                used = request_input_bound(render(list(retained.values())))
                limit = used + (capacity - used) // (len(order) - n)

            def fits(turn: list[Record], i: int = index, cap: int = limit) -> bool:
                return request_input_bound(body_with(i, turn)) <= cap

            turn = exchanges[index]
            if not fits(turn):
                if len(turn) != 2:
                    continue
                try:
                    turn, _ = shorten_exchange(turn, fits)
                except ValueError:
                    continue
            retained[index] = turn
    return render([retained[i] for i in sorted(retained)])


def has_source_output(item: Record) -> bool:
    if item["tool"] == "shell":
        status, _, text = item["output"].partition("\n")
        return status == "exit 0" and bool(text.strip())
    if item["tool"] in {"retrieve", "read_source"}:
        return any(p["text"].strip() for p in json.loads(item["output"])["passages"])
    return False


def displayed_handles(item: Record) -> list[str]:
    if item["tool"] not in {"retrieve", "read_source"}:
        return []
    return [p["handle"] for p in json.loads(item["output"])["passages"] if p.get("text")]


def contains_quote(text: str, quote: str) -> bool:
    return " ".join(quote.split()) in " ".join(text.split())


def shell_output_contains(output: str, quote: str) -> bool:
    if contains_quote(output, quote):
        return True
    # The shell byte limit can cut off the JSON report after a complete
    # passage. Decode individual string tokens without joining fields or
    # filling in unseen text from the index.
    for token in re.finditer(r'"(?:[^"\\\x00-\x1f]|\\.)*"', output):
        if "\\" not in token[0]:
            continue
        try:
            text = json.loads(token[0])
        except ValueError:
            continue
        if contains_quote(text, quote):
            return True
    return False


def shell_source_contains(source: str, quote: str) -> bool:
    if source in HANDLES:
        return contains_quote(HANDLES[source]["text"], quote)
    for key, entry in SOURCES.items():
        path = BENCH.parent / entry["path"]
        if path.name != source:
            continue
        if any(
            contains_quote(hit["text"], quote) for hit in HANDLES.values() if hit["source"] == key
        ):
            return True
        # A shell worker can quote literal markup from the original file.
        if path.suffix in {".xml", ".md"}:
            raw = path.read_text(encoding="utf-8")
            return contains_quote(raw, quote) or (
                path.suffix == ".xml"
                and contains_quote(" ".join(ElementTree.fromstring(raw).itertext()), quote)
            )
        if path.suffix == ".pdf":
            # The public fixture has literal text objects. Only consider
            # their contents, never the PDF header, metadata or cross references.
            raw = path.read_bytes().decode("latin-1")
            return any(
                contains_quote(block, quote)
                for block in re.findall(r"\bBT\b(.*?)\bET\b", raw, re.DOTALL)
            )
    return False


def quotes_grounded(answer: Record, evidence: list[Record]) -> bool:
    """Check visible quotes and their source identity. Blinded reviewers grade meaning."""

    for claim in answer["claims"]:
        source, quote = claim["source"], claim["quote"]
        grounded = False
        for item in evidence:
            if item["tool"] == "shell":
                # Shell output can combine multiple documents and has no uniform labels.
                grounded = shell_output_contains(item["output"], quote) and shell_source_contains(
                    source, quote
                )
            elif item["tool"] in {"retrieve", "read_source"}:
                result = json.loads(item["output"])
                grounded = any(
                    source in {p["handle"], p.get("source", result.get("source"))}
                    and contains_quote(p["text"], quote)
                    for p in result["passages"]
                )
            if grounded:
                break
        if not grounded:
            return False
    return True
