"""Make condition-blinded answer packets from the registered local receipts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from laptop_study import HANDLES, SOURCES, SPEC, Record, digest, plan, write_private_text
from pydantic import ValidationError

from chatty.rag.answer import Reply


def checked_refs(path: Path) -> Record:
    content = path.read_bytes()
    if digest(content) != SPEC["references_sha256"]:
        raise ValueError("Reference commitment mismatch")
    return dict(json.loads(content))


def ledger(folder: Path) -> list[Record]:
    path = folder / "provider.jsonl"
    if not path.exists():
        return []
    events = []
    lines = path.read_bytes().splitlines(keepends=True)
    for i, line in enumerate(lines):
        try:
            events.append(json.loads(line))
        except (ValueError, UnicodeDecodeError):
            if i + 1 == len(lines) and not line.endswith(b"\n"):
                break
            raise
    return events


def accepted_requests(events: list[Record]) -> list[Record]:
    accepted = []
    request = None
    for event in events:
        if "request" in event:
            request = event["request"]
        if event.get("http") == 200:
            if request is None:
                raise ValueError("Response without a request")
            accepted.append(request)
            request = None
    return accepted


def unfence(content: str) -> str:
    lines = content.strip().splitlines()
    if len(lines) >= 3 and lines[0].lower() in {"```", "```json"} and lines[-1] == "```":
        return "\n".join(lines[1:-1])
    return content


def product_claims(answer: Record, events: list[Record], packet_handles: list[str]) -> list[Record]:
    """Match typed statements and resolved citations to the actual production answer."""
    if not answer["citations"]:
        return []
    handles = {f"S{i}": h for i, h in enumerate(packet_handles, 1)}
    for event in reversed(events):
        if event.get("http") != 200:
            continue
        content = event["response"]["choices"][0]["message"].get("content")
        if not isinstance(content, str):
            continue
        try:
            reply = Reply.model_validate_json(unfence(content))
        except ValidationError:
            continue
        statements = [c.statement.strip() for c in reply.claims]
        if " ".join(f"{s} [{n}]" for n, s in enumerate(statements, 1)) != answer["answer"]:
            continue
        citations = []
        for c in reply.claims:
            fields = c.model_dump(exclude={"statement"}, exclude_defaults=True, exclude_none=True)
            fields["handle"] = handles.get(c.handle)
            citations.append(fields)
        if citations == answer["citations"]:
            return [
                {
                    **{k: v for k, v in c.items() if k != "handle"},
                    "source": c["handle"],
                    "statement": statement,
                }
                for c, statement in zip(citations, statements, strict=True)
            ]
    raise ValueError("No typed provider reply matches the product answer and citations")


def identifiable_claims(data: Any, recover_aliases: bool) -> list[Record]:
    keys = (
        ("statement", "quote", "verbatim_quote", "verbatim")
        if recover_aliases
        else ("statement", "quote")
    )
    found = []
    stack = [data]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if (
                isinstance(node.get("source"), str)
                and node["source"].strip()
                and any(isinstance(node.get(k), str) and node[k].strip() for k in keys)
            ):
                found.append(node)
            stack.extend(reversed(list(node.values())))
        elif isinstance(node, list):
            stack.extend(reversed(node))
    return found


def source_identity(raw: str) -> Record:
    if raw in HANDLES:
        hit = HANDLES[raw]
        return {
            "document": hit["source"],
            "indexed_locators": hit["locators"],
            "cited_passage": hit["text"],
        }
    matches = [
        k
        for k, v in SOURCES.items()
        if raw
        in {k, Path(v["path"]).name, "/inputs/" + Path(v["path"]).name, *v.get("aliases", [])}
    ]
    return {"document": matches[0]} if len(matches) == 1 else {"unresolved_source": raw}


def malformed_claims(raw: str, recover_aliases: bool) -> list[Record]:
    try:
        data = json.loads(unfence(raw))
    except (ValueError, RecursionError):
        return []
    return identifiable_claims(data, recover_aliases)


def recovered_quote(original: Record) -> str | None:
    if isinstance(original.get("quote"), str) and original["quote"].strip():
        return None
    alternatives = {
        original[k]
        for k in ("verbatim_quote", "verbatim")
        if isinstance(original.get(k), str) and original[k].strip()
    }
    return alternatives.pop() if len(alternatives) == 1 else None


def grading_fields(original: Record, recover_aliases: bool) -> Record:
    allowed = {
        "statement",
        "quote",
        "locator",
        "value",
        "unit",
        "table_row",
        "table_column",
        "conditions",
        "measurement",
    }
    nested = {
        "handle",
        "evidence_handle",
        "page",
        "xml_section",
        "paragraph",
        "headings",
        "article_meta",
        "table",
        "label",
        "row",
        "column",
        "occurrence",
        "value",
        "unit",
        "conditions",
        "name",
    }

    identity = {"arm", "model", "study", "job", "job_id", "rep"}

    def clean(value: Any, named_conditions: bool) -> Any:
        if isinstance(value, dict):
            return {
                key: clean(item, named_conditions or key == "conditions")
                for key, item in value.items()
                if key.casefold() not in identity and (named_conditions or key in nested)
            }
        if isinstance(value, list):
            return [clean(child, named_conditions) for child in value]
        return value

    fields = {k: clean(original[k], k == "conditions") for k in allowed if k in original}
    # The registered parser still requires 'quote'. The citation audit must show
    # the grader an identifiable verbatim quotation even if the field was misnamed.
    alternate = recovered_quote(original)
    if recover_aliases and alternate is not None:
        fields["quote"] = alternate
    fields["citation"] = source_identity(original["source"])
    return fields


def packet(
    job: Record, result: Record, events: list[Record], ref: Record, *, recover_aliases: bool = False
) -> Record | None:
    answer = result.get("answer")
    fixed = job["study"] == "fixed"
    if isinstance(answer, dict) and "error" not in answer:
        claims = product_claims(answer, events, ref["fixed"]) if fixed else answer["claims"]
    elif not fixed:
        # A malformed visible envelope can still expose scorable citations. It can
        # never earn a verified final. Product errors expose no claims to the user.
        claims = malformed_claims(result.get("raw_answer") or "", recover_aliases)
        if not claims:
            return None
    else:
        return None
    entries = [grading_fields(original, recover_aliases) for original in claims]
    access: list[str] = []
    if not claims and ref["absence_sources"]:
        if fixed:
            access = [HANDLES[h]["text"] for h in ref["fixed"]]
        else:
            # Only evidence submitted to a model request that returned successfully.
            # Keep commands alongside output for negative searches and PDF inspection.
            for req in accepted_requests(events):
                commands = {}
                for msg in req["messages"]:
                    for call in msg.get("tool_calls", []):
                        commands[call["id"]] = call["function"]["arguments"]
                    if msg["role"] == "tool":
                        value = commands.get(msg["tool_call_id"], "") + "\n" + msg["content"]
                        if value not in access:
                            access.append(value)
    return {
        "question": job["question"],
        "claims": entries,
        "requirements": ref["requirements"],
        "absence_sources": ref["absence_sources"],
        "evidence_for_abstention": access,
    }


def collect(
    study: str, run: Path, refs: Record, *, recover_aliases: bool = False
) -> tuple[Record, list[Record]]:
    pending: Record = {}
    rows = []
    for model in SPEC["models"]:
        for job in plan(study, model):
            folder = run / job["id"]
            path = folder / "result.json"
            rec = json.loads(path.read_bytes()) if path.exists() else {**job, "status": "missing"}
            if any(rec.get(k) != job[k] for k in job):
                raise ValueError("Receipt identity differs from plan")
            events = ledger(folder)
            ref = refs[job["task"]]
            if study == "fixed" and "packet_sha256" in rec:
                evidence = [
                    {
                        "handle": f"S{i}",
                        "title": SOURCES[HANDLES[h]["source"]].get("title")
                        or Path(SOURCES[HANDLES[h]["source"]]["path"]).name,
                        "text": HANDLES[h]["text"],
                    }
                    for i, h in enumerate(ref["fixed"], 1)
                ]
                if digest(json.dumps(evidence, sort_keys=True).encode()) != rec["packet_sha256"]:
                    raise ValueError("Returned fixed evidence differed from registered packet")
            elif study == "fixed" and rec.get("answer") is not None:
                raise ValueError("Missing evidence digest for a fixed response")
            item = packet(job, rec, events, ref, recover_aliases=recover_aliases)
            key = None
            if item is not None:
                key = digest(json.dumps(item, sort_keys=True, ensure_ascii=False).encode())
                pending[key] = item
            recovered = 0
            if recover_aliases and study == "choice" and rec.get("answer") is None:
                recovered = sum(
                    recovered_quote(c) is not None
                    for c in malformed_claims(rec.get("raw_answer") or "", recover_aliases)
                )
            rows.append(
                {
                    "job": job,
                    "result": rec,
                    "events": events,
                    "key": key,
                    "recovered_quote_fields": recovered,
                }
            )
    return dict(sorted(pending.items())), rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--recover-quote-aliases",
        action="store_true",
        help="Supplementary audit of visible alternate quote fields.",
    )
    p.add_argument("--study", choices=["choice", "fixed"], required=True)
    for name in ("run", "references", "packet"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    cases, _ = collect(
        args.study,
        args.run,
        checked_refs(args.references),
        recover_aliases=args.recover_quote_aliases,
    )
    write_private_text(
        args.packet, json.dumps(cases, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()
