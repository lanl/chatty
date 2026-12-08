"""Make condition-blinded answer packets from the registered local receipts."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from laptop_study import HANDLES, SOURCES, SPEC, Record, digest, plan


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


def product_claims(answer: Record) -> list[Record]:
    """Recover verbatim user-visible statements from the production numbered rendering."""
    citations = answer["citations"]
    remaining = answer["answer"]
    claims = []
    for n in range(len(citations), 0, -1):
        marker = f" [{n}]"
        if not remaining.endswith(marker):
            raise ValueError("Unrecognized production answer rendering")
        remaining = remaining[: -len(marker)]
        if n > 1:
            remaining, sep, statement = remaining.rpartition(f" [{n-1}] ")
            if not sep:
                raise ValueError("Missing numbered citation")
            remaining += sep.rstrip()
        else:
            statement = remaining
        cite = dict(citations[n - 1])
        cite["source"] = cite.pop("handle")
        claims.append({**cite, "statement": statement})
    return list(reversed(claims))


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


def packet(job: Record, result: Record, events: list[Record], ref: Record) -> Record | None:
    answer = result.get("answer")
    fixed = job["study"] == "fixed"
    if isinstance(answer, dict) and "error" not in answer:
        claims = product_claims(answer) if fixed else answer["claims"]
    elif not fixed:
        # A malformed visible envelope can still expose scorable citations. It can
        # never earn a verified final. Product errors expose no claims to the user.
        raw = (result.get("raw_answer") or "").strip()
        lines = raw.splitlines()
        if len(lines) >= 3 and lines[0].lower() in {"```", "```json"} and lines[-1] == "```":
            raw = "\n".join(lines[1:-1])
        try:
            data = json.loads(raw)
        except (ValueError, RecursionError):
            return None
        entries_to_audit = data.get("claims") if isinstance(data, dict) else data
        if not isinstance(entries_to_audit, list):
            return None
        claims = [
            c
            for c in entries_to_audit
            if isinstance(c, dict)
            and isinstance(c.get("source"), str)
            and c["source"].strip()
            and any(isinstance(c.get(k), str) and c[k].strip() for k in ("statement", "quote"))
        ]
        if not claims:
            return None
    else:
        return None
    entries = []
    for original in claims:
        claim = dict(original)
        claim["citation"] = source_identity(claim.pop("source"))
        entries.append(claim)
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


def collect(study: str, run: Path, refs: Record) -> tuple[Record, list[Record]]:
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
            item = packet(job, rec, events, ref)
            key = None
            if item is not None:
                key = digest(json.dumps(item, sort_keys=True, ensure_ascii=False).encode())
                pending[key] = item
            rows.append({"job": job, "result": rec, "events": events, "key": key})
    return dict(sorted(pending.items())), rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", choices=["choice", "fixed"], required=True)
    for name in ("run", "references", "packet"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    os.umask(0o077)
    cases, _ = collect(args.study, args.run, checked_refs(args.references))
    args.packet.write_text(json.dumps(cases, sort_keys=True, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
