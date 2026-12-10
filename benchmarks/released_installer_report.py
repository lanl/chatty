"""Make blinded packets or reduce decisions for the released-installer study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from laptop_answer_report import check_decisions, reduce, summarize_arm
from laptop_grading import (
    accepted_requests,
    checked_refs,
    collect,
    grading_fields,
    ledger,
    unfence,
)
from laptop_study import QUESTIONS, SPEC, Record, digest, write_private_text
from pydantic import ValidationError
from released_installer_ask import ask_plan

from chatty.rag.answer import Reply


def ask_case(job: Record, answer: Record, events: list[Record], ref: Record) -> Record:
    citations = answer["citations"]
    claims = []
    if citations:
        for event in reversed(events):
            if event.get("http") != 200:
                continue
            content = event["response"]["choices"][0]["message"].get("content")
            try:
                parsed = Reply.model_validate_json(unfence(content or ""))
            except ValidationError:
                continue
            statements = [item.statement.strip() for item in parsed.claims]
            shown = " ".join(f"{s} [{i}]" for i, s in enumerate(statements, 1))
            if shown == answer["answer"] and len(statements) == len(citations):
                claims = [
                    grading_fields(
                        {**cite, "source": cite["handle"], "statement": statement}, False
                    )
                    for statement, cite in zip(statements, citations, strict=True)
                ]
                break
        else:
            raise ValueError("Cannot match the visible statements to their citations")
    evidence = []
    if not claims and ref["absence_sources"]:
        for request in accepted_requests(events):
            sources = json.loads(request["messages"][-1]["content"])["sources"]
            for source in sources:
                text = source["title"] + "\n" + source["text"]
                if text not in evidence:
                    evidence.append(text)
    return {
        "question": job["question"],
        "claims": claims,
        "requirements": ref["requirements"],
        "absence_sources": ref["absence_sources"],
        "evidence_for_abstention": evidence,
    }


def ask_rows(run: Path, refs: Record, cases: Record) -> list[Record]:
    rows = []
    for model in SPEC["models"]:
        for job in ask_plan(model):
            folder = run / job["id"]
            path = folder / "result.json"
            rec = json.loads(path.read_bytes()) if path.exists() else {**job, "status": "missing"}
            if any(rec.get(k) != job[k] for k in job):
                raise ValueError("Receipt identity differs from registration")
            events = ledger(folder)
            key = None
            if isinstance(rec.get("answer"), dict):
                case = ask_case(job, rec["answer"], events, refs[job["task"]])
                key = digest(json.dumps(case, sort_keys=True, ensure_ascii=False).encode())
                cases[key] = case
            rows.append({"job": job, "result": rec, "events": events, "key": key})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--packet", type=Path)
    mode.add_argument("--decisions", type=Path)
    args = parser.parse_args()
    refs = checked_refs(args.references)
    cases, choice = collect("choice", args.receipts / "choice", refs)
    ask = ask_rows(args.receipts / "ask", refs, cases)
    if args.packet:
        write_private_text(args.packet, json.dumps(cases, sort_keys=True, indent=2))
        return
    grades = json.loads(args.decisions.read_bytes())
    check_decisions(cases, grades)
    choice_keys = {r["key"] for r in choice if r["key"] is not None}
    summary = reduce(
        "choice", choice, {k: cases[k] for k in choice_keys}, {k: grades[k] for k in choice_keys}
    )
    for model, arms in summary["models"].items():
        for arm in ("shell", "mcp"):
            group = [
                r["result"] for r in choice if r["job"]["model"] == model and r["job"]["arm"] == arm
            ]
            arms[arm]["observed_successful_suite_cli_jobs"] = sum(
                any(
                    c["exit"] == 0
                    and (c["tool"], c["args"]) != ("chatty", ["mcp", "--corpus", "pilot"])
                    for c in r.get("cli", {}).get("calls", [])
                )
                for r in group
            )
        rows = [r for r in ask if r["job"]["model"] == model]
        arms["installed_ask"], _ = summarize_arm("ask", rows, cases, grades)
        for arm in ("shell", "mcp", "installed_ask"):
            panel = "ask" if arm == "installed_ask" else "choice"
            assigned = (
                rows
                if panel == "ask"
                else [r for r in choice if r["job"]["model"] == model and r["job"]["arm"] == arm]
            )
            by_task = {}
            for question in QUESTIONS:
                task = question["id"]
                trials = [r for r in assigned if r["job"]["task"] == task]
                result, _ = summarize_arm(panel, trials, cases, grades)
                by_task[task] = {
                    "planned": len(trials),
                    "verified": result["counts"]["verified_finals"],
                    "wrong_citation_jobs": result["counts"]["wrong_citation_jobs"],
                }
            arms[arm]["by_task"] = by_task
    summary["study"] = "laptop-2026.12.5 released-installer"
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
