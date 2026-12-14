"""Schedule the expanded readiness study and prepare blinded answer cases.

The controller owns deployments and private receipts. Never mount registrations,
historical runs or any grading material in a worker container.
"""

from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path
from typing import Any

from discovery import observe_job, prepare_job
from lab import workspace
from laptop_choice import bounded_job
from laptop_grading import accepted_requests, grading_fields, packet
from laptop_study import BENCH, QUESTIONS, Record
from released_installer_ask import run_ask
from released_installer_report import ask_case

SEED = 20261214
ARMS = ("shell", "hint", "mcp", "ask", "extractive")
HINT = (
    ' To search these documents, run chatty retrieve "SEARCH_TERMS" --corpus pilot '
    "--mode exact --limit 1 --max-chars 1400 --json. Replace SEARCH_TERMS with words "
    "from the question."
)
GRAPH = (
    "Use chatty corpus graph pilot, cited-by, refs and context to trace the link to "
    "pmcid:PMC900000101. Which paper cites it, and what wet-rim delay and flow does "
    "the citing passage report? Identify the citing title and quote that passage."
)
VERIFY_HANDLE = "evidence:v1:pmcid:PMC900000101#chunk:1~f80b375d418edb7ea38e37b9"
QUOTES = (
    "The wet-rim run had a mean delay of 2.4 s at the 12 mL/min reference flow.",
    "The wet-rim run had a mean delay of 2.8 s at the 12 mL/min reference flow.",
)


def plan(model: str, build_question: str) -> list[Record]:
    """Shuffle matched blocks, independently permuting arms within each block."""
    rng = random.Random(f"{SEED} {model}")
    rows: list[Record] = []

    def add(panel: str, task: str, rep: int, arm: str, question: str) -> None:
        rows.append(
            {
                "id": f"{panel}-{model}-{task}-{rep}-{arm}",
                "study": panel,
                "task": task,
                "arm": arm,
                "rep": rep,
                "model": model,
                "question": question,
            }
        )

    blocks = [(q, rep) for q in QUESTIONS for rep in (1, 2)]
    rng.shuffle(blocks)
    for q, rep in blocks:
        for arm in rng.sample(ARMS, len(ARMS)):
            add("answer", q["id"], rep, arm, q["question"])
    for rep in (1, 2):
        pair = QUOTES if rep == 1 else QUOTES[::-1]
        verify = (
            f"Use chatty verify on {VERIFY_HANDLE} to test both proposed quotations. "
            f"Which one is supported? Give the exact supported quotation. "
            f'First: "{pair[0]}" Second: "{pair[1]}"'
        )
        for task, question in rng.sample([("graph", GRAPH), ("verify", verify)], 2):
            add("citation", task, rep, "shell", question)
    for rep in (1, 2):
        for arm in rng.sample(["shell", "mcp"], 2):
            add("build", "folder", rep, arm, build_question)
    return rows


def run_reading(
    record: Record, folder: Path, index: Path, models: Path, image: str, chunks: dict[int, str]
) -> None:
    """Run a single registered assignment on the read-only seven-document index."""
    arm = record["arm"]
    if record["study"] not in ("answer", "citation") or arm not in ARMS:
        raise ValueError("Expected an answer or citation assignment")
    if arm in ("ask", "extractive"):
        run_ask(record, folder, index, models, image, 150, extractive=arm == "extractive")
        return
    record["inspect_sources"] = arm == "mcp"
    with workspace(
        "suite", image, ("none", BENCH), BENCH / "v1/sources", index, models, False, trace_cli=True
    ) as container:
        trace = prepare_job(container)
        try:
            asyncio.run(
                bounded_job(
                    record, container, folder, chunks, shell_hint=HINT if arm == "hint" else ""
                )
            )
        finally:
            record["cli"] = observe_job(container, trace)


def answer_case(job: Record, result: Record, events: list[Record], ref: Record) -> Record | None:
    """Send delivered claims and observed evidence to the grader without arm labels."""
    if job["study"] != "answer":
        raise ValueError("Citation and build diagnostics have separate grading rules")
    if job["arm"] not in ("ask", "extractive"):
        return packet(job, result, events, ref, recover_aliases=True)
    answer = result.get("answer")
    if not isinstance(answer, dict) or "citations" not in answer:
        return None
    if job["arm"] == "ask":
        return ask_case(job, answer, events, ref)
    # Extractive answers select numbered excerpts. There is no statement-generation
    # turn to parse. Preserve the displayed row and column labels as part of the claim.
    claims = []
    for item in answer["citations"]:
        statement = item["quote"]
        if item.get("table_row"):
            statement = f"{item['table_row']} / {item['table_column']} — {statement}"
        claims.append(
            grading_fields({**item, "source": item["handle"], "statement": statement}, False)
        )
    evidence: list[str] = []
    if not claims and ref["absence_sources"]:
        for req in accepted_requests(events):
            body: dict[str, Any] = json.loads(req["messages"][-1]["content"])
            # Only selectable source excerpts are admissible. Catalog summaries,
            # proposed answers and the question itself are not search evidence.
            for source in body.get("sources", []):
                if source.get("excerpts"):
                    text = json.dumps([source["title"], source["excerpts"]], ensure_ascii=False)
                    if text not in evidence:
                        evidence.append(text)
    return {
        "question": job["question"],
        "claims": claims,
        "requirements": ref["requirements"],
        "absence_sources": ref["absence_sources"],
        "evidence_for_abstention": evidence,
    }
