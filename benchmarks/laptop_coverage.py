"""Compare where original-source evidence survives a fixed passage and context budget."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

from discovery import prepare_job
from lab import MODEL_DIRS, docker, workspace
from laptop_study import (
    BENCH,
    HANDLES,
    QUESTIONS,
    SOURCES,
    SPEC,
    Record,
    digest,
    new_job,
    prepare,
    verify_revision,
)
from pilot import active_run

import chatty.rag.answer as answer_module
from chatty.config import Config
from chatty.rag.answer import _fit_messages


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def coverage(hits: list[Record], requirements: list[Record]) -> list[bool]:
    """Require each fact's accepted original location and visible evidence text."""
    result = []
    for req in requirements:
        table = req["locator"].get("table", {})
        fields = [normalized(str(table[k])) for k in ("row", "column") if k in table]
        matched = False
        for hit in hits:
            mapped = HANDLES[hit["evidence_handle"]]
            text = normalized(hit["text"])
            if mapped["source"] != req["source"] or req["locator"] not in mapped["locators"]:
                continue
            if all(f in text for f in fields) and any(
                normalized(a) in text for a in req["anchors"]
            ):
                matched = True
                break
        result.append(matched)
    return result


def pack(hits: list[Record]) -> list[Record]:
    """Use Chatty's leading-passage policy, including the first-passage ellipsis."""
    selected: list[Record] = []
    used = 0
    for hit in hits:
        text = hit["text"]
        if used + len(text) > SPEC["passage_chars"]:
            if not selected:
                selected.append(
                    {
                        **hit,
                        "text": text[: SPEC["passage_chars"] - 3].rstrip() + "...",
                        "text_truncated": True,
                    }
                )
            break
        selected.append(hit)
        used += len(text)
    return selected


def reformulate(question: str, first_title: str) -> str:
    stop = {
        "which",
        "where",
        "what",
        "with",
        "from",
        "should",
        "according",
        "give",
        "using",
        "cite",
        "both",
        "each",
        "documents",
        "does",
        "when",
        "much",
        "must",
        "about",
        "there",
        "were",
        "that",
        "until",
    }
    terms: dict[str, None] = dict.fromkeys(
        t for t in re.findall(r"[a-z0-9]+", question.lower()) if len(t) > 2 and t not in stop
    )
    return " ".join([*sorted(terms, key=len, reverse=True)[:5], first_title]).strip()


def fuse(first: list[Record], second: list[Record]) -> list[Record]:
    scores: dict[str, float] = defaultdict(float)
    hits: dict[str, Record] = {}
    for ranking in (first, second):
        for rank, hit in enumerate(ranking, 1):
            h = hit["evidence_handle"]
            scores[h] += 1 / (60 + rank)
            hits.setdefault(h, hit)
    return [
        {**hits[h], "rank": i, "rrf_score": scores[h]}
        for i, h in enumerate(sorted(hits, key=lambda h: -scores[h]), 1)
    ]


def verify_source_files(inputs: Path) -> None:
    expected = {
        Path(v["path"]).name: v["sha256"] for v in SOURCES.values() if v["split"] == "pilot"
    }
    entries = list(inputs.iterdir())
    if any(p.is_symlink() or not p.is_file() for p in entries) or {p.name for p in entries} != set(
        expected
    ):
        raise ValueError("Unexpected public input files")
    for filename, sha in expected.items():
        if digest((inputs / filename).read_bytes()) != sha:
            raise ValueError("Public original changed")


def verify_embeddings(models: Path, out: Path) -> None:
    previous = BENCH / "series/2026-12-08-gemma-direct-search/spec.json"
    expected = json.loads(previous.read_text())["model_file_revisions"]
    actual = {
        name: (models / "hub" / name / "refs/main").read_text().strip() for name in MODEL_DIRS
    }
    if actual != expected:
        raise ValueError("Offline query embeddings differ from the frozen registration")
    receipt = out / "embeddings.json"
    if receipt.exists() and json.loads(receipt.read_text()) != actual:
        raise ValueError("Offline embedding revisions changed")
    receipt.write_text(json.dumps(actual, indent=2))


def source_visibility(rows: list[Record], source: str) -> Record:
    indexed = {h for h, v in HANDLES.items() if h.startswith("evidence:") and v["source"] == source}
    seen = {h["evidence_handle"] for h in rows if h["evidence_handle"] in indexed}
    complete = {
        h["evidence_handle"]
        for h in rows
        if h["evidence_handle"] in indexed and h["text"] == HANDLES[h["evidence_handle"]]["text"]
    }
    return {"any": bool(seen), "all_unshortened": bool(indexed) and complete == indexed}


def run_policy(container: str, job: Record, reference: Record) -> Record:
    queries: list[str] = []
    rankings: list[list[Record]] = []
    job.update(queries=queries, query_rankings=rankings)
    started = time.monotonic()

    def retrieve(query: str, limit: int) -> list[Record]:
        queries.append(query)
        try:
            payload = json.loads(
                docker(
                    "exec",
                    container,
                    "chatty",
                    "retrieve",
                    "--mode",
                    "hybrid",
                    "--corpus",
                    "pilot",
                    "--limit",
                    str(limit),
                    "--json",
                    "--",
                    query,
                    timeout=120,
                )
            )
            hits = list(payload["results"])
            rankings.append(hits)
            return hits
        finally:
            job["retrieval_seconds"] = time.monotonic() - started

    requirements = reference["requirements"]
    arm = job["arm"]
    question = job["question"]
    candidates = retrieve(question, 8 if arm == "wider" else 3)
    if arm == "followup":
        query = reformulate(question, (candidates[0]["paper_title"] or "") if candidates else "")
        second = retrieve(query, 3)
        candidates = fuse(candidates, second)
    packed = pack(candidates)
    sources = [
        {
            "handle": f"S{i}",
            "title": h["paper_title"] or "",
            "text": h["text"].removesuffix("...") if h.get("text_truncated") else h["text"],
        }
        for i, h in enumerate(packed, 1)
    ]
    config = Config(context_window=SPEC["context"])
    _, shown = _fit_messages(config, question, sources, SPEC["context"])
    prompt = [{**h, "text": s["text"]} for h, s in zip(packed, shown, strict=False)]
    full = [
        {"evidence_handle": k, "text": v["text"]}
        for k, v in HANDLES.items()
        if k.startswith("evidence:")
    ]
    stages = {"index": full, "candidates": candidates, "packed": packed, "prompt": prompt}
    return {
        "answerable": bool(requirements),
        "absence_visibility": {
            stage: {src: source_visibility(rows, src) for src in reference["absence_sources"]}
            for stage, rows in stages.items()
        },
        "counts": {stage: len(rows) for stage, rows in stages.items()},
        "chars": {stage: sum(len(h["text"]) for h in rows) for stage, rows in stages.items()},
        "stage_matches": {k: coverage(hits, requirements) for k, hits in stages.items()},
        "candidates": candidates,
        "packed": packed,
        "prompt": prompt,
        "prompt_text_chars": sum(len(h["text"]) for h in prompt),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    args, refs = prepare(parser, model=False)
    verify_source_files(args.inputs)
    verify_embeddings(args.models, args.out)
    verify_revision(answer_module.__file__, SPEC["stock"])
    os.environ["HF_HUB_OFFLINE"] = "1"
    with (
        active_run(args.out),
        workspace(
            "suite", SPEC["image"], ("none", BENCH), args.inputs, args.index, args.models, False
        ) as container,
    ):
        prepare_job(container)
        for q in QUESTIONS:
            for arm in ("current", "wider", "followup"):
                job = {
                    "id": f"coverage-{q['id']}-{arm}",
                    "study": "coverage",
                    "task": q["id"],
                    "question": q["question"],
                    "arm": arm,
                }
                with new_job(args.out, job) as record:
                    if record is not None:
                        record.update(run_policy(container, record, refs[q["id"]]))


if __name__ == "__main__":
    main()
