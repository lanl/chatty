"""Compare where original-source evidence survives a fixed passage and context budget."""

from __future__ import annotations

import argparse
import json
import re
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

from discovery import prepare_job
from lab import docker, workspace
from laptop_study import BENCH, HANDLES, QUESTIONS, SOURCES, SPEC, Record, digest, new_job, prepare
from pilot import active_run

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
    return [hits[h] for h in sorted(hits, key=lambda h: -scores[h])]


def verify_source_files(inputs: Path) -> None:
    expected = {
        Path(v["path"]).name: v["sha256"] for v in SOURCES.values() if v["split"] == "pilot"
    }
    if {p.name for p in inputs.iterdir() if p.is_file()} != set(expected):
        raise ValueError("Unexpected public input files")
    for filename, sha in expected.items():
        if digest((inputs / filename).read_bytes()) != sha:
            raise ValueError("Public original changed")


def run_policy(container: str, job: Record, requirements: list[Record]) -> Record:
    def retrieve(query: str, limit: int) -> list[Record]:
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
        return list(payload["results"])

    arm = job["arm"]
    question = job["question"]
    queries = [question]
    started = time.monotonic()
    candidates = retrieve(question, 8 if arm == "wider" else 3)
    if arm == "followup":
        queries.append(
            reformulate(question, (candidates[0]["paper_title"] or "") if candidates else "")
        )
        candidates = fuse(candidates, retrieve(queries[-1], 3))
    elapsed = time.monotonic() - started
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
        "stage_matches": {k: coverage(hits, requirements) for k, hits in stages.items()},
        "candidates": candidates,
        "packed": packed,
        "prompt": prompt,
        "queries": queries,
        "retrieval_seconds": elapsed,
        "prompt_text_chars": sum(len(h["text"]) for h in prompt),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    args, refs = prepare(parser, model=False)
    verify_source_files(args.inputs)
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
                        record.update(run_policy(container, job, refs[q["id"]]["requirements"]))


if __name__ == "__main__":
    main()
