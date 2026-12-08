"""Adjudicate alternate evidence privately and report aggregate fresh retrieval coverage."""

from __future__ import annotations

import argparse
import json
import os
import statistics
from collections import Counter
from pathlib import Path

from laptop_study import HANDLES, QUESTIONS, SPEC, Record, digest

STAGES = ("index", "candidates", "packed", "prompt")


def report(run: Path, refs: Record, decisions: Record) -> tuple[Record, Record]:
    pending: Record = {}
    summary: Record = {}
    for arm in ("current", "wider", "followup"):
        count: Counter[str] = Counter()
        metrics: list[Record] = []
        timings: list[float] = []
        attempted = completed = unknown = 0
        for q in QUESTIONS:
            ref = refs[q["id"]]
            factual = bool(ref["requirements"])
            count["planned_factual" if factual else "planned_absence"] += 1
            path = run / f"coverage-{q['id']}-{arm}" / "result.json"
            rec = json.loads(path.read_bytes()) if path.exists() else {}
            if "queries" in rec and "query_rankings" in rec:
                attempted += len(rec["queries"])
                completed += len(rec["query_rankings"])
            else:
                unknown += 1
            if "retrieval_seconds" in rec:
                timings.append(rec["retrieval_seconds"])
            if rec.get("status") != "completed":
                count["errors"] += 1
                continue
            metrics.append(rec)
            for stage in STAGES:
                if not factual:
                    by_source = rec["absence_visibility"][stage]
                    if not by_source or set(by_source) != set(ref["absence_sources"]):
                        raise ValueError("Missing registered absence source")
                    views = by_source.values()
                    count[f"{stage}_absence_source_seen"] += int(all(v["any"] for v in views))
                    count[f"{stage}_absence_all_source_chunks"] += int(
                        all(v["all_unshortened"] for v in views)
                    )
                    continue
                hitlist = rec.get(stage, [])
                matches = rec["stage_matches"][stage].copy()
                for i, (req, matched) in enumerate(zip(ref["requirements"], matches, strict=True)):
                    if matched:
                        continue
                    if stage == "index":
                        hitlist = [
                            {"evidence_handle": h, "text": v["text"]}
                            for h, v in HANDLES.items()
                            if h.startswith("evidence:")
                        ]
                    texts = sorted(
                        {
                            h["text"]
                            for h in hitlist
                            if HANDLES[h["evidence_handle"]]["source"] == req["source"]
                            and req["locator"] in HANDLES[h["evidence_handle"]]["locators"]
                        }
                    )
                    if not texts:
                        continue
                    item = {
                        "question": q["question"],
                        "fact": req["fact"],
                        "source": req["source"],
                        "original_locator": req["locator"],
                        "visible_text": texts,
                    }
                    key = digest(json.dumps(item, sort_keys=True).encode())
                    judgment = decisions.get(key, {})
                    if type(judgment.get("supported")) is not bool or not judgment.get("reason"):
                        pending[key] = item
                    else:
                        matches[i] = judgment["supported"]
                count[f"{stage}_all_requirements"] += int(all(matches))
        stats = {
            "counts": dict(count),
            "queries": attempted,
            "completed_queries": completed,
            "jobs_with_unknown_query_counts": unknown,
            "timed_jobs": len(timings),
            "candidate_passages": sum(r["counts"]["candidates"] for r in metrics),
            "prompt_passages": sum(r["counts"]["prompt"] for r in metrics),
            "prompt_text_characters": sum(r["prompt_text_chars"] for r in metrics),
            "median_retrieval_seconds": statistics.median(timings) if timings else None,
        }
        summary[arm] = stats
    return summary, pending


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "references", "decisions", "pending"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    os.umask(0o077)
    if digest(args.references.read_bytes()) != SPEC["references_sha256"]:
        raise ValueError("Reference commitment mismatch")
    aggregate, pending = report(
        args.run,
        json.loads(args.references.read_bytes()),
        json.loads(args.decisions.read_bytes()) if args.decisions.exists() else {},
    )
    args.pending.write_text(json.dumps(pending, indent=2, ensure_ascii=False))
    if pending:
        raise SystemExit(2)
    print(json.dumps(aggregate, indent=2))
