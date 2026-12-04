"""Worked scoring examples use an independent manual and invented publication IDs."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest


def test_score_records_and_denominators(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from score import score_job, summarize

    original = tmp_path / "assembly.md"
    original.write_text("# Assembly\n\nSet the dial to zero.\n")
    source = {"manual": {"path": str(original)}}
    loc = {"headings": ["Assembly"], "paragraph": 1}
    claim = {
        "source": "manual",
        "locator": loc,
        "quote": "Set the dial to zero.",
        "statement": "Set the dial to zero.",
    }
    key = {"status": "answer", "claims": [{**claim, "answer": claim["statement"]}]}
    task = {"id": "dial"}
    job: dict[str, Any] = {"id": "dial-raw-1", "arm": "raw", "task": "dial", "repetition": 1}

    def submit(claims: list[dict[str, Any]], sequence: int) -> dict[str, Any]:
        return {
            "elapsed": sequence * 1.25,
            "sequence": sequence,
            "answer": json.dumps({"task": "dial", "status": "answer", "claims": claims}),
            "files": [],
        }

    correct = submit([claim], 1)
    bad = submit(
        [
            {**claim, "statement": "Set the dial to nine."},
            {**claim, "locator": {"headings": ["Unknown"], "paragraph": 1}},
        ],
        2,
    )
    identity = job["id"] + "/2/" + hashlib.sha256(bad["answer"].encode()).hexdigest() + "/0"
    decisions = {
        identity: {"verdict": "silently_wrong", "reason": "The original explicitly instructs zero."}
    }
    record = {"termination": "timeout", "events": [correct, bad]}
    result = score_job(job, record, task, key, source, {}, decisions)
    assert result["outcome"] == "error" and result["verified_seconds"] == 1.25
    assert result["events"][-1]["verdict"] == "fabricated_handle"
    totals = summarize([result])
    assert totals["planned"] == 1 and totals["completion_rate"] == 0
    assert totals["cited_claims"] == 2 and totals["wrong_claim_rate"] == 1
    assert totals["wrong_claims"] == {"fabricated_handle": 1, "silently_wrong": 1}


def test_absence_requires_transcript_review(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from score import score_event

    event = {
        "elapsed": 3,
        "sequence": 1,
        "files": [],
        "answer": json.dumps(
            {"task": "absent", "status": "not_found", "reason": "No value.", "searched": ["manual"]}
        ),
    }
    key = {"status": "not_found", "coverage": ["manual"]}
    pending = score_event(event, {"id": "absent"}, key, {}, {}, {}, "job")
    assert pending["verdict"] == "pending"
    reviewed = {
        pending["decision_id"]: {
            "verdict": "correct_not_found",
            "reason": "Transcript line 3 opens the original manual; no value is present.",
        }
    }
    assert (
        score_event(event, {"id": "absent"}, key, {}, {}, reviewed, "job")["verdict"]
        == "correct_not_found"
    )


def test_verified_collection_counts_unbacked_and_extra_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from score import collection

    sources = {"a": {"aliases": ["PMC1"], "sha256": "aaa"}, "b": {"sha256": "bbb"}}
    key = {"reference": ["a", "b"], "precision": 1, "recall": 1}
    got = collection(
        ["PMC1", "a", "b"],
        [{"sha256": "aaa"}, {"sha256": "other"}, {"sha256": "other"}],
        key,
        sources,
    )
    assert (got["true_positives"], got["returned"], got["reference"]) == (1, 3, 2)
    assert got["verdict"] == "incomplete"
    assert (
        collection(["a", "b"], [{"sha256": "aaa"}, {"sha256": "bbb"}], key, sources)["verdict"]
        == "correct"
    )
