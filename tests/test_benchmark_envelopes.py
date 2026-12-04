"""Keep diagnostic reporting separate from the registered pilot scoring rules."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest


def test_rejected_json_objects_count_as_invalid_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from audit_envelopes import actions, claim_lists

    transcript = tmp_path / "transcript.jsonl"
    rows = [
        {"action": []},
        {"feedback": "Invalid action. Return just one JSON object with shell or submit."},
        {"action": ["commentary"]},
        {"feedback": "Invalid action. Return just one JSON object with shell or submit."},
        {"action": ["shell"]},
        {"feedback": "exit 0\\ntext"},
    ]
    transcript.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    assert actions(transcript) == {
        "actions": 3,
        "empty_or_unparsed_actions": 1,
        "invalid_actions": 2,
        "shell_executed": True,
        "receipt_recorded": False,
    }
    claim = {"source": "trial.xml", "quote": "reported value", "locator": {}}
    assert claim_lists({"status": {"claims": [claim]}}) == [claim]


def test_registered_scorer_audits_the_published_malformed_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "benchmarks"))
    from score import report

    task = {"id": "efficiency-wet", "split": "pilot"}
    original = root / "benchmarks/v1/sources/trial.xml"
    source = {"trial": {"path": str(original), "split": "pilot"}}
    key = {"status": "answer", "claims": []}
    monkeypatch.setattr("score.load_pack", lambda _: ([task], source, {task["id"]: key}))
    series = root / "benchmarks/series/2026-12-04-native-tools/run"
    observed = json.loads((series / "efficiency-wet-raw-1/receipt-0001.json").read_bytes())
    jobs = []
    for rep, arm in enumerate(("raw", "suite", "raw"), 1):
        ident = f"efficiency-wet-{arm}-{rep}"
        jobs.append({"id": ident, "task": task["id"], "arm": arm, "repetition": rep})
        if rep == 3:
            continue
        path = tmp_path / ident
        path.mkdir()
        (path / "result.json").write_text(json.dumps({"job_id": ident, "termination": "completed"}))
        answers = [observed["answer"]]
        if rep == 2:
            answers.append('{"status":"answer","status":"collection"}')
        for seq, answer in enumerate(answers, 1):
            event = {**observed, "sequence": seq, "job_id": ident, "elapsed": seq, "answer": answer}
            (path / f"receipt-{seq:04d}.json").write_text(json.dumps(event))
    manifest = {"jobs": jobs, "handles_sha256": hashlib.sha256(b"").hexdigest()}
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    legacy = report(tmp_path, tmp_path, {})
    assert legacy["pooled"]["cited_claims"] == 0
    assert legacy["pooled"]["wrong_claim_rate"] is None

    manifest_path.write_text(json.dumps({**manifest, "answer_protocol": 2}))
    result = report(tmp_path, tmp_path, {})
    assert result["answer_protocol"] == 2 and not result["needs_review"]
    totals = result["pooled"]
    assert totals["completed"] == 0
    assert totals["invalid_receipts"] == 3 and totals["invalid_final_jobs"] == 2
    assert totals["jobs_without_receipts"] == 1
    assert totals["receipt_envelopes"] == {
        "missing_or_wrong_status": 2,
        "unreadable_or_non_object": 1,
    }
    assert totals["cited_claims"] == totals["audited_final_claims"] == 2
    assert totals["audited_final_verdicts"] == {"fabricated_handle": 2}
    assert totals["wrong_claim_rate"] == 1 and totals["wrong_job_rate"] == pytest.approx(1 / 3)
    assert totals["jobs_with_wrong_citation"] == totals["jobs_with_wrong_audited_citation"] == 1
    assert result["per_arm"]["suite"]["wrong_claim_rate"] is None
    assert result["per_task_arm"]["efficiency-wet/raw"]["wrong_job_rate"] == 0.5
    first = result["jobs"][0]["events"][0]
    assert first["verdict"] == "incomplete"
    assert [
        (c["path"], c["submitted_source"], c["source_id"]) for c in first["audited_claims"]
    ] == [("/status/claims/0", "trial.xml", "trial"), ("/status/claims/1", "trial.xml", "trial")]


def test_recovered_citations_use_the_original_passage_and_separate_decisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from score import score_event

    path = tmp_path / "assembly.md"
    path.write_text("# Assembly\n\nSet the dial to zero.\n")
    sources = {"book": {"path": str(path), "aliases": ["handbook"]}}
    claim = {
        "source": "book",
        "locator": {"headings": ["Assembly"], "paragraph": 1},
        "quote": "Set the dial to zero.",
        "statement": "Set the dial to zero.",
    }
    key = {"status": "answer", "claims": [{**claim, "answer": claim["statement"]}]}

    def grade(answer: Any, decisions: dict[str, Any]) -> dict[str, Any]:
        event = {"elapsed": 1, "sequence": 1, "files": [], "answer": json.dumps(answer)}
        return score_event(event, {"id": "dial"}, key, sources, {}, decisions, "job", 2)

    answer = {"task": "dial", "status": "answer", "claims": [claim]}
    valid = grade(answer, {})
    assert valid["verdict"] == "correct" and valid["audited_claims"] == []
    assert len(valid["claims"]) == 1
    malformed = {
        "task": "other",
        "a/b~": [
            {**claim, "source": "handbook"},
            {**claim, "statement": "Turn the dial to ten."},
            {**claim, "quote": "Set the dial to ten."},
        ],
    }
    event = grade(malformed, {})
    assert event["verdict"] == "incomplete" and event["claims"] == []
    assert [c["verdict"] for c in event["audited_claims"]] == [
        "supported",
        "pending",
        "silently_wrong",
    ]
    pointer = event["audited_claims"][1]["path"]
    assert pointer == "/a~1b~0/1"
    decision = {
        event["decision_id"] + "/audit" + pointer: {
            "verdict": "silently_wrong",
            "reason": "The instruction sets the dial to zero.",
        }
    }
    reviewed = grade(malformed, decision)
    assert reviewed["verdict"] == "incomplete"
    assert reviewed["audited_claims"][1]["verdict"] == "silently_wrong"


def test_condition_names_and_partial_claims_do_not_inflate_citation_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from score import score_job, summarize

    path = tmp_path / "dial.md"
    path.write_text("# Spring\n\nLength is 18.5 mm.\n")
    conditions = {"source": "calibration rack", "quote": "label", "locator": "station 2"}
    measurement = {"value": 18.5, "unit": "mm", "conditions": conditions}
    claim = {
        "source": "dial",
        "locator": {"headings": ["Spring"], "paragraph": 1},
        "statement": "Length is 18.5 mm.",
        "quote": "Length is 18.5 mm.",
        "measurement": measurement,
    }
    key = {
        "status": "answer",
        "claims": [
            {
                **claim,
                "answer": claim["statement"],
                "measurement": {**measurement, "absolute_tolerance": 0},
            }
        ],
    }

    def score(answer: dict[str, Any]) -> dict[str, Any]:
        receipt = {"sequence": 1, "elapsed": 1, "files": [], "answer": json.dumps(answer)}
        return score_job(
            {"id": "job"},
            {"events": [receipt], "termination": "completed"},
            {"id": "length"},
            key,
            {"dial": {"path": str(path)}},
            {},
            {},
            2,
        )

    valid = score({"task": "length", "status": "answer", "claims": [claim]})
    assert valid["outcome"] == "correct" and valid["events"][0]["audited_claims"] == []
    fragments = [{"source": "dial"}, {"locator": 0}, {"source": "", "locator": {}}]
    bad = {**claim, "source": "unknown"}
    incomplete = score({"task": "length", "status": {"claims": [bad, *fragments]}})
    totals = summarize([incomplete], 2)
    assert totals["audited_final_claims"] == 4
    assert totals["audited_final_verdicts"] == {"fabricated_handle": 1, "incomplete": 3}
    assert totals["cited_claims"] == totals["audited_final_cited_claims"] == 1
    assert totals["wrong_claim_rate"] == totals["wrong_job_rate"] == 1
    only_fragments = score({"claims": fragments})
    assert summarize([only_fragments], 2)["wrong_claim_rate"] is None
