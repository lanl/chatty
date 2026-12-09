"""Worked scoring examples use an independent manual and invented publication IDs."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

Record = dict[str, Any]


@pytest.fixture
def rod_benchmark(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Record, Record, Record]:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    sentence = "The rod was 40 mm long under a 3 N load."
    original = tmp_path / "rod.md"
    original.write_text("# Measurements\n\n" + sentence + " The clamp used an 8 N load.\n")
    claim = {
        "source": "manual",
        "locator": {"headings": ["Measurements"], "paragraph": 1},
        "quote": sentence,
        "statement": "The rod was 40 mm long.",
        "measurement": {"value": 40, "unit": "mm", "conditions": {"load": "3 N"}},
    }
    expected = {
        "source": claim["source"],
        "locator": claim["locator"],
        "quote": sentence,
        "answer": claim["statement"],
        "measurement": {"value": 40, "unit": "mm", "absolute_tolerance": 0, "conditions": {}},
    }
    return claim, expected, {"manual": {"path": str(original), "split": "pilot"}}


def test_registered_measurement_policy_grades_the_rod_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rod_benchmark: tuple[Record, Record, Record]
) -> None:
    from score import report

    claim, expected, sources = rod_benchmark
    task = {"id": "length", "split": "pilot"}
    key = {"status": "answer", "claims": [expected]}
    monkeypatch.setattr("score.load_pack", lambda _: ([task], sources, {"length": key}))
    job: Record = {"id": "length-raw-1", "task": "length", "arm": "raw", "repetition": 1}
    run = tmp_path / job["id"]
    run.mkdir()
    (run / "result.json").write_text(json.dumps({"termination": "completed"}))
    answer = {"task": "length", "status": "answer", "claims": [claim]}
    event = {"job_id": job["id"], "sequence": 1, "elapsed": 1, "answer": json.dumps(answer)}
    (run / "receipt-0001.json").write_text(json.dumps(event))
    manifest = {"jobs": [job], "handles_sha256": hashlib.sha256(b"").hexdigest()}
    manifest_path = tmp_path / "manifest.json"
    for protocol in (1, 2):
        manifest_path.write_text(json.dumps({**manifest, "answer_protocol": protocol}))
        historical = report(tmp_path, tmp_path, {})
        assert historical["pooled"]["wrong_claims"]["silently_wrong"] == 1
        assert "measurement_policy" not in historical

    manifest_path.write_text(
        json.dumps({**manifest, "answer_protocol": 2, "measurement_policy": 2})
    )
    result = report(tmp_path, tmp_path, {})
    assert result["needs_review"]
    claim_id = result["jobs"][0]["events"][0]["decision_id"] + "/0"
    reviewed = report(
        tmp_path,
        tmp_path,
        {f"conditions:{claim_id}": {"verdict": "supported", "reason": "The rod was under 3 N."}},
    )
    assert reviewed["measurement_policy"] == 2 and not reviewed["needs_review"]
    assert reviewed["pooled"]["outcomes"] == {"correct": 1}
    assert reviewed["pooled"]["wrong_claim_rate"] == 0


@pytest.mark.parametrize(
    "required,submitted,verdict",
    [
        (False, {"load": "3 N"}, "supported"),
        (False, {"load": "8 N"}, "silently_wrong"),
        (False, {}, "supported"),
        (True, {"applied force": "3 N"}, "supported"),
        (True, {}, "incomplete"),
        (True, {"applied force": "8 N"}, "silently_wrong"),
        (True, {"load": "3 N", "applied force": "8 N"}, "silently_wrong"),
        (True, {"": "", "load": "8 N"}, "silently_wrong"),
        (True, {"load": ""}, "incomplete"),
    ],
)
def test_frozen_condition_names_and_values(
    rod_benchmark: tuple[Record, Record, Record], required: bool, submitted: Record, verdict: str
) -> None:
    from score import score_claim

    claim, expected, sources = rod_benchmark
    measurement = expected["measurement"]
    measurement["conditions" if required else "optional_conditions"] = {"load": "3 N"}
    measurement["condition_aliases"] = {"applied force": "load"}
    claim["measurement"]["conditions"] = submitted
    result = score_claim(claim, {"claims": [expected]}, sources, {}, {}, "claim", 2)
    assert result["verdict"] == verdict
    assert result["key_index"] == (0 if verdict == "supported" else None)


def test_unknown_extra_in_audited_claim_requires_its_own_source_decision(
    rod_benchmark: tuple[Record, Record, Record],
) -> None:
    from score import score_event

    claim, expected, sources = rod_benchmark
    claim["measurement"]["conditions"] = {"load": "8 N"}
    key = {"status": "answer", "claims": [expected]}
    receipt = {"sequence": 1, "elapsed": 1, "answer": json.dumps({"claims": [claim]})}

    def grade(decisions: Record) -> Record:
        return score_event(receipt, {"id": "length"}, key, sources, {}, decisions, "job", 2, 2)

    pending = grade({})
    assert pending["audited_claims"][0]["verdict"] == "pending"
    identity = pending["decision_id"] + "/audit/claims/0"
    decision = {"verdict": "silently_wrong", "reason": "The 8 N load applies only to the clamp."}
    assert grade({identity: decision})["audited_claims"][0]["verdict"] == "pending"
    resolved = grade({f"conditions:{identity}": decision})
    assert resolved["verdict"] == "incomplete"
    assert resolved["audited_claims"][0]["verdict"] == "silently_wrong"


def test_optional_setting_cannot_transfer_to_another_citation(
    rod_benchmark: tuple[Record, Record, Record],
) -> None:
    from score import score_claim

    claim, expected, sources = rod_benchmark
    expected["measurement"]["optional_conditions"] = {"load": "3 N"}
    claim["quote"] = "The rod was 40 mm long"
    decisions = {"claim": {"verdict": "supported", "key_index": 0, "reason": "Length is exact."}}
    result = score_claim(claim, {"claims": [expected]}, sources, {}, decisions, "claim", 2)
    assert result["verdict"] == "pending"


@pytest.mark.parametrize("audit_handle", [False, True])
def test_review_cannot_credit_conflicting_spellings_of_an_optional_setting(
    rod_benchmark: tuple[Record, Record, Record], audit_handle: bool
) -> None:
    from score import score_event

    claim, expected, sources = rod_benchmark
    expected["measurement"].update(
        optional_conditions={"load": "3 N"}, condition_aliases={"force": "load"}
    )
    handles = {"rod": {"source": "manual", "text": claim["quote"], "locators": [claim["locator"]]}}
    claim["quote"] = "The rod was 40 mm long"
    claim["measurement"]["conditions"] = {"load": "3 N", "force": "8 N"}
    if audit_handle:
        claim["locator"] = {"handle": "rod"}
    answer = {"task": "length", "status": "answer", "claims": [claim]}
    if audit_handle:
        del answer["status"]
    event = {"sequence": 1, "elapsed": 1, "answer": json.dumps(answer)}

    def grade(decisions: Record) -> Record:
        return score_event(
            event,
            {"id": "length"},
            {"claims": [expected], "status": "answer"},
            sources,
            handles,
            decisions,
            "job",
            2,
            2,
        )

    claim_id = grade({})["decision_id"] + ("/audit/claims/0" if audit_handle else "/0")
    result = grade(
        {
            claim_id: {"verdict": "supported", "key_index": 0, "reason": "Length matches."},
            f"conditions:{claim_id}": {"verdict": "supported", "reason": "The rod has a 3 N load."},
        }
    )
    row = result["audited_claims" if audit_handle else "claims"][0]
    assert row["verdict"] == "silently_wrong"


@pytest.mark.parametrize(
    "fields",
    [
        {"optional_conditions": {"load": "8 N"}},
        {"condition_aliases": {"load": "load"}},
        {"condition_aliases": {"force": "unknown"}},
        {"optional_conditions": {"force": 3}},
        {"condition_aliases": ["force"]},
    ],
)
def test_sealed_key_rejects_ambiguous_or_malformed_condition_fields(
    rod_benchmark: tuple[Record, Record, Record], fields: Record
) -> None:
    from validate_pack import check_key

    _, expected, sources = rod_benchmark
    expected["measurement"].update(conditions={"load": "3 N"}, **fields)
    with pytest.raises(ValueError):
        check_key(
            {"category": "measurement", "split": "pilot"},
            {"status": "answer", "claims": [expected]},
            sources,
        )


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
