"""Exercise the local grading and aggregate reporting commands on incomplete paired runs."""

import json
import os
import stat
import sys
from pathlib import Path
from typing import Any

import pytest


def test_private_packet_and_public_report_include_unanswered_pairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import laptop_answer_report as reporting
    import laptop_grading as grading
    from laptop_study import QUESTIONS, SPEC, digest, plan

    refs = tmp_path / "references"
    references: dict[str, Any] = {
        q["id"]: {"requirements": [{"fact": "required"}], "absence_sources": []} for q in QUESTIONS
    }
    jobs = plan("choice", "gpt")
    job = jobs[0]
    mate = jobs[1]
    references[job["task"]] = {"requirements": [], "absence_sources": ["manual"]}
    refs.write_text(json.dumps(references))
    monkeypatch.setitem(SPEC, "references_sha256", digest(refs.read_bytes()))
    evidence = {
        "messages": [
            {
                "role": "assistant",
                "tool_calls": [{"id": "call", "function": {"arguments": "read manual"}}],
            },
            {"role": "tool", "tool_call_id": "call", "content": "full manual"},
        ]
    }
    folder = tmp_path / job["id"]
    folder.mkdir()
    (folder / "result.json").write_text(
        json.dumps(
            {
                **job,
                "status": "completed",
                "answer": {"claims": []},
                "receipt_seconds": 2,
                "elapsed": 3,
            }
        )
    )
    (folder / "provider.jsonl").write_text(
        "\n".join(json.dumps(e) for e in [{"request": evidence}, {"http": 200}]) + "\n"
    )
    other = tmp_path / mate["id"]
    other.mkdir()
    raw = json.dumps(
        {
            "claims": [{"statement": "unsupported", "source": "unknown", "quote": "wrong"}],
            "extra": True,
        }
    )
    (other / "result.json").write_text(
        json.dumps({**mate, "status": "completed", "raw_answer": raw, "answer": None, "elapsed": 4})
    )
    out = tmp_path / "packet"
    args = ["--study", "choice", "--run", str(tmp_path), "--references", str(refs)]
    monkeypatch.setattr(sys, "argv", ["grading", *args, "--packet", str(out)])
    out.write_text("replace this previous packet")
    if os.name == "posix":
        out.chmod(0o644)
    previous_mask = os.umask(0o022)
    try:
        grading.main()
        probe = tmp_path / "ordinary-file"
        probe.touch()
        if os.name == "posix":
            assert stat.S_IMODE(probe.stat().st_mode) == 0o644
            assert stat.S_IMODE(out.stat().st_mode) == 0o600
    finally:
        os.umask(previous_mask)
    items = json.loads(out.read_bytes())
    assert len(items) == 2 and all("arm" not in v and "model" not in v for v in items.values())
    decisions: dict[str, Any] = {}
    for key, case in items.items():
        empty = not case["claims"]
        if empty:
            assert "full manual" in case["evidence_for_abstention"][0]
        decisions[key] = {
            "claims": []
            if empty
            else [{"resolvable": False, "quote_in_source": False, "supported": False}],
            "complete": False,
            "correct_abstention": empty,
            "reason": "Synthetic reference check.",
        }
    grades = tmp_path / "grades"
    grades.write_text(json.dumps(decisions))
    monkeypatch.setattr(sys, "argv", ["report", *args, "--decisions", str(grades)])
    reporting.main()
    result = json.loads(capsys.readouterr().out)["models"]
    scored = result["gpt"]
    assert scored[job["arm"]]["counts"]["verified_abstentions"] == 1
    assert (
        scored[mate["arm"]]["counts"]["wrong_citation_jobs"] == 1
        and scored[mate["arm"]]["counts"]["valid"] == 0
    )
    assert scored["paired_verified_finals"][job["arm"] + "_only"] == 1
    assert scored["paired_verified_finals"]["neither"] == 11
    assert (
        result["gemma"]["shell"]["planned"] == 12
        and result["gemma"]["shell"]["wrong_citation_claim_rate"] is None
    )
    grades.write_text("{}")
    with pytest.raises(ValueError, match="exactly"):
        reporting.main()


def test_production_claim_rendering_preserves_numbered_statements(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from laptop_grading import product_claims

    typed = [
        {"handle": "S1", "quote": "first", "statement": "First details."},
        {"handle": "S2", "quote": "second", "statement": "The other [1] measurement.", "value": 8},
    ]
    event = {
        "http": 200,
        "response": {"choices": [{"message": {"content": json.dumps({"claims": typed})}}]},
    }
    result = product_claims(
        {
            "answer": "First details. [1] The other [1] measurement. [2]",
            "citations": [
                {"handle": "A", "quote": "first"},
                {"handle": "B", "quote": "second", "value": 8},
            ],
        },
        [event],
        ["A", "B"],
    )
    assert result == [
        {"source": "A", "quote": "first", "statement": "First details."},
        {"source": "B", "quote": "second", "value": 8, "statement": "The other [1] measurement."},
    ]


@pytest.mark.parametrize("wrap", ["plain", "claimdict", "nested", "both"])
def test_audit_keeps_visible_citations_and_bounds_model_supplied_keys(
    monkeypatch: pytest.MonkeyPatch, wrap: str
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from laptop_answer_report import summarize_arm
    from laptop_grading import packet

    claim: dict[str, Any] = {
        "source": "field.xml",
        "statement": "test",
        "quote": "literal",
        "arm": "private-label",
        "model": "private-model",
    }
    claim["locator"] = {"handle": "source-passage"}
    claim["measurement"] = {
        "conditions": {"wind_speed": "6 m/s", "arm": "private-label"},
        "value": 8,
        "unit": "m",
        "arm": "private-label",
        "model": "private-model",
    }
    raw = {
        "plain": claim,
        "claimdict": {"claims": claim},
        "nested": {"answer": {"claims": [claim]}},
        "both": {**claim, "claims": [claim]},
    }[wrap]
    result = {
        "answer": None,
        "raw_answer": json.dumps(raw),
        "status": "completed",
        "first_choice": "private-name",
        "actions": [{"tool": "invalid", "success": False}],
    }
    case = packet(
        {"study": "choice", "question": "question"},
        result,
        [],
        {"absence_sources": [], "requirements": [{}]},
    )
    assert (
        case
        and len(case["claims"]) == (2 if wrap == "both" else 1)
        and "private" not in json.dumps(case)
    )
    assert case["claims"][0]["measurement"]["conditions"] == {"wind_speed": "6 m/s"}
    assert case["claims"][0]["locator"] == {"handle": "source-passage"}
    counts, _ = summarize_arm("choice", [{"result": result, "events": [], "key": None}], {}, {})
    assert (
        counts["first_choice"] == {"invalid": 1}
        and counts["retrieval"]["jobs_without_recorded_action_attempts"] == 0
    )


@pytest.mark.parametrize("alias", ["verbatim_quote", "verbatim"])
def test_malformed_choice_exposes_its_actual_quotation_without_becoming_valid(
    monkeypatch: pytest.MonkeyPatch, alias: str
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from laptop_choice import decode
    from laptop_grading import packet

    raw = json.dumps(
        {
            "claims": [
                {"statement": "A finding.", "source": "field.xml", alias: "A direct quotation."}
            ]
        }
    )
    assert decode(raw) is None
    strict = packet(
        {"study": "choice", "question": "Question"},
        {"raw_answer": raw, "answer": None},
        [],
        {"requirements": [{"fact": "required"}], "absence_sources": []},
    )
    assert strict and "quote" not in strict["claims"][0]
    case = packet(
        {"study": "choice", "question": "Question"},
        {"raw_answer": raw, "answer": None},
        [],
        {"requirements": [{"fact": "required"}], "absence_sources": []},
        recover_aliases=True,
    )
    assert case and case["claims"][0]["quote"] == "A direct quotation."


def test_alias_only_incomplete_claim_is_counted_only_in_supplementary_audit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from laptop_grading import packet

    receipt = {"raw_answer": json.dumps({"source": "field.xml", "verbatim": "A direct quotation."})}
    question = {"study": "choice", "question": "q"}
    ref: dict[str, Any] = {"requirements": [{}], "absence_sources": []}
    assert packet(question, receipt, [], ref) is None
    recovered = packet(question, receipt, [], ref, recover_aliases=True)
    assert recovered and recovered["claims"][0]["quote"] == "A direct quotation."
