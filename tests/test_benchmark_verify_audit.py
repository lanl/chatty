"""The verify audit alters invented measurements and expects each verdict to match."""

import sys
from pathlib import Path
from typing import Any

import pytest

PARAGRAPH = (
    "IC50 was > 10 µM in all lines. Kd = 0.6 ± 0.2 µM at 25 °C. "
    "The drift was −5 mV and the dose was 5 mg/kg daily."
)


@pytest.fixture
def verify_audit(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import verify_audit

    yield verify_audit
    sys.modules.pop("verify_audit", None)


def test_audit_alters_each_measurement_and_reports_no_wrong_verdicts(
    tmp_path: Path, verify_audit: Any
) -> None:
    paper = tmp_path / "PMC0000001.xml"
    paper.write_text(
        f"<article><body><sec><p>{PARAGRAPH}</p></sec></body></article>", encoding="utf-8"
    )
    rows: list[dict[str, Any]] = verify_audit.audit([paper])
    kinds = {(row["kind"], row["quote"]) for row in rows}
    assert {
        ("faithful", "25 °C"),
        ("faithful", "−5 mV"),
        ("faithful", "5 mg/kg"),
        ("crop_bound", "10 µM"),
        ("crop_uncertainty", "0.2 µM"),
        ("crop_minus", "5 mV"),
        ("crop_unit", "5 mg"),
    } <= kinds
    assert [row for row in rows if row["wrong"]] == []


@pytest.mark.parametrize(
    "text",
    [
        "Kd was 0.6 +/- 0.2 µM.",
        "Doses ⩾ 3 mg were used.",
        "The drift was − 12 V.",
        "The mass was 1 250 kg.",
        "The dose was 5 mg / kg.",
        "Growth was 5 % per day.",
        "It rose by 11.52% points.",
        "The dose was 5 mg/kg*week.",
        "The value was 1 × 105 µM.",
        "The dose was raised 5->10 mg.",
    ],
)
def test_audit_labels_no_measurement_faithful_unless_quoted_whole(
    text: str, verify_audit: Any
) -> None:
    assert [q for kind, q in verify_audit.claims(text) if kind.startswith("faithful")] == []


def test_audit_quotes_a_spaced_compound_unit_whole(verify_audit: Any) -> None:
    claims = list(verify_audit.claims("The dose was 5 mg kg−1 daily."))
    assert ("faithful", {"quote": "5 mg kg−1", "value": 5, "unit": "mg kg−1"}) in claims
    assert ("crop_unit", {"quote": "5 mg", "value": 5, "unit": "mg"}) in claims
