"""The verify audit alters invented measurements and expects each verdict to match."""

import hashlib
import io
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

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


def test_fetch_only_publishes_verified_downloads(
    tmp_path: Path, verify_audit: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"<article/>"
    papers = [{"pmcid": "PMC123", "sha256": hashlib.sha256(payload).hexdigest()}]
    download = Mock(side_effect=[io.BytesIO(b"truncated"), io.BytesIO(payload)])
    monkeypatch.setattr(verify_audit.urllib.request, "urlopen", download)
    unrelated = tmp_path / "PMC123.part"
    unrelated.write_bytes(b"other work")
    cached = tmp_path / "PMC123.xml"

    with pytest.raises(SystemExit, match="PMC123"):
        verify_audit.fetch(tmp_path, papers)
    assert unrelated.read_bytes() == b"other work"
    assert not cached.exists()
    verify_audit.fetch(tmp_path, papers)
    assert cached.read_bytes() == payload
    assert unrelated.read_bytes() == b"other work"

    cached.write_bytes(b"local changes")
    with pytest.raises(SystemExit, match="PMC123"):
        verify_audit.fetch(tmp_path, papers)
    assert cached.read_bytes() == b"local changes"
    assert download.call_count == 2


def test_fetch_preserves_a_file_created_during_download(
    tmp_path: Path, verify_audit: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"<article/>"
    papers = [{"pmcid": "PMC123", "sha256": hashlib.sha256(payload).hexdigest()}]
    cached = tmp_path / "PMC123.xml"

    def download(*_args: Any, **_kwargs: Any) -> io.BytesIO:
        cached.write_bytes(b"local work")
        return io.BytesIO(payload)

    monkeypatch.setattr(verify_audit.urllib.request, "urlopen", download)
    with pytest.raises(SystemExit, match="PMC123"):
        verify_audit.fetch(tmp_path, papers)
    assert cached.read_bytes() == b"local work"


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks can require elevated permissions")
def test_fetch_preserves_a_dangling_symlink(
    tmp_path: Path, verify_audit: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    cached = tmp_path / "PMC123.xml"
    cached.symlink_to(tmp_path / "missing")
    download = Mock()
    monkeypatch.setattr(verify_audit.urllib.request, "urlopen", download)
    with pytest.raises(SystemExit, match="PMC123"):
        verify_audit.fetch(tmp_path, [{"pmcid": "PMC123", "sha256": "0" * 64}])
    assert cached.is_symlink()
    download.assert_not_called()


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
        "The value was 1.2e+5 µM.",
        "The voltage was +5 mV.",
        "The volume was + 8 µL.",
        "The mass was 1 / 5 kg.",
        "Rats got 5 mg⋅kg⁻¹ orally.",
        "The dose was raised 5->10 mg.",
        "The reduction was 44%−72%.",
        "It was spun at 14’000 g for 15 minutes.",
        "Rats got 5 mg kg−1·day−1 orally.",
        "Rats got 5 mg kg bw−1 orally.",
        "Rats got 5 mg kg^-1 orally.",
        "Rats got 5 mg (kg−1) orally.",
    ],
)
def test_audit_labels_no_measurement_faithful_unless_quoted_whole(
    text: str, verify_audit: Any
) -> None:
    whole = {"faithful", "reformatted_value"}
    assert [q for kind, q in verify_audit.claims(text) if kind in whole] == []


def test_audit_quotes_a_spaced_compound_unit_whole(verify_audit: Any) -> None:
    claims = list(verify_audit.claims("The dose was 5 mg kg−1 daily."))
    assert ("faithful", {"quote": "5 mg kg−1", "value": 5, "unit": "mg kg−1"}) in claims
    assert ("crop_unit", {"quote": "5 mg", "value": 5, "unit": "mg"}) in claims
    claims = list(verify_audit.claims("The concentration was 5 mg mL-1."))
    assert ("faithful", {"quote": "5 mg mL-1", "value": 5, "unit": "mg mL-1"}) in claims


@pytest.mark.parametrize(
    "text", ["Mice were 20 g CD-1 males.", "Patients got 5 mg IL-1 antagonist."]
)
def test_audit_reads_a_name_after_a_unit_as_text(text: str, verify_audit: Any) -> None:
    kinds = {kind for kind, _ in verify_audit.claims(text)}
    assert "faithful" in kinds and "crop_unit" not in kinds


def test_audit_alters_no_value_written_differently_from_the_source(verify_audit: Any) -> None:
    claims = list(verify_audit.claims("Lead was 7.80 mg L−1 and Kd was 0.60 ± 0.20 µM."))
    assert claims == [
        ("reformatted_value", {"quote": "7.80 mg L−1", "value": 7.8, "unit": "mg L−1"})
    ]


def test_audit_leaves_formulas_out_of_paragraph_text(tmp_path: Path, verify_audit: Any) -> None:
    paper = tmp_path / "PMC0000002.xml"
    paper.write_text(
        "<article><body><p>The ratio <inline-formula><tex-math>x \\times 1000</tex-math>"
        "</inline-formula>μL of water was mixed with the buffer at room temperature.</p>"
        "</body></article>",
        encoding="utf-8",
    )
    assert [text for text in verify_audit.paragraphs(paper) if "1000" in text] == []
