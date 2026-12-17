"""Tests for structured --json progressive retrieval CLI and agent SKILL.md (ADR 0006)."""

from __future__ import annotations

import json
import re
import shlex
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from chatty.cli import app
from chatty.cli_json import EXIT_INDEX_NOT_BUILT, EXIT_NOT_FOUND, EXIT_USAGE
from chatty.corpora import open_readonly_db
from chatty.rag.litkit_provider import LitkitProvider, RetrievedChunk
from chatty.rag.retrieval import chunk_handle, is_table_chunk, paper_handle

runner = CliRunner()


def _seed_corpus(
    name: str,
    *,
    extended_schema: bool = True,
    with_faiss: bool = True,
) -> Path:
    """Create a named corpus populated with scientific & local PDF test data."""
    created = json.loads(runner.invoke(app, ["corpus", "create", name, "--json"]).stdout)
    workspace = Path(created["path"])
    if with_faiss:
        (workspace / "indices" / "papers.faiss").write_bytes(b"FAISS")
        (workspace / "indices" / "chunks.faiss").write_bytes(b"FAISS")

    db_path = workspace / "sqlite" / "litkit.sqlite3"
    with closing(sqlite3.connect(db_path)) as conn:
        if extended_schema:
            conn.executescript(
                """
                CREATE TABLE papers (
                    id INTEGER PRIMARY KEY,
                    doc_id TEXT,
                    pmid TEXT,
                    pmcid TEXT,
                    title TEXT,
                    abstract TEXT,
                    source_path TEXT,
                    in_index INTEGER DEFAULT 1,
                    doi TEXT,
                    year INTEGER,
                    authors TEXT,
                    journal TEXT
                );
                CREATE TABLE chunks (
                    id INTEGER PRIMARY KEY,
                    paper_id INTEGER NOT NULL,
                    ord INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    page INTEGER,
                    section TEXT,
                    in_index INTEGER DEFAULT 1
                );
                CREATE INDEX chunks_paper_ord ON chunks(paper_id, ord);
                INSERT INTO papers VALUES
                    (1, 'PMC1234567', '34567890', 'PMC1234567',
                     'Kinetic analysis of KRAS G12C activation by SOS1',
                     'We measured nucleotide exchange rates of KRAS G12C stimulated by SOS1.',
                     NULL, 1, '10.1038/s41586-022-00001-0', 2022, 'Alice Lee, Bob Park', 'Nature'),
                    (2, 'PMC9999999', '31111111', 'PMC9999999',
                     'PD-1 recruitment of SHP-2 in T cells',
                     'SHP-2 binds phosphorylated ITSM motifs on PD-1 to inhibit TCR signaling.',
                     NULL, 1, '10.1126/science.abc1234', 2016, 'Carol Chen', 'Science'),
                    (3, 'manuals/assay.pdf', '', '',
                     'SPR Assay Protocol',
                     'Surface plasmon resonance guidelines for Kd determination.',
                     'manuals/assay.pdf', 1, NULL, 2024, 'Lab Staff', NULL);

                INSERT INTO chunks VALUES
                    (100, 1, 0, 'Introduction to KRAS G12C oncogenic signaling.', NULL, 'Introduction', 1),
                    (101, 1, 1, 'Nucleotide exchange assays were performed at 25 C in 20 mM HEPES pH 7.4.', NULL, 'Methods', 1),
                    (102, 1, 2, 'Measured KRAS G12C GDP dissociation rate k_off = 0.015 s^-1 with 1 uM SOS1.', NULL, 'Methods', 1),
                    (103, 1, 3, 'Control buffer showed slow basal exchange (kXoff artifact avoided).', NULL, 'Results', 1),
                    (104, 1, 4, 'Table 1: Kinetic parameters\n| Variant | k_off (s^-1) | Kd (nM) |\n| --- | --- | --- |\n| G12C | 0.015 | 12.4 |', NULL, 'Table 1', 1),
                    (200, 2, 0, 'SHP-2 SH2 domains bind PD-1 with Kd = 45 nM.', NULL, 'Results', 1),
                    (300, 3, 0, 'Calibrate flow cell before injecting analyte for Kd fitting.', 6, 'Methods', 1);
                """
            )
        else:
            conn.executescript(
                """
                CREATE TABLE papers (
                    id INTEGER PRIMARY KEY,
                    doc_id TEXT,
                    pmid TEXT,
                    pmcid TEXT,
                    title TEXT,
                    abstract TEXT,
                    source_path TEXT,
                    in_index INTEGER DEFAULT 1
                );
                CREATE TABLE chunks (
                    id INTEGER PRIMARY KEY,
                    paper_id INTEGER NOT NULL,
                    ord INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    page INTEGER,
                    in_index INTEGER DEFAULT 1
                );
                CREATE INDEX chunks_paper_ord ON chunks(paper_id, ord);
                INSERT INTO papers VALUES
                    (1, 'manuals/gauge.pdf', '', '', 'Rain gauge setup', 'Install the copper gauge.', 'manuals/gauge.pdf', 1);
                INSERT INTO chunks VALUES
                    (10, 1, 0, 'Methods\nLevel the base carefully before rainfall measurement.', 2, 1),
                    (11, 1, 1, '| Day | Rain (mm) |\n| --- | --- |\n| Mon | 17 |', 3, 1);
                """
            )
        conn.commit()
    return workspace


def test_missing_litkit_falls_back_only_for_hybrid(monkeypatch: pytest.MonkeyPatch) -> None:
    _seed_corpus("manuals")
    monkeypatch.setitem(sys.modules, "litkit", None)
    for cmd in (["retrieve"], ["search", "papers"]):
        args = [*cmd, "Kd", "--corpus", "manuals"]
        result = runner.invoke(app, [*args, "--json"])
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout)
        assert data["mode"] == "hybrid" and data["effective_mode"] == "exact"
        assert data["total_returned"] and "litkit" in data["warnings"][0].lower()
        assert "exact" in runner.invoke(app, args).stderr
        semantic = runner.invoke(app, [*args, "--mode", "semantic", "--json"])
        assert semantic.exit_code == 1
        error = json.loads(semantic.stderr)["error"]
        assert error["code"] == "dependency_missing" and "uv sync" not in error["message"]
        assert {"kind": "use_value", "option": "--mode", "value": "exact"} in error["remedies"]


@pytest.mark.parametrize("flags", [[], ["--extractive"]])
def test_ask_does_not_silently_downgrade_if_litkit_is_missing(
    monkeypatch: pytest.MonkeyPatch, flags: list[str]
) -> None:
    _seed_corpus("manuals")
    monkeypatch.setitem(sys.modules, "litkit", None)
    result = runner.invoke(app, ["ask", "unknown-term", "--corpus", "manuals", "--json", *flags])
    assert result.exit_code == 1
    assert json.loads(result.stderr)["error"]["code"] == "dependency_missing"


def test_default_text_budgets_and_long_titles() -> None:
    workspace = _seed_corpus("long")
    with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as conn:
        long = "gauge " * 4000
        conn.execute("UPDATE chunks SET text=? WHERE id=300", (long,))
        conn.execute("UPDATE papers SET title=? WHERE id=3", (long,))
        conn.commit()
    flags = ["--corpus", "long", "--json"]
    for args, field, budget in (
        (["retrieve", "gauge", "--mode", "exact"], "results", 8000),
        (["context", "paper:3", "0"], "chunks", 8000),
        (["paper", "paper:3"], "chunks", 16000),
        (["search", "papers", "gauge", "--mode", "exact"], "papers", 8000),
    ):
        result = runner.invoke(app, [*args, *flags])
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout)
        assert data["truncated"]
        row = data[field][0]
        text = row["title"] + row["abstract"] if field == "papers" else row["text"]
        assert 0 < len(text) <= budget
        plain = runner.invoke(app, [*args, "--corpus", "long"])
        assert "truncated" in plain.stderr.lower() and "--max-chars" in plain.stderr


def test_missing_section_warns_and_keeps_available_headings() -> None:
    _seed_corpus("manuals")
    args = ["paper", "paper:3", "--corpus", "manuals", "--section", "Nope"]
    result = runner.invoke(app, [*args, "--json"])
    assert result.exit_code == 0
    data = json.loads(result.stdout)
    assert data["chunks"] == [] and data["paper"]["available_sections"] == ["Methods"]
    assert "Nope" in data["warnings"][0]
    assert "Nope" in runner.invoke(app, args).stderr


def test_committed_text_is_searchable_during_local_vector_build(tmp_path: Path) -> None:
    workspace = _seed_corpus("building", with_faiss=False)
    with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
        db.executescript("UPDATE chunks SET in_index=0; UPDATE papers SET in_index=0;")
    (workspace / "job_status.json").write_text(
        json.dumps(
            {
                "executor": "local",
                "job_id": "test",
                "state": "building",
                "exact_ready": True,
            }
        )
    )
    flags = ["--corpus", "building", "--json"]
    status = json.loads(runner.invoke(app, ["corpus", "status", "building", "--json"]).stdout)
    assert status["modes"]["exact"]["state"] == "ready"
    assert status["modes"]["semantic"] == {"state": "building", "done": 0, "total": 7}
    assert status["modes"]["hybrid"]["effective_mode"] == "exact"
    result = runner.invoke(app, ["retrieve", "Calibrate flow cell", "--mode", "hybrid", *flags])
    assert result.exit_code == 0, result.output
    hits = json.loads(result.stdout)
    assert (
        hits["warnings"]
        and hits["effective_mode"] == "exact"
        and hits["results"][0]["chunk_id"] == 300
    )
    queries = tmp_path / "queries.jsonl"
    queries.write_text(
        '{"query":"Calibrate flow cell"}\n{"query":"absent-term"}\n', encoding="utf-8"
    )
    batch = runner.invoke(app, ["retrieve", "--queries", str(queries), "--mode", "hybrid", *flags])
    first, second = json.loads(batch.stdout)["results"]
    assert first == hits and second["effective_mode"] == "exact" and second["warnings"]
    assert second["results"] == []
    handle = first["results"][0]["evidence_handle"]
    verified = runner.invoke(app, ["verify", handle, "--quote", "Calibrate flow cell", *flags])
    assert verified.exit_code == 0 and json.loads(verified.stdout)["ok"]
    papers = runner.invoke(app, ["search", "papers", "guidelines", "--mode", "hybrid", *flags])
    assert papers.exit_code == 0 and json.loads(papers.stdout)["papers"]
    semantic = runner.invoke(app, ["retrieve", "flow cell", "--mode", "semantic", *flags])
    assert semantic.exit_code == 4


def test_verify_quotes_and_measurements_against_a_saved_citation(tmp_path: Path) -> None:
    workspace = _seed_corpus("gauges", with_faiss=False)
    source = "Résumé. The setting was −12.5\n  +/- 0.3 µm. The cable is 15 mm long."
    with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
        db.execute("UPDATE chunks SET text=? WHERE id=300", (source,))
        db.commit()
    hit = json.loads(
        runner.invoke(
            app, ["retrieve", "setting", "--mode", "exact", "--corpus", "gauges", "--json"]
        ).stdout
    )["results"][0]
    handle = hit["evidence_handle"]
    records = [
        {"handle": handle, "quote": "The setting was −12.5"},
        {"handle": handle, "quote": "-12.5 ± 0.3 μm", "value": "0.3", "unit": "µm"},
        {"handle": handle, "quote": "5 mm"},
        {"handle": handle, "quote": "12.5", "value": "12.5"},
        {"handle": handle, "quote": "The cable is 15 mm long.", "value": 15, "unit": "m"},
        {"handle": handle, "quote": "99 mm"},
        {"handle": "file:manuals/assay.pdf#p:7", "quote": "The cable is 15 mm long."},
    ]
    claims = tmp_path / "claims.jsonl"
    claims.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    result = runner.invoke(app, ["verify", "--claims", str(claims), "--corpus", "gauges", "--json"])
    assert result.exit_code == 7 and not result.stderr, result.output
    report = json.loads(result.stdout)
    assert report["code"] == "claim_not_supported" and not report["ok"]
    rows = report["claims"]
    assert [r["supported"] for r in rows] == [True, True, False, False, False, False, False]
    assert rows[0]["quote_match"] == "exact" and rows[1]["quote_match"] == "normalized"
    i, j = rows[1]["span"]
    assert source[i:j] == "−12.5\n  +/- 0.3 µm" and rows[1]["chunk_id"] == 300
    assert rows[4]["measurement_in_quote"] is False
    assert rows[5]["missing_numbers"] == ["99"] and rows[6]["handle_status"] == "not_found"
    with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
        db.execute("UPDATE chunks SET ord=42 WHERE id=300")
        db.commit()
    stale = runner.invoke(
        app, ["verify", handle, "--quote", "The cable", "--corpus", "gauges", "--json"]
    )
    assert stale.exit_code == 7
    item = json.loads(stale.stdout)["claims"][0]
    assert (
        item["handle_status"] == "stale_handle" and item["error"]["remedies"][0]["handle"] != handle
    )


@pytest.mark.parametrize(
    ("text", "quote", "supported"),
    [
        ("FOR THE COMMANDING GENERAL /s/ W. D. STYER", "FOR THE COMMANDING GENERAL", True),
        ("* Level the base\n* Tighten the clamp", "Level the base", True),
        ("At 2 h it was stable¹².", "At 2 h it was stable", True),
        ("The mechanism remains unknown¹² in vivo.", "The mechanism remains unknown", True),
        ("The primary outcome* was survival.", "The primary outcome", True),
        ("The mechanism remains unknown.", "The mechanism remains unk", False),
        ("Speed was 15 m / s.", "Speed was 15 m", False),
        ("Area was 15 m².", "Area was 15 m", False),
        ("Area was 2 × 10⁶ km².", "2 × 10⁶ km", False),
        ("Pressure was 3 × 10⁻⁴ Pa/s.", "3 × 10⁻⁴ Pa", False),
        ("Speed was 15 m/s.", "m", False),
        ("Speed was 15 m / s.", "m", False),
        ("The dose was 4 mg kg⁻¹.", "The dose was 4 mg kg", False),
        ("Force was 15 kg m/s².", "15 kg m", False),
        ("The inertia was 15 kg m².", "15 kg m", False),
        ("Units are kg·m.", "Units are kg", False),
        ("Acceleration was 2 m / s².", "2 m / s", False),
        ("Speed was 15 m·s⁻¹.", "15 m", False),
        ("Absorption at 632 cm−1.", "632 cm", False),
        ("Absorption at 632 cm-1.", "cm", False),
        ("Lead was 200 mg L−1.", "200 mg", False),
        ("Flow was 3 mL min⁻¹.", "3 mL", False),
        ("Flow was 3 mL min⁻¹.", "3 mL min⁻¹", True),
        ("Rate was 0.015 s−1.", "0.015", True),
        ("There were 55-60 beds.", "55", True),
        ("Range was 5%-10%.", "5%", True),
        ("Range was 1.7e-5-1.9e-5 W.", "1.7e-5", True),
        ("Range was 1.7e-5-2e-5 W.", "1.7e-5", True),
        ("Dose was 5 mg kg−1 day−1.", "5 mg kg−1", False),
        ("The IL-1 signal increased.", "The IL", True),
        ("A 2-year-old subject.", "2", True),
    ],
)
def test_verify_quote_ending_before_a_slash_bullet_or_footnote_marker(
    text: str, quote: str, supported: bool
) -> None:
    workspace = _seed_corpus("markers")
    with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
        db.execute("UPDATE chunks SET text=? WHERE id=300", (text,))
        db.commit()
    response = runner.invoke(
        app, ["verify", "paper:3#chunk:0", "--quote", quote, "--corpus", "markers", "--json"]
    )
    assert response.exit_code == (0 if supported else 7), response.output
    assert json.loads(response.stdout)["claims"][0]["supported"] is supported


def test_verify_unit_claim_cannot_crop_a_compound_unit() -> None:
    workspace = _seed_corpus("units")
    with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
        db.execute("UPDATE chunks SET text='Speed in m/s.' WHERE id=300")
        db.commit()
    response = runner.invoke(
        app,
        ["verify", "paper:3#chunk:0", "--quote", "m", "--unit", "m", "--corpus", "units", "--json"],
    )
    assert response.exit_code == 7, response.output
    assert not json.loads(response.stdout)["claims"][0]["supported"]


def test_verify_does_not_accept_numeric_or_unit_fragments(tmp_path: Path) -> None:
    workspace = _seed_corpus("units")
    source = (
        "Drift was − 12 V. Pressure was 3 × 10⁻⁴ Pa. Speed was 15 m·s⁻¹ or 15 m / s. "
        "At 20 °C, the mass was 1 250 kg. The rod was 3/4 m by 1,5 mm. "
        "Supply 12V. One  padded phrase  here."
    )
    with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
        db.execute("UPDATE chunks SET text=? WHERE id=300", (source,))
        db.commit()
    claims = tmp_path / "claims.jsonl"
    records: list[dict[str, Any]] = [
        {"quote": quote} for quote in ("12 V", "10⁻⁴ Pa", "250 kg", "4 m", "5 mm")
    ] + [
        {"quote": source, "value": "12", "unit": " V "},  # also appears legitimately in 12V
        {"quote": "Drift was − 12 V.", "value": 12, "unit": "V"},
        {"quote": source, "value": 15, "unit": "m"},
        {"quote": source, "value": 20, "unit": "°"},
        {"quote": "Supply 12V.", "value": 12},
        {"quote": "Supply 12V.", "unit": "V"},
        {"quote": "  padded phrase  "},
    ]
    claims.write_text("\n".join(json.dumps({"handle": "paper:3#chunk:0", **r}) for r in records))
    response = runner.invoke(
        app, ["verify", "--claims", str(claims), "--corpus", "units", "--json"]
    )
    assert response.exit_code == 7, response.output
    rows = json.loads(response.stdout)["claims"]
    assert [r["supported"] for r in rows] == [False] * 5 + [
        True,
        False,
        False,
        False,
        True,
        True,
        True,
    ]
    i, j = rows[-1]["span"]
    assert rows[-1]["quote_match"] == "exact" and source[i:j] == "  padded phrase  "


@pytest.mark.parametrize(
    ("text", "quote", "value", "unit", "supported"),
    [
        ("Range 55-60 mV, offset −60 V.", "-60 mV", "-60", "mV", False),
        ("Range 55 - 60 mV, offset − 60 V.", "- 60 mV", "- 60", "mV", False),
        ("Range 55-60 mV.", "60 mV", "60", "mV", True),
        ("Range -70--60 mV.", "-60 mV", "-60", "mV", True),
        ("Supply 12V.", "12V", "1", "2V", False),
        ("Set the gauge.", "Set the gauge.", "Set", "the", False),
        ("Display: 1.2.3 V.", "1.2.3 V", "1.2.3", "V", False),
        ("Speed was 15 m / s.", "15 m ", "15", "m", False),
        ("Rate was 15 %/min.", "Rate was 15 %/min.", "15", "%", False),
        ("Change was −4.8 % at 6 m/s.", "−4.8 % at 6 m/s", "-4.8", "percent", True),
        ("Change was −4.8 % at 6 m/s.", "−4.8 % at 6 m/s", "4.8", "percent", False),
        ("Change was −4.8 % at 6 m/s.", "−4.8 % at 6 m/s", "6", "percent", False),
        ("Change was 15 per cent.", "15 per cent", "15", "%", True),
        ("Change was 15 percent per day.", "15 percent", "15", "%", False),
        ("Change was 15 %/min.", "15 %/min", "15", "percent", False),
        ("Change was 15 percentage points.", "15 percentage points", "15", "%", False),
        ("Depth was 15 ± 2 µm.", "15 ± 2 µm", "15", "µm", True),
        ("Peak at 632 cm−1.", "632 cm", "632", "cm", False),
        ("Peak at 632 cm−1.", "632 cm−1", "632", "cm", False),
        ("Peak at 632 cm−1.", "632 cm-1", "632", "cm-1", True),
        ("Lead was 200 mg L−1.", "200 mg", "200", "mg", False),
        ("Lead was 200 mg L−1.", "200 mg L−1", "200", "mg", False),
        ("Lead was 200 mg L−1.", "200 mg L−1", "200", "mg L−1", True),
        ("Lead was 200 mg\n  L−1.", "200 mg L-1", "200", "mg L-1", True),
        ("Lead was 200 mg\n  L−1.", "200 mg", "200", "mg", False),
        ("Lead was 200 mg L−1. Dose was 200 mg.", "200 mg", "200", "mg", True),
        ("Flow was 3 mL min⁻¹.", "3 mL", "3", "mL", False),
        ("Flow was 3 mL min⁻¹.", "3 mL min⁻¹", "3", "mL", False),
        ("Flow was 3 mL min⁻¹.", "3 mL min⁻¹", "3", "mL min⁻¹", True),
        ("Dose was 5 mg kg-1 day-1.", "5 mg kg-1", "5", "mg kg-1", False),
        ("Dose was 5 mg kg-1 day-1.", "5 mg kg-1 day-1", "5", "mg kg-1 day-1", True),
        ("At 2 h the effect was clear.", "2 h", "2", "h", True),
        ("Patients got 5 mg IL-1 antagonist.", "5 mg", "5", "mg", True),
        ("Mice were 20 g CD-1 males.", "20 g", "20", "g", True),
        ("Range was 5%-10%.", "5%", "5", "%", True),
        ("Range was 5%-10%.", "5%-10%", "5", "%", True),
        ("Range was 5 mg-10 mg.", "5 mg", "5", "mg", True),
        ("Range was 5 °C-10 °C.", "5 °C", "5", "°C", True),
        ("Range was 1 mg-2 mg.", "1 mg", "1", "mg", True),
        ("Rate was 632 cm−1 m−1.", "632 cm", "632", "cm", False),
        ("Range was 1%-2%.", "1%", "1", "%", True),
        ("Range was 5 mg/kg-10 mg/kg.", "5 mg/kg", "5", "mg/kg", True),
        ("Range was 5 mg/kg-10 mg/kg.", "5 mg/kg-10 mg/kg", "5", "mg/kg", True),
        ("Range was 5 cm−1-10 cm−1.", "5 cm−1", "5", "cm−1", True),
        ("Range was 5 mL min⁻¹-10 mL min⁻¹.", "5 mL min⁻¹", "5", "mL min⁻¹", True),
        ("Range was 5 mg kg−1-10 mg kg−1.", "5 mg kg−1", "5", "mg kg−1", True),
        ("Range was 5 cm²-10 cm².", "5 cm²", "5", "cm²", True),
        ("Range was 5 per cent-10 per cent.", "5 per cent", "5", "%", True),
        ("Range was 20 Hz-20 kHz.", "20 Hz", "20", "Hz", True),
        ("Range was 20 Hz-20 kHz.", "20 Hz-20 kHz", "20", "Hz", True),
        ("Range was 10 nM-1 µM.", "10 nM", "10", "nM", True),
        ("Range was 5 μg-2 mg.", "5 μg", "5", "μg", True),
        ("Range was 1e-3 M-1 M.", "1e-3 M", "1e-3", "M", True),
        ("Range was 1e-3 M-1 M.", "1e-3 M-1 M", "1e-3", "M", True),
        ("Range was 1e-3 V-2 kV.", "1e-3 V", "1e-3", "V", True),
        (
            "Range was 5 mg kg−1 day−1-10 mg kg−1 day−1.",
            "5 mg kg−1 day−1",
            "5",
            "mg kg−1 day−1",
            True,
        ),
        ("Patients received 500 μg B-12 daily.", "500 μg", "500", "μg", True),
        ("Dose was 5 mg Fe-56.", "5 mg Fe-56", "5", "mg", True),
        ("Dose was 3 g Co-60.", "3 g", "3", "g", True),
    ],
)
def test_verify_measurements_require_complete_tokens(
    text: str, quote: str, value: str, unit: str, supported: bool
) -> None:
    workspace = _seed_corpus("limits")
    with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
        db.execute("UPDATE chunks SET text=? WHERE id=300", (text,))
        db.commit()
    response = runner.invoke(
        app,
        [
            "verify",
            "paper:3#chunk:0",
            "--quote",
            quote,
            "--value",
            value,
            "--unit",
            unit,
            "--corpus",
            "limits",
            "--json",
        ],
    )
    assert response.exit_code == (0 if supported else 7)
    assert json.loads(response.stdout)["claims"][0]["supported"] is supported


@pytest.mark.parametrize(
    ("text", "value", "unit", "supported"),
    [
        ("About 55-60 beds will be required.", "60", "beds", True),
        ("About 55-60 beds will be required.", "-60", "beds", False),
        ("Range 1 × 10⁻⁴-3 × 10⁻⁴ Pa.", "3 × 10⁻⁴", None, True),
        ("Range 1 × 10⁻⁴ - 3 × 10⁻⁴ Pa.", "- 3 × 10⁻⁴", None, False),
        ("About 55 - 60 beds.", "60", "beds", True),
        ("About 55 - 60 beds.", "- 60", "beds", False),
        ("Offsets in mV: 10 -60 mV.", "-60", "mV", True),
        ("Participants were aged 18-65 years.", "65", "years", True),
        ("The interval was 90.3-97.6.", "-97.6", None, False),
        ("The offset was -60 mV.", "-60", "mV", True),
        ("The offset was -60 mV.", "60", "mV", False),
    ],
)
def test_verify_reads_the_upper_bound_of_a_hyphenated_range_as_written(
    text: str, value: str, unit: str | None, supported: bool
) -> None:
    workspace = _seed_corpus("ranges")
    with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
        db.execute("UPDATE chunks SET text=? WHERE id=300", (text,))
        db.commit()
    options = [f"--value={value}", *(["--unit", unit] if unit else [])]
    response = runner.invoke(
        app,
        ["verify", "paper:3#chunk:0", "--quote", text, *options, "--corpus", "ranges", "--json"],
    )
    assert response.exit_code == (0 if supported else 7), response.output
    assert json.loads(response.stdout)["claims"][0]["supported"] is supported


@pytest.mark.parametrize(
    ("text", "quote", "value", "unit", "supported"),
    [
        ("IC50 > 10 µM in all lines.", "10 µM", "10", "µM", False),
        ("IC50 > 10 µM in all lines.", "IC50 > 10 µM", "10", "µM", True),
        ("Levels >3 mg/L at 12 weeks.", "3 mg/L at 12 weeks", "3", "mg/L", False),
        ("Doses of ≤ 2 mg/kg were excluded.", "2 mg/kg", "2", "mg/kg", False),
        ("Doses of <= 2 mg/kg were excluded.", "2 mg/kg", "2", "mg/kg", False),
        ("Kd = 0.6 ± 0.2 µM here.", "0.2 µM", "0.2", "µM", False),
        ("Kd = 0.6 +/- 0.2 µM here.", "0.2 µM", "0.2", "µM", False),
        ("Kd = 0.6 ± 0.2 µM here.", "0.6 ± 0.2 µM", "0.6", "µM", True),
        ("The drift was <-5 mV.", "-5 mV", "-5", "mV", False),
        ("The drift was 5 mV.", "5 mV", "5", "mV", True),
        ("Doses >= 10 mg were excluded.", "= 10 mg", "10", "mg", False),
        ("IC50 ≦ 10 µM in all lines.", "10 µM", "10", "µM", False),
        ("IC50 ＞ 10 µM in all lines.", "10 µM", "10", "µM", False),
        ("Dose > １０ mg daily.", "１０ mg", "１０", "mg", False),
        ("Kd = 0.6 ∓ 0.2 µM here.", "0.2 µM", "0.2", "µM", False),
        ("The dose was raised 5->10 mg in week 2.", "10 mg", "10", "mg", True),
        ("The dose was raised 5 => 10 mg in week 2.", "10 mg", "10", "mg", True),
        ("Held within ±2 °C of target.", "±2 °C", "2", "°C", True),
        ("Water analysis: Cl−<10 mg/L.", "10 mg/L", "10", "mg/L", False),
        ("Water analysis: Cl−<10 mg/L.", "<10 mg/L", "10", "mg/L", True),
        ("Water analysis: Cl−>10 mg/L.", "10 mg/L", "10", "mg/L", False),
        ("Water analysis: Cl−>=10 mg/L.", "10 mg/L", "10", "mg/L", False),
        ("Water analysis: Cl−>=10 mg/L.", "=10 mg/L", "10", "mg/L", False),
        ("Water analysis: Cl−>=10 mg/L.", ">=10 mg/L", "10", "mg/L", True),
        ("Water analysis: Cl->=10 mg/L.", "10 mg/L", "10", "mg/L", False),
        ("Water analysis: Cl->=10 mg/L.", "=10 mg/L", "10", "mg/L", False),
        ("Doses > = 10 mg were excluded.", "10 mg", "10", "mg", False),
        ("Doses ＞＝ 10 mg were excluded.", "10 mg", "10", "mg", False),
        ("Doses ＞＝ 10 mg were excluded.", "＝ 10 mg", "10", "mg", False),
    ],
)
def test_verify_rejects_a_value_cropped_from_its_bound_or_uncertainty(
    text: str, quote: str, value: str, unit: str, supported: bool
) -> None:
    workspace = _seed_corpus("bounds")
    with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
        db.execute("UPDATE chunks SET text=? WHERE id=300", (text,))
        db.commit()
    options = ["--quote", quote, f"--value={value}", "--unit", unit]
    response = runner.invoke(
        app, ["verify", "paper:3#chunk:0", *options, "--corpus", "bounds", "--json"]
    )
    assert response.exit_code == (0 if supported else 7), response.output
    assert json.loads(response.stdout)["claims"][0]["supported"] is supported


@pytest.mark.parametrize("bound", [">", ">="])
def test_verify_preserves_the_charge_before_a_bound(bound: str) -> None:
    workspace = _seed_corpus("water")
    with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
        db.execute(
            "UPDATE chunks SET text=? WHERE id=300", (f"Water analysis: Cl−{bound}10 mg/L.",)
        )
        db.commit()
    args = ["verify", "paper:3#chunk:0", "--corpus", "water", "--json", "--quote"]
    quote = f"{bound}10 mg/L"
    for fragment, condition, code in [(quote, "Cl−", 0), ("Cl−", quote, 0), ("Cl−", "10 mg/L", 7)]:
        result = runner.invoke(app, [*args, fragment, "--condition", condition])
        assert result.exit_code == code, result.output


def test_verify_refuses_malformed_batch_and_wrong_location(tmp_path: Path) -> None:
    _seed_corpus("gauges", with_faiss=False)
    path = tmp_path / "bad.jsonl"
    path.write_text('\n{"quote":"no handle"}', encoding="utf-8")
    bad = runner.invoke(app, ["verify", "--claims", str(path), "--corpus", "gauges", "--json"])
    assert bad.exit_code == 2 and "line 2" in json.loads(bad.stderr)["error"]["message"]
    for handle in (
        "paper:3",
        "paper:9999999999999999999999#chunk:0",
        "paper:3#chunk:0~bad",
        "file:manuals/assay.pdf#p:999#chunk:0",
    ):
        result = runner.invoke(
            app,
            ["verify", handle, "--quote", "Calibrate flow cell", "--corpus", "gauges", "--json"],
        )
        assert result.exit_code == 7 and not json.loads(result.stdout)["ok"]


@pytest.mark.parametrize(
    ("query", "literal"),
    [
        ("7.4", '"7.4"'),
        ("0.015", '"0.015"'),
        ("SOS1's", "SOS1"),
        ("SOS1’s", "SOS1"),
        ("What's the k_off?", "k_off"),
        ("U.S. KRAS", "KRAS"),
        ("U.S KRAS", "KRAS"),
        ("-7.4", '"-7.4"'),
        ("0.015s", '"0.015s"'),
        ("1.5e-3", '"1.5e-3"'),
    ],
)
def test_exact_search_keeps_decimals_and_possessives_whole(query: str, literal: str) -> None:
    workspace = _seed_corpus("tokens")
    with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
        db.execute("UPDATE chunks SET text=? WHERE id=300", ("-7.4 mV after 0.015s at 1.5e-3 M",))
        db.commit()

    def matches(text: str) -> tuple[int, list[int]]:
        response = runner.invoke(
            app, ["retrieve", "--corpus", "tokens", "--mode", "exact", "--json", "--", text]
        )
        assert response.exit_code == 0, response.output
        data = json.loads(response.stdout)
        return data["total_matches"], sorted(r["chunk_id"] for r in data["results"])

    assert matches(query) == matches(literal)
    assert matches(query)[0] > 0


def test_batch_exact_keeps_independent_results_order_and_budgets(tmp_path: Path) -> None:
    _seed_corpus("batch")
    queries = ["SH2", "nonexistent-token", "SH2", "Calibrate"]
    query_file = tmp_path / "queries.jsonl"
    query_file.write_text("\n".join(json.dumps({"query": q}) for q in queries), encoding="utf-8")
    flags = ["--mode", "exact", "--corpus", "batch", "--max-chars", "20", "--json"]
    expected = [json.loads(runner.invoke(app, ["retrieve", q, *flags]).stdout) for q in queries]
    batch = runner.invoke(app, ["retrieve", "--queries", str(query_file), *flags])
    assert batch.exit_code == 0, batch.output
    assert json.loads(batch.stdout)["results"] == expected
    query_file.write_text('{"query":"ok"}\n{"query":0}\n', encoding="utf-8")
    invalid = runner.invoke(app, ["retrieve", "--queries", str(query_file), *flags])
    assert invalid.exit_code == 2 and invalid.stdout == ""
    assert json.loads(invalid.stderr)["error"]["details"]["line"] == 2
    query_file.write_text(r'{"query":"\ud800"}', encoding="utf-8")
    invalid = runner.invoke(app, ["retrieve", "--queries", str(query_file), *flags])
    assert invalid.exit_code == 2 and json.loads(invalid.stderr)["error"]["details"]["line"] == 1
    both = runner.invoke(app, ["retrieve", "query", "--queries", str(query_file), *flags])
    assert both.exit_code == 2 and json.loads(both.stderr)["error"]["code"] == "invalid_argument"

    from chatty.rag.retrieval import retrieve_passage_batch

    for mode in ("exact", "semantic", "hybrid"):
        assert retrieve_passage_batch(tmp_path, [], mode=mode) == []


class TestCitationHandles:
    """Verify stable citation handle formatting rules."""

    def test_saved_passage_detects_changed_moved_and_missing_text(self) -> None:
        workspace = _seed_corpus("revision")
        flags = ["--corpus", "revision", "--json"]
        hit = runner.invoke(app, ["retrieve", "SH2", "--mode", "exact", "--max-chars", "7", *flags])
        [row] = json.loads(hit.stdout)["results"]
        saved = row["evidence_handle"]
        assert saved.startswith("evidence:v1:" + row["handle"] + "~") and row["text_truncated"]
        result = runner.invoke(app, ["context", saved, "--window", "0", *flags])
        [center] = json.loads(result.stdout)["chunks"]
        assert center["evidence_handle"] == saved and "45 nM" in center["text"]
        mismatch = runner.invoke(app, ["context", saved, "1", *flags])
        assert (
            mismatch.exit_code == 2
            and json.loads(mismatch.stderr)["error"]["code"] == "invalid_argument"
        )
        with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
            db.execute("UPDATE chunks SET ord=8 WHERE id=200")
            db.execute(
                "INSERT INTO chunks(id,paper_id,ord,text) VALUES (201,2,0,'new measurement')"
            )
            db.commit()
        stale = runner.invoke(app, ["paper", saved, *flags])
        error = json.loads(stale.stderr)["error"]
        assert stale.exit_code == 5 and error["code"] == "stale_handle"
        [remedy] = error["remedies"]
        assert remedy == {"kind": "use_handle", "handle": saved.replace("#chunk:0~", "#chunk:8~")}
        result = runner.invoke(app, ["context", remedy["handle"], "--window", "0", *flags])
        assert json.loads(result.stdout)["chunks"][0]["text"] == center["text"]
        with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
            db.execute("DELETE FROM chunks WHERE id=200")
            db.commit()
        missing = runner.invoke(app, ["context", saved, *flags])
        error = json.loads(missing.stderr)["error"]
        assert (
            missing.exit_code == 5 and error["code"] == "stale_handle" and "remedies" not in error
        )

    def test_citation_handle_precedence_and_fragments(self) -> None:
        assert paper_handle(1, pmcid="PMC123", pmid="456") == "pmcid:PMC123"
        assert paper_handle(1, pmid="456", doi="10.1/x") == "pmid:456"
        assert paper_handle(1, doi="10.1/x", source_path="a.pdf") == "file:a.pdf"
        assert paper_handle(1, doi="10.1/x", doc_id="record") == "paper:1"
        assert paper_handle(1, source_path="manuals/paper.pdf") == "file:manuals/paper.pdf"
        assert paper_handle(7) == "paper:7"

        assert chunk_handle(1, 14, pmcid="PMC123") == "pmcid:PMC123#chunk:14"
        assert chunk_handle(3, 0, source_path="paper.pdf", page=6) == "file:paper.pdf#p:6"
        assert chunk_handle(3, 2, source_path="notes.md", page=None) == "file:notes.md#chunk:2"

    def test_duplicate_doi_cannot_point_a_citation_to_another_record(self) -> None:
        path = _seed_corpus("duplicate-doi")
        with closing(sqlite3.connect(path / "sqlite/litkit.sqlite3")) as db:
            db.execute(
                "UPDATE papers SET pmcid=NULL, pmid=NULL, source_path=NULL, doi='10.1234/same' WHERE id IN (1,2)"
            )
            db.commit()
        flags = ["--corpus", "duplicate-doi", "--json"]
        hit = runner.invoke(app, ["retrieve", "SH2", "--mode", "exact", *flags])
        passage = json.loads(hit.stdout)["results"][0]
        assert passage["handle"] == "paper:2#chunk:0"
        read = runner.invoke(app, ["paper", passage["handle"], *flags])
        assert json.loads(read.stdout)["paper"]["paper_id"] == passage["paper_id"] == 2
        ambiguous = runner.invoke(app, ["paper", "doi:10.1234/same#chunk:0", *flags])
        assert ambiguous.exit_code == 5
        error = json.loads(ambiguous.stderr)["error"]
        assert error["code"] == "ambiguous_identifier" and set(error["details"]["candidates"]) == {
            "paper:1",
            "paper:2",
        }

    def test_duplicate_full_paths_use_distinct_handles_and_keep_source_metadata(self) -> None:
        workspace = _seed_corpus("duplicate-file")
        with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
            db.execute(
                "UPDATE papers SET pmcid=NULL, pmid=NULL, source_path='same.pdf' WHERE id IN (1,2)"
            )
            db.execute("UPDATE chunks SET page=2 WHERE paper_id IN (1,2)")
            db.commit()
        flags = ["--corpus", "duplicate-file", "--json"]

        def read(*args: str) -> dict[str, Any]:
            result = runner.invoke(app, [*args, *flags])
            assert result.exit_code == 0, result.output
            payload = json.loads(result.stdout)
            assert isinstance(payload, dict)
            return payload

        [hit] = read("retrieve", "SH2", "--mode", "exact", "--limit", "1")["results"]
        assert (hit["handle"], hit["source_path"], hit["page"]) == (
            "paper:2#chunk:0",
            "same.pdf",
            2,
        )
        paper = read("paper", hit["handle"])
        assert (
            paper["paper"]["handle"] == "paper:2" and paper["chunks"][0]["handle"] == hit["handle"]
        )
        ctx = read("context", hit["handle"], "0", "--window", "0")
        assert ctx["paper"]["handle"] == "paper:2" and ctx["chunks"][0]["text"] == hit["text"]
        papers = read("search", "papers", "same.pdf", "--mode", "exact")["papers"]
        assert {p["handle"] for p in papers if p["source_path"] == "same.pdf"} == {
            "paper:1",
            "paper:2",
        }

        saved = hit["evidence_handle"]
        with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
            db.execute("UPDATE papers SET doc_id='replacement' WHERE id=2")
            db.commit()
        changed = runner.invoke(app, ["paper", saved, *flags])
        assert (
            changed.exit_code == 5 and json.loads(changed.stderr)["error"]["code"] == "stale_handle"
        )

    def test_table_detection(self) -> None:
        assert is_table_chunk("Table 2", "Some values") is True
        assert is_table_chunk(None, "| A | B |\n| --- | --- |\n| 1 | 2 |") is True
        assert is_table_chunk("Results", "Table 1: Summary of rate constants") is True
        assert is_table_chunk("Methods", "Plain methods paragraph without tables.") is False


class TestActionableErrors:
    @pytest.mark.parametrize("option", [["--mode", "exakt"], ["--mode=exakt"]])
    def test_parser_errors_with_json(self, option: list[str]) -> None:
        result = runner.invoke(app, ["retrieve", "test", *option, "--json"])
        assert result.exit_code == EXIT_USAGE
        assert result.stdout == ""
        error = json.loads(result.stderr)["error"]
        assert error["code"] == "invalid_argument"
        assert error["details"] == {
            "option": "--mode",
            "value": "exakt",
            "allowed_values": ["hybrid", "semantic", "exact"],
        }
        assert error["remedies"] == [{"kind": "use_value", "option": "--mode", "value": "exact"}]
        plain = runner.invoke(app, ["retrieve", "test", *option])
        assert plain.exit_code == EXIT_USAGE and not plain.stderr.lstrip().startswith("{")

    def test_nested_and_positional_usage_errors(self) -> None:
        nested = runner.invoke(app, ["search", "papers", "test", "--limt", "2", "--json"])
        assert nested.exit_code == EXIT_USAGE
        assert json.loads(nested.stderr)["error"]["details"]["option"] == "--limt"
        positional = runner.invoke(app, ["context", "test", "two", "--json"])
        assert positional.exit_code == EXIT_USAGE
        assert json.loads(positional.stderr)["error"]["details"]["value"] == "two"
        literal = runner.invoke(app, ["context", "test", "--", "--json"])
        assert literal.exit_code == EXIT_USAGE and not literal.stderr.lstrip().startswith("{")

    def test_missing_argument_and_conflicting_options(self) -> None:
        result = runner.invoke(app, ["retrieve", "--json"])
        assert result.exit_code == EXIT_USAGE
        assert json.loads(result.stderr)["error"]["details"] == {"option": "query", "value": None}
        conflict = runner.invoke(
            app, ["index", "docs", "--rich", "--pdf-backend", "fast", "--json"]
        )
        assert conflict.exit_code == EXIT_USAGE
        assert json.loads(conflict.stderr)["error"]["remedies"][0]["value"] == "docling"
        limit = runner.invoke(app, ["retrieve", "query", "--limit", "-1", "--json"])
        assert json.loads(limit.stderr)["error"]["details"]["minimum"] == 1

    def test_json_flag_as_data_and_command_corrections(self) -> None:
        plain = runner.invoke(app, ["corpus", "create", "foo", "--description", "--json", "--oops"])
        assert plain.exit_code == EXIT_USAGE and not plain.stderr.lstrip().startswith("{")
        group = runner.invoke(app, ["corpus", "statuz", "foo", "--json"])
        assert {"kind": "use_command", "command": "status"} in json.loads(group.stderr)["error"][
            "remedies"
        ]
        missing_value = runner.invoke(app, ["retrieve", "test", "--json", "--mode"])
        assert json.loads(missing_value.stderr)["error"]["details"] == {
            "option": "--mode",
            "value": None,
            "allowed_values": ["hybrid", "semantic", "exact"],
        }

    @pytest.mark.parametrize("tail", [["--limt", "3", "--mode"], ["--json=0"]])
    def test_multiple_bad_options_keep_requested_json(self, tail: list[str]) -> None:
        result = runner.invoke(app, ["retrieve", "q", "--json", *tail])
        assert (
            result.exit_code == EXIT_USAGE
            and json.loads(result.stderr)["error"]["code"] == "invalid_argument"
        )

    def test_page_handle_retry_and_extreme_chunk_ordinals(self) -> None:
        workspace = _seed_corpus("manual")
        with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as conn:
            conn.execute(
                "INSERT INTO chunks (id, paper_id, ord, text) VALUES (301, 3, -1, 'abstract')"
            )
            conn.commit()
        flags = ["--corpus", "manual", "--json"]
        for identifier in ("paper:٣", "３"):
            legacy = runner.invoke(app, ["paper", identifier, *flags])
            assert json.loads(legacy.stdout)["paper"]["paper_id"] == 3
        maximum = runner.invoke(app, ["context", "file:manuals/assay.pdf", str(2**63 - 1), *flags])
        error = json.loads(maximum.stderr)["error"]
        assert error["details"]["close_matches"] == ["file:manuals/assay.pdf#p:6"]
        assert error["remedies"] == [
            {"kind": "use_chunk", "paper": "file:manuals/assay.pdf#p:6", "chunk_ord": 0}
        ]
        huge = runner.invoke(app, ["context", "file:manuals/assay.pdf", str(2**63), *flags])
        assert (
            huge.exit_code == EXIT_USAGE
            and json.loads(huge.stderr)["error"]["code"] == "invalid_argument"
        )

    def test_not_found_suggestions_work_in_a_retry(self) -> None:
        _seed_corpus("kras-signaling")
        result = runner.invoke(app, ["corpus", "status", "kras", "--json"])
        error = json.loads(result.stderr)["error"]
        assert error["details"]["close_matches"] == ["kras-signaling"]
        assert error["remedies"] == [{"kind": "use_name", "name": "kras-signaling"}]
        flags = ["--corpus", "kras-signaling", "--json"]
        missing = runner.invoke(app, ["paper", "pmcid:PMC1234568", *flags])
        err = json.loads(missing.stderr)["error"]
        assert "pmcid:PMC1234567" in err["details"]["close_matches"]
        handle = err["remedies"][0]["handle"]
        assert runner.invoke(app, ["paper", handle, *flags]).exit_code == 0
        chunk = runner.invoke(app, ["context", handle, "7", *flags])
        remedy = json.loads(chunk.stderr)["error"]["remedies"][0]
        retry = runner.invoke(app, ["context", remedy["paper"], str(remedy["chunk_ord"]), *flags])
        assert retry.exit_code == 0 and json.loads(retry.stdout)["center_ord"] == 4


class TestSearchPapersCLI:
    """Test `chatty search papers` with filters, modes, legacy DBs, and budgets."""

    def test_search_papers_exact_and_year_filter(self) -> None:
        _seed_corpus("kras-search", extended_schema=True, with_faiss=False)

        res = runner.invoke(
            app,
            [
                "search",
                "papers",
                "KRAS G12C SOS1",
                "--corpus",
                "kras-search",
                "--year-from",
                "2020",
                "--limit",
                "5",
                "--json",
            ],
        )
        assert res.exit_code == 0, (res.stdout, res.stderr)
        data = json.loads(res.stdout)
        assert data["corpus"] == "kras-search"
        assert data["effective_mode"] == "exact"
        assert data["total_returned"] == 1
        paper = data["papers"][0]
        assert paper["handle"] == "pmcid:PMC1234567"
        assert paper["year"] == 2022
        assert paper["doi"] == "10.1038/s41586-022-00001-0"
        assert paper["chunk_count"] == 5

    def test_search_papers_hybrid_merges_stage1_semantic(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _seed_corpus("kras-hybrid", extended_schema=True, with_faiss=True)
        monkeypatch.setattr(
            "chatty.rag.retrieval._stage1_semantic_paper_ids",
            lambda _ws, _q, _k: [2, 1],
        )
        res = runner.invoke(
            app,
            ["search", "papers", "signaling", "--corpus", "kras-hybrid", "--limit", "10", "--json"],
        )
        assert res.exit_code == 0
        data = json.loads(res.stdout)
        assert data["effective_mode"] == "hybrid"
        ids = [p["paper_id"] for p in data["papers"]]
        assert set(ids) == {1, 2}

    def test_search_papers_semantic_requires_faiss_index(self) -> None:
        _seed_corpus("no-faiss", extended_schema=True, with_faiss=False)
        res = runner.invoke(
            app,
            [
                "search",
                "papers",
                "KRAS",
                "--corpus",
                "no-faiss",
                "--mode",
                "semantic",
                "--json",
            ],
        )
        assert res.exit_code == EXIT_INDEX_NOT_BUILT
        assert json.loads(res.stderr)["error"]["code"] == "index_not_built"

    def test_search_papers_legacy_db_year_filter_warns_honestly(self) -> None:
        _seed_corpus("legacy-db", extended_schema=False, with_faiss=False)
        res = runner.invoke(
            app,
            [
                "search",
                "papers",
                "gauge",
                "--corpus",
                "legacy-db",
                "--year-from",
                "2020",
                "--json",
            ],
        )
        assert res.exit_code == 0
        data = json.loads(res.stdout)
        assert data["total_returned"] == 0
        assert any("year" in w for w in data.get("warnings", []))


class TestRetrieveCLI:
    """Test `chatty retrieve` across exact, semantic, hybrid, section, and budget flags."""

    def test_exact_search_preserves_underscores_and_scientific_tokens(self) -> None:
        _seed_corpus("kras-ret", extended_schema=True, with_faiss=False)

        # k_off must NOT match kXoff (SQLite '_' wildcard must be escaped!).
        res = runner.invoke(
            app,
            ["retrieve", "k_off", "--corpus", "kras-ret", "--mode", "exact", "--json"],
        )
        assert res.exit_code == 0, (res.stdout, res.stderr)
        data = json.loads(res.stdout)
        chunk_ids = [r["chunk_id"] for r in data["results"]]
        assert 102 in chunk_ids
        assert 104 in chunk_ids
        assert 103 not in chunk_ids
        handles = {r["chunk_id"]: r["handle"] for r in data["results"]}
        assert handles[102] == "pmcid:PMC1234567#chunk:2"

    def test_exact_offset_counts_and_returns_each_match_once(self) -> None:
        workspace = _seed_corpus("pages", with_faiss=False)
        with closing(sqlite3.connect(workspace / "sqlite" / "litkit.sqlite3")) as conn:
            conn.executemany(
                "INSERT INTO chunks (id, paper_id, ord, text) VALUES (?, 1, ?, ?)",
                [
                    (1000 + i, 100 + i, "Needle " + ("x" * (100 if i % 2 else 1)))
                    for i in range(505)
                ],
            )
            conn.commit()
        args = ["retrieve", "Needle", "--corpus", "pages", "--mode", "exact", "--json"]

        def page(offset: int, *options: str) -> dict[str, Any]:
            res = runner.invoke(app, [*args, "--offset", str(offset), *options])
            assert res.exit_code == 0, res.stderr
            payload: dict[str, Any] = json.loads(res.stdout)
            return payload

        first = page(0, "--limit", "10", "--max-chars", "32")
        assert first["total_matches"] == 505
        assert first["next_offset"] == first["total_returned"] == 2
        last = page(first["next_offset"], "--limit", "510", "--max-chars", "60000")
        assert last["next_offset"] is None
        assert [item["chunk_id"] for item in first["results"] + last["results"]] == list(
            range(1000, 1505)
        )
        beyond = page(900)
        assert (
            beyond["total_matches"] == 505
            and beyond["results"] == []
            and beyond["next_offset"] is None
        )

    def test_retrieve_section_filter_and_file_page_handle(self) -> None:
        _seed_corpus("kras-sec", extended_schema=True, with_faiss=False)
        res = runner.invoke(
            app,
            [
                "retrieve",
                "Kd",
                "--corpus",
                "kras-sec",
                "--mode",
                "exact",
                "--section",
                "Methods",
                "--json",
            ],
        )
        assert res.exit_code == 0
        data = json.loads(res.stdout)
        assert data["total_returned"] == 1
        hit = data["results"][0]
        assert hit["handle"] == "file:manuals/assay.pdf#p:6"
        assert hit["section"] == "Methods"

    def test_retrieve_max_chars_truncation_and_empty_json_exit_zero(self) -> None:
        _seed_corpus("kras-cap", extended_schema=True, with_faiss=False)

        capped = runner.invoke(
            app,
            [
                "retrieve",
                "KRAS",
                "--corpus",
                "kras-cap",
                "--mode",
                "exact",
                "--max-chars",
                "30",
                "--json",
            ],
        )
        assert capped.exit_code == 0
        data = json.loads(capped.stdout)
        assert data["truncated"] is True
        assert data["total_returned"] == 1
        assert data["results"][0]["text_truncated"] is True
        assert len(data["results"][0]["text"]) <= 30

        empty = runner.invoke(
            app,
            [
                "retrieve",
                "NONEXISTENT_TOKEN_XYZ",
                "--corpus",
                "kras-cap",
                "--mode",
                "exact",
                "--json",
            ],
        )
        assert empty.exit_code == 0
        assert json.loads(empty.stdout)["total_returned"] == 0

    def test_retrieve_hybrid_rrf_and_plain_format_preserved(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _seed_corpus("kras-hyb", extended_schema=True, with_faiss=True)
        monkeypatch.setattr(LitkitProvider, "_check_litkit_installed", lambda _self: None)
        monkeypatch.setattr(
            LitkitProvider,
            "retrieve_with_shortlist",
            lambda _self, _q: (
                [
                    RetrievedChunk(
                        chunk_id=102,
                        text="Measured KRAS G12C GDP dissociation rate k_off = 0.015 s^-1 with 1 uM SOS1.",
                        paper_title="Kinetic analysis of KRAS G12C activation by SOS1",
                        pmid="34567890",
                        pmcid="PMC1234567",
                    ),
                    RetrievedChunk(
                        chunk_id=100,
                        text="Introduction to KRAS G12C oncogenic signaling.",
                        paper_title="Kinetic analysis of KRAS G12C activation by SOS1",
                        pmid="34567890",
                        pmcid="PMC1234567",
                    ),
                ],
                [1, 2, 3],
            ),
        )

        hyb = runner.invoke(
            app,
            [
                "retrieve",
                "KRAS G12C k_off",
                "--corpus",
                "kras-hyb",
                "--mode",
                "hybrid",
                "--limit",
                "3",
                "--json",
            ],
        )
        assert hyb.exit_code == 0, (hyb.stdout, hyb.stderr)
        data = json.loads(hyb.stdout)
        assert data["result_scope"] == "ranked_shortlist" and "next_offset" not in data
        assert data["results"][0]["chunk_id"] == 102
        assert data["results"][0]["match_type"] == "hybrid"
        assert data["results"][0]["handle"] == "pmcid:PMC1234567#chunk:2"

        # Plain output matches existing contract expected by quickstart & release verify.
        plain = runner.invoke(app, ["retrieve", "KRAS G12C k_off", "--corpus", "kras-hyb"])
        assert plain.exit_code == 0
        assert (
            "Kinetic analysis of KRAS G12C activation by SOS1 · PMC1234567 · 34567890 [chunk 102]"
            in plain.stdout
        )

    def test_hybrid_exact_matches_stay_within_stage1_shortlist(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _seed_corpus("kras-shortlist", extended_schema=True, with_faiss=True)
        monkeypatch.setattr(LitkitProvider, "_check_litkit_installed", lambda _self: None)
        monkeypatch.setattr(
            LitkitProvider,
            "retrieve_with_shortlist",
            lambda _self, _q: (
                [
                    RetrievedChunk(
                        chunk_id=200,
                        text="SHP-2 SH2 domains bind PD-1 with Kd = 45 nM.",
                        paper_title="PD-1 recruitment of SHP-2 in T cells",
                        pmid="31111111",
                        pmcid="PMC9999999",
                    )
                ],
                [2],
            ),
        )

        res = runner.invoke(
            app,
            ["retrieve", "KRAS G12C Kd", "--corpus", "kras-shortlist", "--json"],
        )
        assert res.exit_code == 0, (res.stdout, res.stderr)
        # The KRAS chunks of paper 1 match exactly, but Stage 1 did not shortlist it.
        assert [hit["paper_id"] for hit in json.loads(res.stdout)["results"]] == [2]

    def test_exact_question_ignores_sentence_case_stopwords(self) -> None:
        _seed_corpus("kras-question", extended_schema=True, with_faiss=False)
        res = runner.invoke(
            app,
            [
                "retrieve",
                "How do I calibrate the flow cell?",
                "--corpus",
                "kras-question",
                "--mode",
                "exact",
                "--json",
            ],
        )
        assert res.exit_code == 0, (res.stdout, res.stderr)
        # "I" would otherwise match every passage containing the letter i.
        assert [hit["chunk_id"] for hit in json.loads(res.stdout)["results"]] == [300]

    def test_retrieve_missing_index_emits_structured_error(self) -> None:
        runner.invoke(app, ["corpus", "create", "empty-corpus", "--json"])
        res = runner.invoke(app, ["retrieve", "KRAS", "--corpus", "empty-corpus", "--json"])
        assert res.exit_code == EXIT_INDEX_NOT_BUILT
        assert res.stdout.strip() == ""
        err = json.loads(res.stderr)
        assert err["error"]["code"] == "index_not_built"


class TestContextAndPaperCLI:
    """Test `chatty context` and `chatty paper` progressive drill-down commands."""

    def test_context_metadata_abstract_is_opt_in(self) -> None:
        _seed_corpus("context-abstract", with_faiss=False)
        args = ["context", "paper:1", "0", "--corpus", "context-abstract", "--json"]
        brief = json.loads(runner.invoke(app, args).stdout)
        full = json.loads(runner.invoke(app, [*args, "--abstract"]).stdout)
        assert "abstract" not in brief["paper"]
        assert "nucleotide exchange" in full["paper"]["abstract"]
        assert brief["chunks"] == full["chunks"]

    def test_abstract_ordinal_round_trips_through_context(self) -> None:
        workspace = _seed_corpus("abstract")
        with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as conn:
            conn.execute("UPDATE chunks SET ord=-1 WHERE id=100")
            conn.commit()
        result = runner.invoke(
            app,
            [
                "context",
                "--corpus",
                "abstract",
                "--window",
                "0",
                "--max-chars",
                "500",
                "--json",
                "pmcid:PMC1234567#chunk:-1",
            ],
        )
        assert result.exit_code == 0, result.output
        [chunk] = json.loads(result.stdout)["chunks"]
        assert chunk["is_center"] and chunk["handle"] == "pmcid:PMC1234567#chunk:-1"

    def test_context_reads_a_page_and_checks_an_explicit_ordinal(self) -> None:
        workspace = _seed_corpus("pages", extended_schema=False)
        with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as conn:
            conn.execute("INSERT INTO chunks VALUES (12,1,2,'Another paragraph.',2,1)")
            conn.commit()
        flags = ["--corpus", "pages", "--json"]
        page = "file:manuals/gauge.pdf#p:2"
        result = runner.invoke(app, ["context", page, *flags])
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout)
        assert data["center_ord"] is None and data["window"] is None
        assert [c["chunk_ord"] for c in data["chunks"]] == [0, 2]
        assert all(c["page"] == 2 and not c["is_center"] for c in data["chunks"])
        clipped = runner.invoke(app, ["context", page, "--max-chars", "5", *flags])
        short = json.loads(clipped.stdout)
        assert short["truncated"] and len(short["chunks"][0]["text"]) <= 5
        assert short["chunks"][0]["evidence_handle"] == data["chunks"][0]["evidence_handle"]
        good = runner.invoke(app, ["context", page, "2", "--window", "0", *flags])
        assert json.loads(good.stdout)["center_ord"] == 2
        wrong = runner.invoke(app, ["context", page, "1", *flags])
        assert wrong.exit_code == EXIT_USAGE
        error = json.loads(wrong.stderr)["error"]
        assert error["code"] == "invalid_argument" and "on page 3" in error["message"]
        absent = runner.invoke(app, ["context", "file:manuals/gauge.pdf#p:20", *flags])
        assert absent.exit_code == EXIT_NOT_FOUND
        for args in (["paper:1#chunk:0", "1"], ["paper:1"]):
            invalid = runner.invoke(app, ["context", *args, *flags])
            assert invalid.exit_code == EXIT_USAGE
            assert json.loads(invalid.stderr)["error"]["code"] == "invalid_argument"

    def test_context_accepts_chunk_id_and_reports_ambiguous_ordinals(self) -> None:
        workspace = _seed_corpus("ambiguous", extended_schema=False)
        flags = ["--corpus", "ambiguous", "--window", "0", "--json"]
        result = runner.invoke(app, ["context", "paper:1#chunk_id:11", *flags])
        assert json.loads(result.stdout)["center_ord"] == 1
        with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as conn:
            conn.execute("INSERT INTO chunks VALUES (12,1,1,'Alternative text.',2,1)")
            conn.commit()
        result = runner.invoke(app, ["context", "paper:1#chunk:1", *flags])
        assert (
            result.exit_code == 5
            and json.loads(result.stderr)["error"]["code"] == "ambiguous_identifier"
        )
        for args in (["paper:1#chunk_id:11"], ["paper:1#p:3"], ["paper:1#p:3", "1"]):
            result = runner.invoke(app, ["context", *args, *flags])
            assert result.exit_code == 0, result.output
            [row] = json.loads(result.stdout)["chunks"]
            assert row["chunk_id"] == 11 and "evidence_handle" not in row
            assert row["handle"] == "file:manuals/gauge.pdf#chunk_id:11"
            verify = runner.invoke(
                app, ["verify", row["handle"], "--quote", "Mon", "--corpus", "ambiguous", "--json"]
            )
            assert json.loads(verify.stdout)["ok"]

    def test_context_expands_neighbor_window_and_respects_budget(self) -> None:
        _seed_corpus("kras-ctx", extended_schema=True, with_faiss=False)

        res = runner.invoke(
            app,
            ["context", "PMC1234567", "2", "--window", "1", "--corpus", "kras-ctx", "--json"],
        )
        assert res.exit_code == 0, (res.stdout, res.stderr)
        data = json.loads(res.stdout)
        assert data["paper"]["handle"] == "pmcid:PMC1234567"
        assert data["paper"]["chunk_count"] == 5
        assert data["ord_range"] == [1, 3]
        assert [c["chunk_ord"] for c in data["chunks"]] == [1, 2, 3]
        assert [c["is_center"] for c in data["chunks"]] == [False, True, False]

        # Negative window -> invalid_argument.
        neg = runner.invoke(
            app,
            ["context", "1", "2", "--window", "-1", "--corpus", "kras-ctx", "--json"],
        )
        assert neg.exit_code == EXIT_USAGE
        assert json.loads(neg.stderr)["error"]["code"] == "invalid_argument"

        # Missing chunk ord -> not_found.
        miss = runner.invoke(
            app,
            ["context", "1", "99", "--corpus", "kras-ctx", "--json"],
        )
        assert miss.exit_code == EXIT_NOT_FOUND
        assert json.loads(miss.stderr)["error"]["code"] == "not_found"

    def test_paper_lookup_section_and_tables(self) -> None:
        _seed_corpus("kras-paper", extended_schema=True, with_faiss=False)

        # Accepts full chunk handle directly!
        res = runner.invoke(
            app,
            [
                "paper",
                "pmcid:PMC1234567#chunk:2",
                "--corpus",
                "kras-paper",
                "--section",
                "Methods",
                "--tables",
                "--json",
            ],
        )
        assert res.exit_code == 0, (res.stdout, res.stderr)
        data = json.loads(res.stdout)
        assert data["paper"]["pmcid"] == "PMC1234567"
        assert data["paper"]["available_sections"] == [
            "Introduction",
            "Methods",
            "Results",
            "Table 1",
        ]
        assert [c["chunk_ord"] for c in data["chunks"]] == [1, 2]
        assert len(data["tables"]) == 1
        assert data["tables"][0]["handle"] == "pmcid:PMC1234567#chunk:4"

        # --tables alone returns table chunks in both chunks and tables.
        tbl_only = runner.invoke(
            app,
            ["paper", "10.1038/s41586-022-00001-0", "--corpus", "kras-paper", "--tables", "--json"],
        )
        assert tbl_only.exit_code == 0
        tbl_data = json.loads(tbl_only.stdout)
        assert [c["chunk_ord"] for c in tbl_data["chunks"]] == [4]

        # Lookup local file by basename.
        local = runner.invoke(app, ["paper", "assay.pdf", "--corpus", "kras-paper", "--json"])
        assert local.exit_code == 0
        assert json.loads(local.stdout)["paper"]["handle"] == "file:manuals/assay.pdf"

        # Unknown paper -> not_found.
        missing = runner.invoke(app, ["paper", "PMC0000000", "--corpus", "kras-paper", "--json"])
        assert missing.exit_code == EXIT_NOT_FOUND
        assert json.loads(missing.stderr)["error"]["code"] == "not_found"

    def test_paper_legacy_db_heading_section_and_pipe_table(self) -> None:
        _seed_corpus("legacy-paper", extended_schema=False, with_faiss=False)
        res = runner.invoke(
            app,
            [
                "paper",
                "file:manuals/gauge.pdf",
                "--corpus",
                "legacy-paper",
                "--section",
                "Methods",
                "--tables",
                "--json",
            ],
        )
        assert res.exit_code == 0
        data = json.loads(res.stdout)
        assert [c["chunk_ord"] for c in data["chunks"]] == [0]
        assert [t["chunk_ord"] for t in data["tables"]] == [1]
        assert data["tables"][0]["handle"] == "file:manuals/gauge.pdf#p:3"
        assert any("chunks.section" in w for w in data.get("warnings", []))


SKILL_GUIDE = Path(__file__).resolve().parents[1] / "docs/agent-skill/SKILL.md"


def test_agent_skill_md_documents_core_workflows() -> None:
    content = SKILL_GUIDE.read_text(encoding="utf-8")
    assert content.startswith("---\n")
    research, documents = content.split("## Local document examples", 1)
    assert "## Research mode" in research and "## Handle JSON results" in research
    assert "chatty verify" in research and "gosling-los-alamos-excerpt.pdf" in documents
    for required in (
        "chatty corpus list --json",
        "--dry-run --json",
        "chatty search papers",
        "chatty retrieve",
        "chatty context",
        "chatty paper",
        "--tables",
        "--yes",
        "offline_mode",
        "index_not_built",
        "pmcid:PMC",
        "file:",
        "chatty doctor",
    ):
        assert required in content, f"Missing {required!r} in SKILL.md"


def _guide_commands() -> list[list[str]]:
    content = SKILL_GUIDE.read_text(encoding="utf-8").replace("\\\n", " ")
    commands = []
    for block in re.findall(r"^```[^\n]*\n(.*?)^```$", content, re.MULTILINE | re.DOTALL):
        for line in block.splitlines():
            if line.lstrip().startswith("chatty "):
                commands.append(shlex.split(line)[1:])
    assert commands, "Expected Chatty examples in the agent guide"
    return commands


@pytest.mark.parametrize("args", _guide_commands(), ids=shlex.join)
def test_agent_skill_example(args: list[str]) -> None:
    assert "--json" in args
    if args[0] == "index" or "--from-folder" in args:
        pytest.skip("Indexing needs embedding models and runs in the installed quickstart job")

    workspace = _seed_corpus("kras-signaling", with_faiss=False)
    # Publication years can be unknown even on a current schema.
    with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as conn:
        conn.execute("UPDATE papers SET year = NULL")
        conn.commit()
    if "demo" in args:
        assert runner.invoke(app, ["corpus", "create", "demo", "--example"]).exit_code == 0
    if args[:2] != ["corpus", "create"]:
        manuals = _seed_corpus("field-manuals", with_faiss=False)
        with closing(sqlite3.connect(manuals / "sqlite/litkit.sqlite3")) as conn:
            conn.executescript("""
                INSERT INTO papers (id, title, source_path) VALUES
                    (5, 'Field policy', 'field-policy.md');
                INSERT INTO chunks (id, paper_id, ord, text, page, section) VALUES
                    (500, 5, 0, 'Inspect the mounting bracket.', NULL, 'Installation');
            """)

    res = runner.invoke(app, args)
    # The fixture supports exact retrieval and has no FAISS indices or model cache.
    assert res.exit_code == (1 if args[0] == "doctor" else 0), (res.stdout, res.stderr)
    data = json.loads(res.stdout)
    paper = "pmcid:PMC1234567"
    page = "file:gosling-los-alamos-excerpt.pdf#p:26"
    match args:
        case ["corpus", "list", *_]:
            assert {c["name"] for c in data["corpora"]} == {"kras-signaling", "field-manuals"}
        case ["corpus", "status", *_]:
            assert data["papers_indexed"] > 0 and "papers" in data["metadata_columns"]
        case ["corpus", "create", *_]:
            assert data["managed"] and Path(data["path"]).is_dir()
        case ["doctor", *_]:
            assert data["ok"] is False and data["exit_code"] == 1
            assert any(not check["passed"] for check in data["retrieval_checks"])
        case ["search", "papers", *_]:
            assert paper in [p["handle"] for p in data["papers"]]
        case ["retrieve", *_]:
            expected = page if data["corpus"] == "demo" else f"{paper}#chunk:2"
            assert expected in [hit["handle"] for hit in data["results"] if hit["text"]]
        case ["verify", *_]:
            claim = data["claims"][0]
            assert data["ok"] and claim["handle"] == page and claim["quote_match"] == "exact"
        case ["context", *_]:
            if data["corpus"] == "demo":
                assert data["chunks"] and all(c["handle"] == page for c in data["chunks"])
            else:
                assert [c["handle"] for c in data["chunks"] if c["is_center"]] == [
                    f"{paper}#chunk:2"
                ]
        case ["paper", *_] if data["corpus"] == "field-manuals":
            assert data["section"] == "Installation"
            assert data["chunks"][0]["text"] == "Inspect the mounting bracket."
            assert data["chunks"][0]["handle"] == "file:field-policy.md#chunk:0"
        case ["paper", *_]:
            assert any(c["section"] == "Methods" for c in data["chunks"])
            assert any("0.015" in t["text"] for t in data["tables"])
        case _:
            pytest.fail(f"Add a result check for guide example: {shlex.join(args)}")


class TestRetrievalReviewRegressions:
    """Regression tests for large-corpus ranking, Unicode tokens, contiguity, and budgets."""

    def test_large_corpus_exact_search_does_not_drop_late_multi_term_matches(self) -> None:
        created = json.loads(
            runner.invoke(app, ["corpus", "create", "large-exact", "--json"]).stdout
        )
        ws = Path(created["path"])
        db_path = ws / "sqlite" / "litkit.sqlite3"
        with closing(sqlite3.connect(db_path)) as conn:
            conn.executescript(
                """
                CREATE TABLE papers (
                    id INTEGER PRIMARY KEY, doc_id TEXT, pmid TEXT, pmcid TEXT,
                    title TEXT, abstract TEXT, source_path TEXT, in_index INTEGER DEFAULT 1
                );
                CREATE TABLE chunks (
                    id INTEGER PRIMARY KEY, paper_id INTEGER NOT NULL, ord INTEGER NOT NULL,
                    text TEXT NOT NULL, page INTEGER, section TEXT, in_index INTEGER DEFAULT 1
                );
                """
            )
            # Insert 650 papers/chunks all mentioning 'KRAS', with the true multi-term
            # match at row 650 (beyond any naive LIMIT 500 window).
            for i in range(1, 650):
                conn.execute(
                    "INSERT INTO papers VALUES (?, ?, '', ?, ?, ?, NULL, 1)",
                    (i, f"PMC{i}", f"PMC{i}", f"KRAS review {i}", "General KRAS background."),
                )
                conn.execute(
                    "INSERT INTO chunks VALUES (?, ?, 0, ?, NULL, 'Introduction', 1)",
                    (i, i, f"KRAS signaling overview paragraph {i}."),
                )
            conn.execute(
                "INSERT INTO papers VALUES (650, 'PMC650', '', 'PMC650', 'KRAS G12C k_off kinetics', 'Exact KRAS G12C k_off assay.', NULL, 1)"
            )
            conn.execute(
                "INSERT INTO chunks VALUES (650, 650, 0, 'Measured KRAS G12C GDP dissociation rate k_off = 0.015 s^-1.', NULL, 'Methods', 1)"
            )
            conn.commit()

        p_res = runner.invoke(
            app,
            [
                "search",
                "papers",
                "KRAS G12C k_off",
                "--corpus",
                "large-exact",
                "--mode",
                "exact",
                "--limit",
                "5",
                "--json",
            ],
        )
        assert p_res.exit_code == 0
        assert json.loads(p_res.stdout)["papers"][0]["pmcid"] == "PMC650"

        c_res = runner.invoke(
            app,
            [
                "retrieve",
                "KRAS G12C k_off",
                "--corpus",
                "large-exact",
                "--mode",
                "exact",
                "--limit",
                "5",
                "--json",
            ],
        )
        assert c_res.exit_code == 0
        assert json.loads(c_res.stdout)["results"][0]["chunk_id"] == 650

    def test_unicode_greek_scientific_tokens_and_quoted_phrases(self) -> None:
        created = json.loads(
            runner.invoke(app, ["corpus", "create", "unicode-sci", "--json"]).stdout
        )
        ws = Path(created["path"])
        with closing(sqlite3.connect(ws / "sqlite" / "litkit.sqlite3")) as conn:
            conn.executescript(
                """
                CREATE TABLE papers (
                    id INTEGER PRIMARY KEY, doc_id TEXT, pmid TEXT, pmcid TEXT,
                    title TEXT, abstract TEXT, source_path TEXT, in_index INTEGER DEFAULT 1
                );
                CREATE TABLE chunks (
                    id INTEGER PRIMARY KEY, paper_id INTEGER NOT NULL, ord INTEGER NOT NULL,
                    text TEXT NOT NULL, page INTEGER, section TEXT, in_index INTEGER DEFAULT 1
                );
                INSERT INTO papers VALUES (1, 'PMC888', '', 'PMC888', 'TNF-α and IL-1β kinetics', 'ΔG measured at 5 μM.', NULL, 1);
                INSERT INTO chunks VALUES
                    (1, 1, 0, 'Binding of TNF-α and IL-1β with ΔG = -9.4 kcal/mol at 5 μM.', NULL, 'Results', 1),
                    (2, 1, 1, 'Unrelated paragraph mentioning m and g letters only.', NULL, 'Results', 1);
                """
            )
            conn.commit()

        for query in ("TNF-α", "μM", "ΔG", '"TNF-α and IL-1β"'):
            res = runner.invoke(
                app, ["retrieve", query, "--corpus", "unicode-sci", "--mode", "exact", "--json"]
            )
            assert res.exit_code == 0, (query, res.stderr)
            hits = json.loads(res.stdout)["results"]
            assert [h["chunk_id"] for h in hits] == [1], (query, hits)

    def test_context_max_chars_stays_contiguous_and_paper_shares_budget(self) -> None:
        created = json.loads(
            runner.invoke(app, ["corpus", "create", "budget-ctx", "--json"]).stdout
        )
        ws = Path(created["path"])
        with closing(sqlite3.connect(ws / "sqlite" / "litkit.sqlite3")) as conn:
            conn.executescript(
                """
                CREATE TABLE papers (
                    id INTEGER PRIMARY KEY, doc_id TEXT, pmid TEXT, pmcid TEXT,
                    title TEXT, abstract TEXT, source_path TEXT, in_index INTEGER DEFAULT 1
                );
                CREATE TABLE chunks (
                    id INTEGER PRIMARY KEY, paper_id INTEGER NOT NULL, ord INTEGER NOT NULL,
                    text TEXT NOT NULL, page INTEGER, section TEXT, in_index INTEGER DEFAULT 1
                );
                INSERT INTO papers VALUES (1, 'notes/issue#42.pdf', '', '', 'Hash Filename Paper', 'Abs', 'notes/issue#42.pdf', 1);
                INSERT INTO chunks VALUES
                    (10, 1, 0, 'short0', 1, 'Methods', 1),
                    (11, 1, 1, 'very long neighbor chunk that exceeds the remaining character budget easily', 1, 'Methods', 1),
                    (12, 1, 2, 'center', 2, 'Methods', 1),
                    (13, 1, 3, 'right1', 2, 'Methods', 1),
                    (14, 1, 4, 'Table 1: Params\n| A | B |\n| --- | --- |\n| 1 | 2 |', 3, 'Table 1', 1);
                """
            )
            conn.commit()

        # Context under tight max_chars must stay contiguous (must NOT include ord 0 while skipping ord 1).
        ctx = runner.invoke(
            app,
            [
                "context",
                "file:notes/issue#42.pdf#p:2",
                "2",
                "--window",
                "2",
                "--max-chars",
                "25",
                "--corpus",
                "budget-ctx",
                "--json",
            ],
        )
        assert ctx.exit_code == 0, (ctx.stdout, ctx.stderr)
        ctx_data = json.loads(ctx.stdout)
        ords = [c["chunk_ord"] for c in ctx_data["chunks"]]
        assert ords == list(range(ords[0], ords[-1] + 1))
        assert 2 in ords and 0 not in ords
        assert ctx_data["ord_range"] == [ords[0], ords[-1]]
        assert ctx_data["truncated"] is True

        # Paper with --section Methods --tables --max-chars enforces shared budget across chunks + tables.
        pap = runner.invoke(
            app,
            [
                "paper",
                "file:notes/issue#42.pdf",
                "--section",
                "Methods",
                "--tables",
                "--max-chars",
                "100",
                "--corpus",
                "budget-ctx",
                "--json",
            ],
        )
        assert pap.exit_code == 0
        pap_data = json.loads(pap.stdout)
        total_chars = sum(len(c["text"]) for c in pap_data["chunks"]) + sum(
            len(t["text"]) for t in pap_data["tables"]
        )
        assert total_chars <= 100

    def test_corrupt_sqlite_connection_is_closed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # An open handle keeps Windows from deleting or replacing the database file.
        class Tracked(sqlite3.Connection):
            closed = False

            def close(self) -> None:
                self.closed = True
                super().close()

        opened: list[Tracked] = []
        real_connect = sqlite3.connect

        def connect(*args: Any, **kwargs: Any) -> Tracked:
            conn = real_connect(*args, factory=Tracked, **kwargs)
            assert isinstance(conn, Tracked)
            opened.append(conn)
            return conn

        monkeypatch.setattr(sqlite3, "connect", connect)
        bad = tmp_path / "litkit.sqlite3"
        bad.write_bytes(b"not a sqlite file")
        with pytest.raises(sqlite3.DatabaseError):
            open_readonly_db(bad)
        assert opened and all(conn.closed for conn in opened)

    def test_corrupt_sqlite_emits_structured_json_error_and_plain_modes_work(self) -> None:
        created = json.loads(runner.invoke(app, ["corpus", "create", "bad-sql", "--json"]).stdout)
        ws = Path(created["path"])
        (ws / "sqlite" / "litkit.sqlite3").write_bytes(b"not a sqlite file")

        res = runner.invoke(
            app, ["retrieve", "KRAS", "--corpus", "bad-sql", "--mode", "exact", "--json"]
        )
        assert res.exit_code == 1
        assert res.stdout.strip() == ""
        assert json.loads(res.stderr)["error"]["code"] == "corrupt_corpus"

        # Plain-text output smoke tests for search papers, context, and paper.
        _seed_corpus("plain-smoke", extended_schema=True, with_faiss=False)
        sp = runner.invoke(app, ["search", "papers", "KRAS", "--corpus", "plain-smoke"])
        assert sp.exit_code == 0 and "pmcid:PMC1234567" in sp.stdout

        cx = runner.invoke(app, ["context", "PMC1234567", "2", "--corpus", "plain-smoke"])
        assert cx.exit_code == 0 and "pmcid:PMC1234567#chunk:2" in cx.stdout

        pp = runner.invoke(
            app,
            ["paper", "PMC1234567", "--section", "Methods", "--tables", "--corpus", "plain-smoke"],
        )
        assert (
            pp.exit_code == 0
            and "Abstract:" in pp.stdout
            and "[Table pmcid:PMC1234567#chunk:4" in pp.stdout
        )


@pytest.mark.parametrize(
    ("text", "value", "unit", "supported"),
    [
        ("Pressure was 3 × 10⁻⁴ Pa.", "3 × 10⁻⁴", "Pa", True),
        ("Pressure was 3×10⁻⁴Pa.", "3×10⁻⁴", "Pa", True),
        ("Pressure was 3×10⁻⁴kPa.", "3×10⁻⁴", "Pa", False),
        ("Speed was 3×10⁻⁴m/s.", "3×10⁻⁴", "m", False),
        ("The area was 2 × 10⁶ km².", "2 × 10⁶", "km²", True),
        ("Pressure was 3 × 10⁻⁴ Pa.", "3 × 10⁻⁴", "kPa", False),
        ("Pressure was 3 × 10⁻⁴ Pa.", "3 × 10⁻³", "Pa", False),
    ],
)
def test_verify_unit_after_a_superscript_exponent(
    text: str, value: str, unit: str, supported: bool
) -> None:
    workspace = _seed_corpus("exponents")
    with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
        db.execute("UPDATE chunks SET text=? WHERE id=300", (text,))
        db.commit()
    response = runner.invoke(
        app,
        [
            "verify",
            "paper:3#chunk:0",
            "--quote",
            text,
            "--value",
            value,
            "--unit",
            unit,
            "--corpus",
            "exponents",
            "--json",
        ],
    )
    assert response.exit_code == (0 if supported else 7), response.output
    assert json.loads(response.stdout)["claims"][0]["supported"] is supported


def test_verify_places_references_in_the_quoted_sentence() -> None:
    workspace = _seed_corpus("references", with_faiss=False)
    flags = ["--corpus", "references", "--json"]
    handle = "paper:1#chunk:0"
    with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
        db.executescript("""
            ALTER TABLE papers ADD COLUMN references_json TEXT;
            ALTER TABLE chunks ADD COLUMN cited_refs TEXT;
            UPDATE chunks SET text='Earlier work reports 2.5 mm [1]. We measured 7 mm [2].',
                cited_refs='["a","b"]' WHERE id=100;
            UPDATE papers SET references_json='[{"id":"a","label":"1","title":"First"},
                {"id":"b","label":"2","title":"Second"}]' WHERE id=1;
        """)
    item = json.loads(runner.invoke(app, ["verify", handle, "--quote", "7 mm", *flags]).stdout)[
        "claims"
    ][0]
    assert item["supported"]
    assert item["citation_context"]["status"] == "inferred_sentence_marker"
    assert [r["title"] for r in item["citation_context"]["sentence_references"]] == ["Second"]
    with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
        db.execute(
            "UPDATE chunks SET text='We measured 7 mm. Earlier work reports 2.5 mm [1].', cited_refs='[\"a\"]' WHERE id=100"
        )
        db.commit()
    item = json.loads(runner.invoke(app, ["verify", handle, "--quote", "7 mm", *flags]).stdout)[
        "claims"
    ][0]
    assert item["citation_context"]["sentence_references"] == []
    assert item["citation_context"]["status"] == "passage_only"


def test_verify_table_coordinates_select_the_quoted_cell(tmp_path: Path) -> None:
    workspace = _seed_corpus("tables", with_faiss=False)
    source = "Table 1\n| Site | Dry | Wet |\n| --- | --- | --- |\n| North | 3 mm | 7 mm |\n| South | 7 mm | 2 mm |"
    with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
        db.execute("UPDATE chunks SET text=? WHERE id=104", (source,))
        db.commit()
    samples = [
        ("South", "Dry", "7 mm"),
        ("North", "Dry", "7 mm"),
        ("North", "Wet", "7 mm"),
        ("North", "Dry", "| North | 3 mm | 7 mm |"),
    ]
    claims = tmp_path / "cells.jsonl"
    claims.write_text(
        "\n".join(
            json.dumps(
                {
                    "handle": "paper:1#chunk:4",
                    "quote": quote,
                    "value": 7,
                    "unit": "mm",
                    "table_row": row,
                    "table_column": column,
                }
            )
            for row, column, quote in samples
        )
    )
    result = runner.invoke(app, ["verify", "--claims", str(claims), "--corpus", "tables", "--json"])
    assert result.exit_code == 7, result.output
    rows = json.loads(result.stdout)["claims"]
    assert [r["supported"] for r in rows] == [True, False, True, False]
    assert rows[0]["span"][0] == source.rindex("7 mm")


def test_verify_binds_a_quoted_scalar_to_its_coordinates_and_column_unit() -> None:
    from chatty.rag.verification import Claim, verify_claims

    workspace = _seed_corpus("output", with_faiss=False)
    source = (
        "| Gear | Output [%] | Delay (ms) |\n| --- | --- | --- |\n"
        "| High | 74.1 | 8 |\n| Low | 62.5 | 14 |\n| Fault | 3 ms | 8 |"
    )
    with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
        db.execute("UPDATE chunks SET text=? WHERE id=104", (source,))
        db.commit()
    handle = "paper:1#chunk:4"
    row = Claim(
        handle=handle, quote="High | 74.1", table_row="Gear: High", table_column="Output [%]"
    )
    cell = row.model_copy(update={"quote": "74.1", "value": 74.1, "unit": "percent"})
    controls = [
        row.model_copy(update={"table_row": "Setting: High"}),
        row.model_copy(update={"quote": "| High | 74.1 | 8 |"}),
        row.model_copy(update={"quote": "| High | 74.1 | 8 |\n| Low | 62.5 | 14 |"}),
        cell.model_copy(update={"table_column": "Delay (ms)"}),
        cell.model_copy(update={"table_row": "Low"}),
        cell.model_copy(update={"value": 74}),
        cell.model_copy(update={"unit": "ms"}),
        cell.model_copy(update={"quote": "3 ms", "value": 3, "table_row": "Fault"}),
    ]
    accepted, header, *rejected = verify_claims(workspace, [row, cell, *controls])["claims"]
    assert accepted["supported"] and header["supported"]
    assert header["measurement_unit_in_column"] and not header["measurement_in_quote"]
    a, b = header["span"]
    assert source[a:b] == "74.1"
    assert not any(r["supported"] for r in rejected)
    clipped = verify_claims(workspace, [cell], visible_ends={handle: b})
    assert not clipped["ok"]


def test_verify_locates_conditions_only_in_this_passage_or_its_neighbors() -> None:
    _seed_corpus("conditions", with_faiss=False)
    result = runner.invoke(
        app,
        [
            "verify",
            "paper:1#chunk:2",
            "--quote",
            "0.015",
            "--condition",
            "pH 7.4",
            "--condition",
            "1 uM SOS1",
            "--condition",
            "45 nM",
            "--corpus",
            "conditions",
            "--json",
        ],
    )
    assert result.exit_code == 7, result.output
    row = json.loads(result.stdout)["claims"][0]
    assert [c["chunk_ords"] for c in row["conditions"]] == [[1], [2], []]
    assert row["citation_context"]["status"] == "unavailable"


@pytest.mark.parametrize(
    ("source", "quote", "options", "supported"),
    [
        (
            "| Site | Season | Dry | Wet |\n| --- | --- | --- | --- |\n| North | Winter | 3 | 6 |\n| Summer | 4 | 8 |",
            "8",
            ["--value", "8", "--table-column", "Dry"],
            False,
        ),
        ("| North | 7 mm |\n| South | 13 mm |", "7 mm", ["--table-row", "North"], True),
        (
            "| Site | Dry | Wet |\n| --- | --- | --- |\n| North | 3 mm | 7 mm |",
            "mm | 7 mm",
            ["--table-column", "Dry"],
            False,
        ),
    ],
)
def test_verify_table_layouts(source: str, quote: str, options: list[str], supported: bool) -> None:
    workspace = _seed_corpus("cells", with_faiss=False)
    with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
        db.execute("UPDATE chunks SET text=? WHERE id=104", (source,))
        db.commit()
    result = runner.invoke(
        app,
        ["verify", "paper:1#chunk:4", "--quote", quote, *options, "--corpus", "cells", "--json"],
    )
    assert result.exit_code == (0 if supported else 7), result.output
    assert json.loads(result.stdout)["claims"][0]["table_cell_match"] is supported


@pytest.mark.parametrize(
    "source",
    [
        "Earlier work said “4 mm [1].” We measured 7 mm independently.",
        "Slot [1] held 7 mm. Prior work reported 4 mm [1].",
    ],
)
def test_verify_ambiguous_citation_stays_at_passage_scope(source: str) -> None:
    workspace = _seed_corpus("markers", with_faiss=False)
    with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
        db.executescript("""
        ALTER TABLE papers ADD COLUMN references_json TEXT;
        ALTER TABLE chunks ADD COLUMN cited_refs TEXT;
        UPDATE papers SET references_json='[{"id":"a","label":"1","title":"First"}]' WHERE id=1;
        """)
        db.execute("UPDATE chunks SET text=?, cited_refs=? WHERE id=100", (source, '["a"]'))
        db.commit()
    result = runner.invoke(
        app, ["verify", "paper:1#chunk:0", "--quote", "7 mm", "--corpus", "markers", "--json"]
    )
    info = json.loads(result.stdout)["claims"][0]["citation_context"]
    assert info["status"] == "passage_only" and info["sentence_references"] == []
    assert [r["title"] for r in info["passage_references"]] == ["First"]


def test_verify_adjacent_tables_packed_into_one_passage() -> None:
    workspace = _seed_corpus("adjacent", with_faiss=False)
    source = (
        "| Site | Reading |\n| --- | --- |\n| North | 3 |\n| South | 9 | "
        "| Site | Value |\n| --- | --- |\n| North | 5 |\n| South | 8 |"
    )
    with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
        db.execute("UPDATE chunks SET text=? WHERE id=104", (source,))
        db.commit()
    for row, column, quote, expected in [
        ("North", "Reading", "3", 0),
        ("South", "Reading", "9", 0),
        ("South", "Value", "8", 0),
        ("South", "Reading", "8", 7),
    ]:
        result = runner.invoke(
            app,
            [
                "verify",
                "paper:1#chunk:4",
                "--quote",
                quote,
                "--table-row",
                row,
                "--table-column",
                column,
                "--corpus",
                "adjacent",
                "--json",
            ],
        )
        assert result.exit_code == expected, result.output


def test_verify_headerless_packed_table_does_not_inherit_columns() -> None:
    workspace = _seed_corpus("mixed", with_faiss=False)
    source = (
        "| Site | Dry |\n| --- | --- |\n| North | 3 |\n| East | 9 | | West | 1 |\n| South | 8 |"
    )
    with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
        db.execute("UPDATE chunks SET text=? WHERE id=104", (source,))
        db.commit()
    args = [
        "verify",
        "paper:1#chunk:4",
        "--quote",
        "8",
        "--table-row",
        "South",
        "--corpus",
        "mixed",
        "--json",
    ]
    assert runner.invoke(app, args).exit_code == 0
    assert runner.invoke(app, [*args, "--table-column", "Dry"]).exit_code == 7
