import csv
import io
import json
import re
import shlex
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from chatty.cli import app
from chatty.corpora.registry import CorpusRegistry


def test_both_endpoints_partial_references_and_evidence_handles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "corpora"
    monkeypatch.setenv("CHATTY_CORPORA_DIR", str(root))
    workspace = CorpusRegistry(root).create("gauges").path
    path = workspace / "sqlite/litkit.sqlite3"
    refs = [
        {"id": "R1", "doi": "10.10/Gauge", "title": "Gauge calibration"},
        {"id": "R2", "title": "Field gauge manual"},
        {"id": "R3", "pmcid": "PMC19", "doi": "10.10/gauge"},
    ]
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE papers(id INTEGER PRIMARY KEY, title TEXT, pmcid TEXT, pmid TEXT, doi TEXT, year INTEGER, references_json TEXT);
            CREATE TABLE chunks(id INTEGER PRIMARY KEY, paper_id INTEGER, ord INTEGER, text TEXT, cited_refs TEXT);
            CREATE TABLE citation_targets(identifier TEXT COLLATE NOCASE, paper_id INTEGER);
            INSERT INTO papers VALUES(1,'Rain survey','PMC1','777',NULL,2020,NULL);
            INSERT INTO papers VALUES(2,'Gauge calibration','PMC2',NULL,'10.10/gauge',2016,'[]');
            INSERT INTO chunks VALUES(10,1,0,'Carefully level the gauge [1].','["R1","RX"]');
            INSERT INTO citation_targets VALUES('doi:10.10/Gauge',1);
        """)
        db.execute("UPDATE papers SET references_json=? WHERE id=1", (json.dumps(refs),))
        db.commit()
    history = workspace / "sources/history"
    history.mkdir()
    (history / "one.json").write_text(
        json.dumps(
            {
                "edges": [
                    {"citing": "pmid:999", "cited": "PMC2"},
                    {"citing": "pmid:777", "cited": "pmid:888"},
                ]
            }
        )
    )
    runner = CliRunner()

    def call(*args: str) -> dict[str, Any]:
        result = runner.invoke(app, [*args, "--corpus", "gauges", "--json"])
        assert result.exit_code == 0, (result.output, result.exception)
        payload: dict[str, Any] = json.loads(result.stdout)
        return payload

    outgoing = call("refs", "pmcid:PMC1")
    assert outgoing["bibliography"] == "partial"
    assert {r["resolution"] for r in outgoing["references"]} == {
        "in_corpus",
        "unresolved",
        "missing",
        "ambiguous",
    }
    assert any(
        ref["origin"] == "unresolved_xref" and ref["id"] == "RX" for ref in outgoing["references"]
    )
    missing = call("refs", "pmcid:PMC1", "--missing")
    assert [r["pmid"] for r in missing["references"]] == ["888"]
    incoming = call("cited-by", "pmcid:PMC2")
    assert len(incoming["cited_by"]) == 1
    (handle,) = incoming["cited_by"][0]["passages"]
    focused = call("refs", handle)
    assert focused["bibliography"] == "partial"
    assert [(r["id"], r["resolution"]) for r in focused["references"]] == [
        ("R1", "in_corpus"),
        ("RX", "unresolved"),
    ]
    result = runner.invoke(app, ["corpus", "graph", "gauges", "--format", "csv"])
    assert result.exit_code == 0, result.output
    pairs = {(r["citing"], r["cited"]) for r in csv.DictReader(io.StringIO(result.stdout))}
    assert {
        ("pmid:999", "pmcid:PMC2"),
        ("pmcid:PMC1", "pmid:888"),
        ("pmcid:PMC1", "pmcid:PMC2"),
    } <= pairs
    with closing(sqlite3.connect(path)) as db:
        db.execute("UPDATE papers SET pmcid='2', doi='https://doi.org/10.10/gauge' WHERE id=2")
        db.commit()
    assert call("cited-by", "paper:2")["total"] == 1
    assert call("refs", "pmcid:PMC1")["references"][0]["paper_handle"] == "pmcid:2"
    with closing(sqlite3.connect(path)) as db:
        db.execute("UPDATE chunks SET cited_refs='not JSON'")
        db.commit()
    result = runner.invoke(app, ["refs", handle, "--corpus", "gauges", "--json"])
    assert result.exit_code == 1 and json.loads(result.stderr)["error"]["code"] == "corrupt_corpus"


def test_research_guide_traces_a_review_to_the_original_measurement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "corpora"
    monkeypatch.setenv("CHATTY_CORPORA_DIR", str(root))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    workspace = CorpusRegistry(root).create("optics").path
    with closing(sqlite3.connect(workspace / "sqlite/litkit.sqlite3")) as db:
        db.executescript("""
            CREATE TABLE papers(id INTEGER PRIMARY KEY, title TEXT, source_path TEXT, references_json TEXT);
            CREATE TABLE chunks(id INTEGER PRIMARY KEY, paper_id INTEGER, ord INTEGER,
                                section TEXT, text TEXT, cited_refs TEXT);
            CREATE TABLE citation_targets(identifier TEXT COLLATE NOCASE, paper_id INTEGER);
            INSERT INTO papers VALUES
                (1,'Compact lenses','review.xml','[{"id":"R1","title":"Lens bench test"}]'),
                (2,'Lens bench test','bench.xml','[]');
            INSERT INTO chunks VALUES
                (11,1,0,'Overview','A short focal length was reported [1].','["R1"]'),
                (21,2,0,'Methods','We measured the lens in air.','[]'),
                (22,2,1,'Results','The focal length was 38 mm.','[]');
            INSERT INTO citation_targets VALUES('title:Lens bench test',1);
        """)

    runner = CliRunner()
    guide = runner.invoke(app, ["skill", "--mode", "research"])
    assert guide.exit_code == 0, guide.output
    heading = "### Trace a citation and check a quotation"
    assert heading in guide.stdout
    section = guide.stdout.split(heading, 1)[1].split("\n#", 1)[0]
    commands = re.findall(r"`(chatty [^`\n]+ --json)`", section)
    assert len(commands) == 7
    variables: dict[str, str] = {}

    def run(line: int, status: int = 0) -> dict[str, Any]:
        args = shlex.split(commands[line])[1:]
        result = runner.invoke(app, [variables[a] if a.startswith("$") else a for a in args])
        assert result.exit_code == status, (commands[line], result.output, result.exception)
        report: dict[str, Any] = json.loads(result.stdout)
        return report

    (edge,) = run(0)["edges"]
    assert edge["origin"] == "bibliography" and edge["in_corpus"]
    assert (edge["citing"], edge["cited"]) == ("file:review.xml", "file:bench.xml")
    variables["$study"] = edge["cited"]
    incoming = run(1)
    assert incoming["paper"]["handle"] == edge["cited"]
    (review,) = incoming["cited_by"]
    assert review["paper"]["handle"] == edge["citing"]
    (handle,) = review["passages"]
    assert handle.startswith("evidence:v1:")
    variables["$mention"] = handle
    (mention,) = run(2)["chunks"]
    assert mention["evidence_handle"] == variables["$mention"]
    assert mention["text"] == "A short focal length was reported [1]."
    outgoing = run(3)
    assert outgoing["handle"] == variables["$mention"]
    assert outgoing["paper"]["handle"] == edge["citing"]
    (ref,) = outgoing["references"]
    assert ref["resolution"] == "in_corpus" and ref["paper_handle"] == edge["cited"]
    variables["$study"] = ref["paper_handle"]
    study = run(4)
    assert study["paper"]["handle"] == edge["cited"]
    (measurement,) = study["chunks"]
    assert measurement["text"] == "The focal length was 38 mm."
    variables["$evidence"] = measurement["evidence_handle"]
    for line, status in [(5, 0), (6, 7)]:
        report = run(line, status)
        (claim,) = report["claims"]
        assert claim["handle"] == variables["$evidence"]
        assert report["ok"] is claim["supported"] is (status == 0)
        assert report["code"] == ("ok" if status == 0 else "claim_not_supported")
        assert claim["quote_match"] == ("exact" if status == 0 else "missing")
        assert claim["missing_numbers"] == ([] if status == 0 else ["83"])
