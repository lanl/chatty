import csv
import io
import json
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
