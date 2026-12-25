"""Retraction status must reach retrieval, verification, answers, citations and census rows."""

from __future__ import annotations

import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import httpx
import pytest
import respx
from typer.testing import CliRunner

from chatty import hpc
from chatty.cli import app
from chatty.config import Config
from chatty.corpora import collection, open_readonly_db
from chatty.corpora.registry import CorpusRegistry
from chatty.rag.extractive import _result
from chatty.rag.litkit_provider import RetrievedChunk, database_path
from chatty.rag.retrieval import _enrich_semantic_chunks, _rank_passages
from chatty.rag.verification import Claim

runner = CliRunner()
QUOTE = "Drug Z cut viral load by half."


def _corpus(retracted: int | None) -> Path:
    created = runner.invoke(app, ["corpus", "create", "trials", "--json"])
    path = database_path(Path(json.loads(created.stdout)["path"]))
    refs = json.dumps([{"id": "r1", "pmcid": "PMC1"}])
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE papers(id INTEGER PRIMARY KEY, title TEXT, pmcid TEXT, references_json TEXT);
            CREATE TABLE chunks(
                id INTEGER PRIMARY KEY, paper_id INTEGER, ord INTEGER, text TEXT, cited_refs TEXT
            );
        """)
        db.execute("INSERT INTO papers VALUES(1, 'Invented trial', 'PMC1', '[]')")
        db.execute("INSERT INTO papers VALUES(2, 'Invented review', 'PMC2', ?)", (refs,))
        db.execute("INSERT INTO chunks VALUES(1, 1, 0, ?, '[]')", (QUOTE,))
        db.execute("INSERT INTO chunks VALUES(2, 2, 0, 'Zebra trials exist [1].', '[\"r1\"]')")
        if retracted is not None:
            db.execute("ALTER TABLE papers ADD COLUMN retracted INTEGER")
            db.execute(
                "UPDATE papers SET retracted = CASE id WHEN 1 THEN ? ELSE 0 END", (retracted,)
            )
        db.commit()
    return path


def _run(*args: str) -> dict[str, Any]:
    result = runner.invoke(app, [*args, "--corpus", "trials", "--json"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert isinstance(report, dict)
    return report


@pytest.mark.parametrize("stored", [1, 0, None])
def test_commands_flag_only_papers_the_index_marks_as_retracted(stored: int | None) -> None:
    _corpus(stored)
    verified = _run("verify", "pmcid:PMC1#chunk:0", "--quote", QUOTE)["claims"][0]
    records = [
        _run("retrieve", "viral", "--mode", "exact")["results"][0],
        _run("search", "papers", "trial", "--mode", "exact")["papers"][0],
        _run("context", "pmcid:PMC1#chunk:0")["paper"],
        _run("paper", "pmcid:PMC1")["paper"],
        _run("refs", "pmcid:PMC2")["references"][0],
        _run("cited-by", "pmcid:PMC1")["paper"],
        verified,
    ]
    assert [r.get("retracted") for r in records] == [True if stored else None] * len(records)
    assert verified["supported"]
    assert "retracted" not in _run("retrieve", "zebra", "--mode", "exact")["results"][0]


def test_semantic_hits_take_retraction_status_from_the_index() -> None:
    path = _corpus(1)
    chunk = RetrievedChunk(chunk_id=1, text=QUOTE, paper_title="Invented trial", score=1.0)
    with closing(open_readonly_db(path)) as db:
        (semantic,) = _enrich_semantic_chunks(db, [chunk])
        (hybrid,), _ = _rank_passages(db, "viral", "hybrid", None, 5, [chunk], [1])
    assert hybrid.match_type == "hybrid"
    assert [hit.to_dict(rank=1).get("retracted") for hit in (semantic, hybrid)] == [True, True]


def test_extractive_answer_warns_about_a_retracted_source() -> None:
    workspace = _corpus(1).parent.parent
    claim = Claim(handle="pmcid:PMC1#chunk:0", quote=QUOTE)
    report = _result(Config(), "trials", workspace, ["load"], [[claim]], {"status": "full"})
    assert report["ok"]
    assert report["warnings"] == ["Citations from papers marked as retracted: 1."]


@pytest.mark.parametrize(
    "args",
    [
        ["retrieve", "viral", "--mode", "exact"],
        ["search", "papers", "trial", "--mode", "exact"],
        ["context", "pmcid:PMC1#chunk:0"],
        ["paper", "pmcid:PMC1"],
        ["refs", "pmcid:PMC2"],
        ["cited-by", "pmcid:PMC1"],
        ["verify", "pmcid:PMC1#chunk:0", "--quote", QUOTE],
        ["verify", "pmcid:PMC2#chunk:0", "--quote", "Zebra trials exist [1]."],
    ],
)
def test_terminal_output_names_the_retraction(args: list[str]) -> None:
    _corpus(1)
    result = runner.invoke(app, [*args, "--corpus", "trials"])
    assert result.exit_code == 0 and "retracted" in result.output.lower(), result.output


@pytest.mark.parametrize(("stored", "as_json"), [(1, True), (1, False), (0, True)])
def test_ask_warns_about_citations_to_retracted_papers(
    monkeypatch: pytest.MonkeyPatch, stored: int, as_json: bool
) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://model.test/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("CHATTY_MODEL", "test-model")
    _corpus(stored)
    claim = {"statement": "It halved the load.", "handle": "S1", "quote": QUOTE}
    reply = {"choices": [{"message": {"content": json.dumps({"claims": [claim]})}}]}
    flags = ["--corpus", "trials", "--mode", "exact", *(["--json"] if as_json else [])]
    with respx.mock(assert_all_called=False) as router:
        router.post("https://model.test/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=reply)
        )
        router.get("https://model.test/v1/models").mock(return_value=httpx.Response(404))
        result = runner.invoke(app, ["ask", "viral", *flags])
    assert result.exit_code == 0, result.output
    warning = "Citations from papers marked as retracted: 1."
    if as_json:
        assert json.loads(result.stdout).get("warnings") == ([warning] if stored else None)
    else:
        assert warning in result.output


@pytest.mark.parametrize("stored", [1, 0, None])
def test_verify_flags_a_retracted_reference_of_a_sound_review(stored: int | None) -> None:
    _corpus(stored)
    row = _run("verify", "pmcid:PMC2#chunk:0", "--quote", "Zebra trials exist [1].")["claims"][0]
    (reference,) = row["citation_context"]["sentence_references"]
    assert reference.get("retracted") == (True if stored else None)
    assert row["supported"] and "retracted" not in row


def test_census_ledger_follows_the_current_status_of_saved_decisions(tmp_path: Path) -> None:
    path = _corpus(0)
    schema, decisions = tmp_path / "schema.json", tmp_path / "decisions.jsonl"
    schema.write_text('{"effect": "Effect"}', encoding="utf-8")
    out = tmp_path / "census"

    def rows(*opts: str) -> list[dict[str, Any]]:
        _run("census", "viral", "--schema", str(schema), "--out", str(out), *opts)
        text = (out / "ledger.jsonl").read_text(encoding="utf-8")
        return [json.loads(line) for line in text.splitlines()]

    def mark(retracted: int) -> None:
        with closing(sqlite3.connect(path)) as db:
            db.execute("UPDATE papers SET retracted=? WHERE id=1", (retracted,))
            db.commit()

    mark(1)
    (pending,) = rows("--candidates-only")
    assert pending["status"] == "pending" and pending["retracted"] is True
    mark(0)
    extracted = {"quote": QUOTE, "fields": {"effect": "half"}}
    decision = {"evidence_handle": pending["evidence_handle"], "rows": [extracted], "reason": "x"}
    decisions.write_text(json.dumps(decision), encoding="utf-8")
    (accepted,) = rows("--decisions", str(decisions), "--candidates-only")
    assert accepted["status"] == "accepted" and "retracted" not in accepted
    mark(1)
    (resumed,) = rows("--candidates-only")
    assert resumed["status"] == "accepted" and resumed["retracted"] is True


@pytest.mark.parametrize("arrives_retracted", [0, 1])
def test_a_retracted_arrival_keeps_the_running_reference_collection(
    monkeypatch: pytest.MonkeyPatch, arrives_retracted: int
) -> None:
    common = ModuleType("text_fetch.common")
    monkeypatch.setattr(common, "normalize_pmcid", lambda value: value, raising=False)
    monkeypatch.setitem(sys.modules, "text_fetch", ModuleType("text_fetch"))
    monkeypatch.setitem(sys.modules, "text_fetch.common", common)
    path = _corpus(0)

    def store(pmcid: str, retracted: int) -> None:
        with closing(sqlite3.connect(path)) as db:
            db.execute("UPDATE papers SET pmcid=?, retracted=? WHERE id=1", (pmcid, retracted))
            db.commit()

    store("PMC9", 0)
    paper = {"source": "europepmc", "id": "PMC1", "pmcid": "PMC1", "source_references": [0]}
    plan = {
        "papers": [paper],
        "matched_by_source": {},
        "selected": 1,
        "from_expansion": 0,
        "edges": [],
        "reference_summary": {"skipped": {}},
    }

    def acquire(workspace: Path, _: dict[str, Any]) -> None:
        (workspace / "sources/valid").mkdir(parents=True, exist_ok=True)
        (workspace / "sources/valid/a.xml").write_text("<article/>", encoding="utf-8")

    job: dict[str, Any] = {}
    submitted: list[str] = []

    def submit(_site: Any, _workspace: Path, operation: str, **_: Any) -> dict[str, str]:
        submitted.append(operation)
        return {"job_id": "1"}

    site = SimpleNamespace(executor="slurm", offline=False, hf_cache=None)
    monkeypatch.setattr(collection, "plan", lambda *_: plan)
    monkeypatch.setattr(collection, "_acquire", acquire)
    monkeypatch.setattr(collection, "read_job", lambda _: job)
    monkeypatch.setattr(hpc, "profile", lambda: site)
    monkeypatch.setattr(hpc, "collection_submission", submit)
    request = collection.Request(
        topic="",
        seeds=(),
        sources=("europepmc",),
        expand=(),
        depth=1,
        max_papers=5,
        reference_handle="pmcid:PMC2",
    )

    def collect() -> dict[str, Any]:
        return collection.collect(
            CorpusRegistry(path.parents[2]),
            "trials",
            request,
            create=False,
            description="",
            dry_run=False,
            yes=True,
            report=lambda _: None,
        )

    collect()
    job.update(state="building", executor="slurm", operation=submitted[0], job_id="1")
    store("PMC1", arrives_retracted)
    assert collect()["index_job"]["operation"] == submitted[0]
