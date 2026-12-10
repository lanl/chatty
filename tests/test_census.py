"""Exercise full exact-match sweeps, citation verification and restart through the CLI."""

import json
import sqlite3
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from typer.testing import CliRunner

from chatty.cli import app

runner = CliRunner()


@pytest.fixture()
def census_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    workspace = tmp_path / "corpus"
    (workspace / "sqlite").mkdir(parents=True)
    monkeypatch.setenv("CHATTY_RAG_WORKSPACE", str(workspace))
    with sqlite3.connect(workspace / "sqlite/litkit.sqlite3") as db:
        db.executescript("""
            CREATE TABLE papers(id INTEGER PRIMARY KEY, source_path TEXT, title TEXT);
            CREATE TABLE chunks(id INTEGER PRIMARY KEY, paper_id INTEGER, ord INTEGER, text TEXT);
            CREATE INDEX location ON chunks(paper_id, ord);
            INSERT INTO papers VALUES(1,'gauge.txt','Gauge'),(2,'control.txt','Control');
            INSERT INTO chunks VALUES
                (1,1,0,'We measured the slit width as 12 mm.'),
                (2,2,0,'The aperture target was 16 mm. No measurement was made.');
        """)
    (tmp_path / "terms.txt").write_text("slit\naperture\nwidth\n", encoding="utf-8")
    (tmp_path / "schema.json").write_text('{"value":"Width","unit":"Unit"}', encoding="utf-8")
    (tmp_path / "known.txt").write_text("12\n16\nfile:gauge.txt\n", encoding="utf-8")
    return tmp_path


def run(files: Path, *opts: str, status: int = 0) -> dict[str, Any]:
    args = [
        "census",
        "Measured widths?",
        "--out",
        str(files / "out"),
        "--terms",
        str(files / "terms.txt"),
        "--schema",
        str(files / "schema.json"),
        "--known",
        str(files / "known.txt"),
        "--json",
        *opts,
    ]
    result = runner.invoke(app, args)
    assert result.exit_code == status, (result.exception, result.stdout, result.stderr)
    report = json.loads(result.stderr if status else result.stdout)
    assert isinstance(report, dict)
    return report


def ledger(files: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in (files / "out/ledger.jsonl").read_text(encoding="utf-8").splitlines()
    ]


def test_offline_agent_census_verifies_rows_and_measures_recall(census_files: Path) -> None:
    files = census_files
    counts = run(files, "--dry-run")
    assert (counts["passages_matched"], counts["papers_covered"]) == (2, 2)
    assert not (files / "out").exists()
    assert run(files)["passages_pending"] == 2
    pending = ledger(files)
    assert all(
        p["status"] == "pending" and p["evidence_handle"].startswith("evidence:v1:")
        for p in pending
    )
    path = files / "decisions.jsonl"
    decisions = [
        {
            "evidence_handle": pending[0]["evidence_handle"],
            "rows": [
                {"fields": {"value": "12", "unit": "mm"}, "quote": pending[0]["text"]},
                {"fields": {"value": "13", "unit": "cm"}, "quote": pending[0]["text"]},
            ],
            "reason": "Measured.",
        },
        {"evidence_handle": pending[1]["evidence_handle"], "rows": [], "reason": "Target only."},
    ]
    path.write_text("\n".join(json.dumps(d) for d in decisions), encoding="utf-8")
    assert run(files, "--decisions", str(path), "--max-passages", "1")["passages_screened"] == 1
    completed = run(files, "--decisions", str(path))
    assert (
        completed["passages_screened"],
        completed["rows_accepted"],
        completed["rows_rejected"],
    ) == (2, 1, 2)
    assert completed["recall"] == {"total": 3, "found": 2, "fraction": 2 / 3, "missing": ["16"]}
    accepted, wrong, excluded = ledger(files)
    assert accepted["verification"]["supported"]
    assert wrong["status"] == "rejected" and not wrong["verification"]["measurement_in_quote"]
    assert excluded["reason"] == "Target only."
    assert json.loads((files / "out/report.json").read_text()) == completed
    # A changed protocol must never inherit old decisions.
    (files / "terms.txt").write_text("new phrase", encoding="utf-8")
    assert run(files, status=2)["error"]["code"] == "invalid_argument"


def test_census_pages_all_candidates_and_counts_unique_papers(census_files: Path) -> None:
    with sqlite3.connect(census_files / "corpus/sqlite/litkit.sqlite3") as db:
        db.executemany(
            "INSERT INTO chunks(paper_id,ord,text) VALUES(1,?,?)",
            ((i, f"Slit width test {i}.") for i in range(1, 515)),
        )
    counts = run(census_files)
    assert counts["passages_matched"] == 516 and counts["papers_covered"] == 2
    assert len({row["evidence_handle"] for row in ledger(census_files)}) == 516


def test_census_handles_interruption_and_incremental_index(
    census_files: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = census_files
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:8357/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    seen: list[str] = []

    def complete(request: httpx.Request) -> httpx.Response:
        passage = json.loads(json.loads(request.content)["messages"][-1]["content"])["passage"]
        seen.append(passage)
        if len(seen) == 2:
            raise httpx.ReadError("connection interrupted")
        reply = {"rows": [], "reason": "Excluded."}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(reply)}}]})

    with respx.mock() as router:
        router.post("http://localhost:8357/v1/chat/completions").mock(side_effect=complete)
        assert run(files, "--dry-run")["passages_matched"] == 2 and not seen
        error = run(files, status=1)
        assert error["error"]["code"] == "endpoint_error"
        interrupted = json.loads((files / "out/report.json").read_text())
        assert interrupted["passages_screened"] == interrupted["needs_decision"] == 1
        assert len(ledger(files)) == 2
        report = run(files)
        assert report["needs_decision"] == report["passages_pending"] == 1
        assert len(seen) == 2
        row = next(x for x in ledger(files) if x["status"] == "needs_decision")
        decision = {
            "evidence_handle": row["evidence_handle"],
            "reason": "Reviewed after interruption.",
            "rows": [],
        }
        decisions = files / "agent.jsonl"
        decisions.write_text(json.dumps(decision), encoding="utf-8")
        with sqlite3.connect(files / "corpus/sqlite/litkit.sqlite3") as db:
            db.execute("INSERT INTO chunks VALUES(3,2,1,'New aperture report.')")
        report = run(files, "--decisions", str(decisions))
        assert report["needs_decision"] == 0 and report["passages_screened"] == 3
        assert len(seen) == 3 and seen[-1] == "New aperture report."
    assert len(set(seen)) == len(seen)


def test_wal_write_between_pages_cannot_publish_mixed_sweep(
    census_files: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chatty.rag import census

    db_path = census_files / "corpus/sqlite/litkit.sqlite3"
    with sqlite3.connect(db_path) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executemany(
            "INSERT INTO chunks(paper_id,ord,text) VALUES(1,?,?)",
            ((i, f"A slit width {i}.") for i in range(1, 514)),
        )

    from chatty.rag.retrieval import retrieve_passages

    def mutate(*args: Any, **kwargs: Any) -> dict[str, Any]:
        if kwargs["offset"] == 512:
            with sqlite3.connect(db_path) as writer:
                writer.execute("DELETE FROM chunks WHERE id=1")
        return retrieve_passages(*args, **kwargs)

    monkeypatch.setattr(census, "retrieve_passages", mutate)
    error = run(census_files, status=5)
    assert error["error"]["code"] == "stale_handle"
    assert not (census_files / "out/ledger.jsonl").exists()


def test_concurrent_reindex_while_model_screens_does_not_publish_stale_ledger(
    census_files: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chatty.rag import census

    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:8357/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")

    with sqlite3.connect(census_files / "corpus/sqlite/litkit.sqlite3") as db:
        db.execute("PRAGMA journal_mode=WAL")

    async def change_source(*_args: object) -> census.Decision:
        with sqlite3.connect(census_files / "corpus/sqlite/litkit.sqlite3") as db:
            db.execute("UPDATE chunks SET text='Corrected slit width is 10 mm.' WHERE id=1")
        return census.Decision(rows=[], reason="Out of scope.")

    monkeypatch.setattr(census, "_screen", change_source)
    assert run(census_files, status=5)["error"]["code"] == "stale_handle"
    assert not (census_files / "out/ledger.jsonl").exists()
    report = run(census_files, "--candidates-only")
    assert report["passages_screened"] == report["needs_decision"] == 0
    assert ledger(census_files)[0]["text"] == "Corrected slit width is 10 mm."


def test_census_inclusion_rule_reaches_screen_and_identifies_checkpoint(
    census_files: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rule = "Include measured slit or aperture widths. Exclude targets."
    monkeypatch.setenv("OPENAI_BASE_URL", "https://model.test/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    opts = ("--include-rule", rule)
    assert run(census_files, "--candidates-only", *opts)["include_rule"] == rule
    assert json.loads((census_files / "out/report.json").read_text())["include_rule"] == rule
    reply = {"rows": [], "reason": "Reviewed."}
    with respx.mock() as router:
        endpoint = router.post("https://model.test/v1/chat/completions").respond(
            200, json={"choices": [{"message": {"content": json.dumps(reply)}}]}
        )
        assert run(census_files, *opts)["passages_screened"] == 2
        for call in endpoint.calls:
            payload = json.loads(json.loads(call.request.content)["messages"][-1]["content"])
            assert payload["include_rule"] == rule and "known" not in payload
        assert run(census_files, *opts)["passages_pending"] == 0 and endpoint.call_count == 2
    for changed in [(), ("--include-rule", "Include targets.")]:
        assert run(census_files, *changed, status=2)["error"]["code"] == "invalid_argument"
