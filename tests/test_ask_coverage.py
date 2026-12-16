"""Check named-document coverage through the default cited-answer command."""

import json
import sqlite3
from pathlib import Path

import httpx
import pytest
import respx
from typer.testing import CliRunner

from chatty.cli import app


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "sqlite").mkdir()
    db_path = tmp_path / "sqlite/litkit.sqlite3"
    with sqlite3.connect(db_path) as db:
        db.executescript("""
            CREATE TABLE papers(id INTEGER PRIMARY KEY, title TEXT, source_path TEXT);
            CREATE TABLE chunks(id INTEGER PRIMARY KEY, paper_id INTEGER, ord INTEGER, text TEXT);
            INSERT INTO papers VALUES(1, 'Valley compass', 'valley-compass.pdf'),
                (2, 'Hillside notes', 'hillside.txt');
            INSERT INTO chunks VALUES(1,1,-1,'Overview of the valley compass.'),
                (2,1,0,'Valley compass: unpack the latch.'),(3,1,1,'Rotate both stops.'),
                (4,1,2,'The final setting is cobalt.'),(5,2,0,'The hillside has a hatch.');
        """)
    monkeypatch.setenv("CHATTY_RAG_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("OPENAI_BASE_URL", "https://model.test/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("CHATTY_CONTEXT_WINDOW", "4096")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    return db_path


@pytest.mark.parametrize("repair", ["hidden", "both", "omit", "replace"])
def test_repair_cannot_borrow_or_discard_a_measurement_condition(
    workspace: Path, repair: str
) -> None:
    source = "The meter reads 12 W at a wind speed of 8 m/s. It reads 4 W at a wind speed of 6 m/s."
    with sqlite3.connect(workspace) as db:
        db.execute("UPDATE chunks SET text=? WHERE id=2", (source,))
    question = "What does the meter read at a wind speed of 6 m/s?"
    claim = {
        "statement": "The meter reads 12 W at a wind speed of 6 m/s.",
        "handle": "S1",
        "quote": "The meter reads 12 W",
        "value": 12,
        "unit": "W",
    }
    first = {**claim, "conditions": ["wind speed = 6 m/s"]}
    fixed = claim.copy()
    if repair in {"omit", "replace"}:
        first["handle"] = "S500"
        if repair == "replace":
            fixed["statement"] = "The meter reads 12 W."
    else:
        fixed["conditions"] = ["at a wind speed of 6 m/s"]
        if repair == "both":
            fixed["quote"] = source
    replies = [
        httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps({"claims": [item]})}}]}
        )
        for item in (first, fixed)
    ]
    limit = "200" if repair == "both" else "53"
    with respx.mock() as router:
        endpoint = router.post("https://model.test/v1/chat/completions").mock(side_effect=replies)
        result = CliRunner().invoke(
            app, ["ask", question, "--mode", "exact", "--max-chars", limit, "--json"]
        )
    assert endpoint.call_count == 2, result.output
    for call in endpoint.calls:
        shown = json.loads(json.loads(call.request.content)["messages"][-1]["content"])["sources"]
        assert "12 W" in shown[0]["text"]
        assert ("6 m/s" in shown[0]["text"]) == (repair == "both")
    if repair == "replace":
        assert result.exit_code == 1, result.output
        assert json.loads(result.stderr)["error"]["code"] == "invalid_model_response"
    else:
        assert result.exit_code == 7, result.output
        report = json.loads(result.stdout)
        assert "wind speed = 6 m/s" in report["citations"][0]["conditions"]
        assert not report["verification"]["ok"]


@pytest.mark.parametrize(
    ("reading", "rate", "crop"),
    [
        ("12 W at a flow rate of 8 liters. It reads − 12 W", "6 liters", False),
        ("120 ± 12 W", "6 liters", False),
        ("120 ± 12 W", "6 liters", True),
        ("12 W", "6 liters per minute", False),
        ("12 W", "6 liters per minute", True),
    ],
)
def test_condition_rewrite_cannot_change_a_sign_uncertainty_or_unit(
    workspace: Path, reading: str, rate: str, crop: bool
) -> None:
    source = f"The meter reads {reading} at a flow rate of {rate}."
    with sqlite3.connect(workspace) as db:
        db.execute("UPDATE chunks SET text=? WHERE id=2", (source,))
    claim = {
        "statement": "The meter reads 12 W at a flow rate of 6 liters.",
        "handle": "S1",
        "quote": "12 W at a flow rate of 6 liters" if crop else source,
        "value": 12,
        "unit": "W",
    }
    replies = []
    for condition in ("flow rate = 6 liters", "at a flow rate of 6 liters"):
        content = json.dumps({"claims": [{**claim, "conditions": [condition]}]})
        replies.append(httpx.Response(200, json={"choices": [{"message": {"content": content}}]}))
    with respx.mock() as router:
        router.post("https://model.test/v1/chat/completions").mock(side_effect=replies)
        result = CliRunner().invoke(
            app, ["ask", "What does the meter read?", "--mode", "exact", "--json"]
        )
    assert result.exit_code == 7, result.output
    assert json.loads(result.stdout)["repair"]["status"] == "unresolved"


@pytest.mark.parametrize("expect_answer", [True, False])
@pytest.mark.usefixtures("workspace")
def test_named_manual_reaches_last_page(expect_answer: bool) -> None:
    question = (
        "Which setting does the valley compass manual specify?"
        if expect_answer
        else "Which voltage does the valley compass manual specify?"
    )

    def complete(request: httpx.Request) -> httpx.Response:
        sources = json.loads(json.loads(request.content)["messages"][-1]["content"])["sources"]
        end = next(s for s in sources if "cobalt" in s["text"])
        assert len(sources) == 4
        claims = (
            [{"statement": "Cobalt.", "quote": end["text"], "handle": end["handle"]}]
            if expect_answer
            else []
        )
        return httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps({"claims": claims})}}]}
        )

    with respx.mock() as router:
        router.post("https://model.test/v1/chat/completions").mock(side_effect=complete)
        res = CliRunner().invoke(app, ["ask", question, "--mode", "exact", "--json"])
    assert res.exit_code == (0 if expect_answer else 7), (res.output, res.exception)
    result = json.loads(res.stdout)
    visible = result["coverage"].pop("visible_passages")
    assert len(visible) == 4
    assert all(p["handle"].startswith("evidence:") and p["characters"] > 0 for p in visible)
    assert result["coverage"] == {
        "document": "valley-compass.pdf",
        "all_indexed_text_shown": True,
        "abstract_only": False,
        "indexed_passages": 4,
        "passages_shown": 4,
        "passages_shown_in_full": 4,
    }
    if not expect_answer:
        assert "4 of 4 indexed passages" in result["answer"]


@pytest.mark.parametrize(
    "bound", ["context", "characters", "abstract", "empty", "other", "ambiguous"]
)
def test_coverage_keeps_scope_and_prompt_limits(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, bound: str
) -> None:
    args = ["ask", "Which voltage does valley-compass.pdf specify?", "--mode", "exact", "--json"]
    with sqlite3.connect(workspace) as db:
        if bound == "context":
            db.execute("UPDATE chunks SET text = text || ? WHERE id=2", ("long " * 1000,))
            monkeypatch.setenv("CHATTY_CONTEXT_WINDOW", "1700")
        elif bound == "characters":
            args.extend(["--max-chars", "14"])
        elif bound == "abstract":
            db.execute("DELETE FROM chunks WHERE paper_id=1 AND ord>=0")
        elif bound == "empty":
            db.execute("DELETE FROM chunks WHERE paper_id=1")
        elif bound == "ambiguous":
            db.execute("UPDATE papers SET source_path='west/valley-compass.pdf' WHERE id=1")
            db.execute("UPDATE papers SET source_path='east/valley-compass.pdf' WHERE id=2")
        else:
            args[1] = "Compare valley-compass.pdf and hillside.txt on the hatch."
    observed = []

    def complete(request: httpx.Request) -> httpx.Response:
        observed.extend(
            json.loads(json.loads(request.content)["messages"][-1]["content"])["sources"]
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"claims":[]}'}}]})

    with respx.mock(assert_all_called=bound not in {"ambiguous", "empty"}) as router:
        router.post("https://model.test/v1/chat/completions").mock(side_effect=complete)
        res = CliRunner().invoke(app, args)
    assert res.exit_code == 7, (res.output, res.exception)
    result = json.loads(res.stdout)
    if bound in {"other", "ambiguous"}:
        assert "coverage" not in result
        if bound == "other":
            assert any("hatch" in s["text"] for s in observed)
    elif bound == "abstract":
        assert result["coverage"]["all_indexed_text_shown"] and result["coverage"]["abstract_only"]
    else:
        coverage = result["coverage"]
        assert not coverage["all_indexed_text_shown"]
        assert coverage["passages_shown"] == len(
            [s for s in observed if s["title"] == "Valley compass"]
        )


def test_compact_manual_keeps_its_last_page_in_a_full_retrieval_budget(workspace: Path) -> None:
    from chatty.rag.coverage import expand_named_file
    from chatty.rag.retrieval import retrieve_passages

    with sqlite3.connect(workspace) as db:
        db.execute("UPDATE chunks SET text=? WHERE id=5", ("valley compass hatch " * 80,))
    question = "Which hatch is in the valley compass manual?"
    root = workspace.parents[1]
    hits = retrieve_passages(root, question, mode="exact", max_chars=320, for_prompt=True)[
        "results"
    ]
    assert sum(len(h["text"]) for h in hits) == 320
    expanded, coverage = expand_named_file(root, question, hits, 320)
    assert coverage is not None and len(coverage.lengths) == 4
    assert any(h["source_path"] == "hillside.txt" and "hatch" in h["text"] for h in expanded)
    assert sum(len(h["text"]) for h in expanded) <= 320


@pytest.mark.parametrize(
    "question,document",
    [
        ('What does "site guide.pdf" specify?', "site guide.pdf"),
        ("What does site guide.pdf specify?", "site guide.pdf"),
        ("What does guide.pdf.docx specify?", None),
    ],
)
def test_file_names_with_shared_suffixes(
    workspace: Path, question: str, document: str | None
) -> None:
    from chatty.rag.coverage import expand_named_file
    from chatty.rag.retrieval import retrieve_passages

    with sqlite3.connect(workspace) as db:
        db.execute("UPDATE papers SET source_path='site guide.pdf' WHERE id=1")
        db.execute("UPDATE papers SET source_path='guide.pdf' WHERE id=2")
    root = workspace.parents[1]
    hits = retrieve_passages(root, "valley hatch", mode="exact")["results"]
    _, coverage = expand_named_file(root, question, hits, 1024)
    assert (coverage.document if coverage else None) == document


@pytest.mark.usefixtures("workspace")
def test_only_named_file_cannot_cite_a_competing_document() -> None:
    question = "Using only valley-compass.pdf, what does it say about the hatch?"
    with respx.mock() as router:
        endpoint = router.post("https://model.test/v1/chat/completions").respond(
            200, json={"choices": [{"message": {"content": '{"claims":[]}'}}]}
        )
        result = CliRunner().invoke(app, ["ask", question, "--mode", "exact", "--json"])
    assert result.exit_code == 7, result.output
    prompt = json.loads(json.loads(endpoint.calls[0].request.content)["messages"][-1]["content"])
    assert {s["title"] for s in prompt["sources"]} == {"Valley compass"}
    assert json.loads(result.stdout)["coverage"]["all_indexed_text_shown"]
