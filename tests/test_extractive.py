"""Exercise extractive answers through the public CLI and the real SQLite verifier."""

import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
import respx
from typer.testing import CliRunner

from chatty.cli import app

NORTH = "North measured 72 female participants at enrollment."
SOUTH = "At three years, 19/26 South participants completed follow-up."


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://model.test/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "unused-test-key")
    monkeypatch.setenv("CHATTY_MODEL", "test-model")
    monkeypatch.setenv("CHATTY_CONTEXT_WINDOW", "8192")
    monkeypatch.setenv("CHATTY_RAG_WORKSPACE", str(tmp_path))
    folder = tmp_path / "sqlite"
    folder.mkdir()
    path = folder / "litkit.sqlite3"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE papers(id INTEGER PRIMARY KEY, title TEXT, doc_id TEXT, abstract TEXT);
            CREATE TABLE chunks(id INTEGER PRIMARY KEY, paper_id INTEGER, ord INTEGER, text TEXT);
            INSERT INTO papers VALUES(1,'North cohort','north','North survey at enrollment'),
                                     (2,'South follow-up','south','South three-year results'),
                                     (3,'Device trial','device','A trial of monitoring devices');
        """)
        db.executemany(
            "INSERT INTO chunks VALUES(?,?,0,?)",
            [
                (11, 1, NORTH),
                (21, 2, SOUTH),
                (
                    31,
                    3,
                    "The Hand-10 recorded participants’ own counts. The masked assessment used the Lab-4.",
                ),
            ],
        )
        db.commit()
    return path


def invoke(
    question: str, respond: Callable[[dict[str, Any]], dict[str, Any]], *extra: str
) -> tuple[int, dict[str, Any]]:
    def endpoint(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        data = respond(json.loads(body["messages"][-1]["content"]))
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(data)}}]})

    with respx.mock() as router:
        router.post("https://model.test/v1/chat/completions").mock(side_effect=endpoint)
        res = CliRunner().invoke(
            app, ["ask", question, "--extractive", "--mode", "exact", "--json", *extra]
        )
    assert res.exit_code in (0, 1, 7), (res.output, res.exception)
    if not res.output and res.exception:
        raise res.exception
    return res.exit_code, json.loads(res.stdout or res.stderr)


def select_papers(payload: dict[str, Any], *titles: str) -> dict[str, Any]:
    ids = {p["title"]: p["id"] for p in payload["papers"]}
    return {"selections": [[ids[title]] for title in titles]}


@pytest.mark.usefixtures("workspace")
def test_bundled_demo_exposes_the_answer_before_choosing_a_report() -> None:
    created = CliRunner().invoke(app, ["corpus", "create", "demo", "--example"])
    assert created.exit_code == 0, created.output

    def respond(payload: dict[str, Any]) -> dict[str, Any]:
        if "papers" in payload:
            return {
                "selections": [
                    [p["id"] for p in payload["papers"] if "antiquated stoves" in p["matched_text"]]
                ]
            }
        if "sources" in payload:
            return {
                "selections": [
                    [
                        e["id"]
                        for source in payload["sources"]
                        for e in source["excerpts"]
                        if "antiquated stoves" in e["quote"]
                    ]
                ]
            }
        return {"supported": [True], "missing_parts": []}

    rc, result = invoke(
        "What were the Black Beauties in Los Alamos kitchens?", respond, "--corpus", "demo"
    )
    assert rc == 0, result
    assert "antiquated stoves" in result["answer"]
    assert result["verification"]["claims"][0]["quote_match"] == "exact"


def test_long_report_preview_includes_matching_sentence_after_cutoff(workspace: Path) -> None:
    answer = "The photon filter used an amber coating."
    with closing(sqlite3.connect(workspace)) as db:
        db.execute(
            "UPDATE chunks SET text=? WHERE paper_id=3", ("An introductory note. " * 50 + answer,)
        )
        db.commit()

    def respond(payload: dict[str, Any]) -> dict[str, Any]:
        if "papers" in payload:
            return {
                "selections": [[p["id"] for p in payload["papers"] if answer in p["matched_text"]]]
            }
        if "sources" in payload:
            return {
                "selections": [
                    [
                        e["id"]
                        for source in payload["sources"]
                        for e in source["excerpts"]
                        if e["quote"] == answer
                    ]
                ]
            }
        return {"supported": [True], "missing_parts": []}

    rc, result = invoke("Which color was used for the photon filter?", respond)
    assert rc == 0, result
    assert result["citations"][0]["quote"] == answer


@pytest.mark.parametrize("withheld", [False, True])
def test_two_reports_require_a_verified_excerpt_from_each(workspace: Path, withheld: bool) -> None:
    if withheld:
        with closing(sqlite3.connect(workspace)) as db:
            db.execute(
                "UPDATE chunks SET text=? WHERE paper_id=2", ("South follow-up was planned.",)
            )
            # Even if discovery metadata supplies the answer, it is not a citable excerpt.
            db.execute("UPDATE papers SET abstract=? WHERE id=2", (SOUTH,))
            db.commit()

    def respond(payload: dict[str, Any]) -> dict[str, Any]:
        if "papers" in payload:
            return select_papers(payload, "North cohort", "South follow-up")
        if "sources" in payload:
            sources = {s["title"]: s["excerpts"] for s in payload["sources"]}
            return {
                "selections": [
                    [e["id"] for e in sources["North cohort"] if e["quote"] == NORTH],
                    [e["id"] for e in sources["South follow-up"] if e["quote"] == SOUTH],
                ]
            }
        assert "proposed" in payload
        return {"supported": [True, not withheld], "missing_parts": []}

    rc, result = invoke(
        "How many enrolled in North and how many completed South follow-up?", respond
    )
    assert rc == (7 if withheld else 0)
    assert result["ok"] is (not withheld)
    assert result["missing_parts"] == (["how many completed South follow-up?"] if withheld else [])
    assert [c["quote"] for c in result["citations"]] == ([NORTH] if withheld else [NORTH, SOUTH])
    assert [c["handle"].split("#")[0] for c in result["citations"]] == (
        ["evidence:v1:paper:1"] if withheld else ["evidence:v1:paper:1", "evidence:v1:paper:2"]
    )
    assert all(r["quote_match"] == "exact" for r in result["verification"]["claims"])


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.usefixtures("workspace")
def test_source_text_controls_device_roles(swap: bool) -> None:
    def respond(payload: dict[str, Any]) -> dict[str, Any]:
        if "papers" in payload:
            return select_papers(payload, "Device trial", "Device trial")
        if "sources" in payload:
            source = next(s for s in payload["sources"] if s["title"] == "Device trial")
            return {
                "selections": [
                    [e["id"] for e in source["excerpts"] if model in e["quote"]]
                    for model in (("Lab-4", "Hand-10") if swap else ("Hand-10", "Lab-4"))
                ]
            }
        # A literal quote for the wrong role must not survive the relevance check.
        return {"supported": [not swap, not swap], "missing_parts": []}

    rc, result = invoke(
        "Which device recorded counts and which device was used for masked assessments?", respond
    )
    assert rc == (7 if swap else 0)
    if swap:
        assert not result["citations"]
        assert result["missing_parts"] == [
            "Which device recorded counts",
            "which device was used for masked assessments?",
        ]
    else:
        assert [c["quote"] for c in result["citations"]] == [
            "The Hand-10 recorded participants’ own counts.",
            "The masked assessment used the Lab-4.",
        ]


def test_table_cell_keeps_row_column_and_exact_value(workspace: Path) -> None:
    with closing(sqlite3.connect(workspace)) as db:
        db.execute(
            "UPDATE chunks SET text=? WHERE paper_id=1",
            ("| Arm | Measured yield |\n| --- | --- |\n| Wet | 17.5 |\n| Dry | 24.6 |",),
        )
        db.commit()

    def respond(payload: dict[str, Any]) -> dict[str, Any]:
        if "papers" in payload:
            return select_papers(payload, "North cohort")
        if "sources" in payload:
            candidates = next(
                s["excerpts"] for s in payload["sources"] if s["title"] == "North cohort"
            )
            cell = next(e for e in candidates if e.get("table_row") == "Dry")
            assert cell["table_column"] == "Measured yield"
            return {"selections": [[cell["id"]]]}
        return {"supported": [True], "missing_parts": []}

    rc, result = invoke("Which dry yield did North report?", respond)
    assert rc == 0
    citation = result["citations"][0]
    assert (citation["table_row"], citation["table_column"], citation["quote"]) == (
        "Dry",
        "Measured yield",
        "24.6",
    )
    assert result["verification"]["claims"][0]["table_cell_match"]


@pytest.mark.parametrize(
    "problem", ["omitted_selection", "foreign_id", "omitted", "unbounded_text"]
)
@pytest.mark.usefixtures("workspace")
def test_bad_or_incomplete_selections_cannot_return_success(problem: str) -> None:
    def respond(payload: dict[str, Any]) -> dict[str, Any]:
        if "papers" in payload:
            return select_papers(payload, "North cohort")
        if "sources" in payload:
            if problem == "omitted_selection":
                return {"selections": []}
            return {"selections": [[99] if problem == "foreign_id" else [1]]}
        return {
            "supported": [True],
            "missing_parts": ["South" if problem == "omitted" else "invented unsupported answer"],
        }

    question = "North enrollment and South follow-up?"
    rc, result = invoke(question, respond)
    if problem in ("omitted_selection", "foreign_id"):
        assert rc == 1 and result["error"]["code"] == "invalid_model_response"
    else:
        assert rc == 7
        assert result["missing_parts"] == (["South"] if problem == "omitted" else [question])
        assert "invented" not in result["answer"]


def test_selected_source_changed_before_local_verification(workspace: Path) -> None:
    def respond(payload: dict[str, Any]) -> dict[str, Any]:
        if "papers" in payload:
            return select_papers(payload, "North cohort")
        if "sources" in payload:
            return {"selections": [[payload["sources"][0]["excerpts"][0]["id"]]]}
        with closing(sqlite3.connect(workspace)) as db:
            db.execute("UPDATE chunks SET text='The report was corrected.' WHERE paper_id=1")
            db.commit()
        return {"supported": [True], "missing_parts": []}

    rc, result = invoke("What was the North enrollment?", respond)
    assert rc == 7 and not result["citations"]
    assert NORTH not in result["answer"]


@pytest.mark.usefixtures("workspace")
def test_excerpt_must_belong_to_the_report_chosen_for_that_part() -> None:
    def respond(payload: dict[str, Any]) -> dict[str, Any]:
        if "papers" in payload:
            return select_papers(payload, "North cohort", "South follow-up")
        excerpts = {s["title"]: s["excerpts"][0]["id"] for s in payload["sources"]}
        return {"selections": [[excerpts["South follow-up"]], [excerpts["North cohort"]]]}

    rc, result = invoke("How many enrolled in North and who completed South follow-up?", respond)
    assert rc == 1 and result["error"]["code"] == "invalid_model_response"


def test_fraction_question_retains_a_count_under_a_one_excerpt_limit(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    answer = "The trial retained 14/17 after six months."
    with closing(sqlite3.connect(workspace)) as db:
        db.execute(
            "UPDATE chunks SET text=? WHERE paper_id=1",
            (
                "The trial recorded many participants for follow-up in the trial registry. "
                + answer,
            ),
        )
        db.commit()
    monkeypatch.setenv("CHATTY_RAG_TOP_CHUNKS", "1")

    def respond(payload: dict[str, Any]) -> dict[str, Any]:
        if "papers" in payload:
            return select_papers(payload, "North cohort")
        if "sources" in payload:
            (cell,) = payload["sources"][0]["excerpts"]
            assert cell["quote"] == answer
            return {"selections": [[cell["id"]]]}
        return {"supported": [True], "missing_parts": []}

    rc, result = invoke(
        "In the North trial, how many participants returned for follow-up out of how many?", respond
    )
    assert rc == 0
    assert result["citations"][0]["quote"] == answer


def test_packed_tables_preserve_both_sides_of_join_and_escaped_labels(workspace: Path) -> None:
    text = (
        "| Site | Reading |\n| --- | --- |\n| North | 3 |\n| South | 9 | "
        "| Site | Value \\| percent |\n| --- | --- |\n| South \\| West | 8 |"
    )
    with closing(sqlite3.connect(workspace)) as db:
        db.execute("UPDATE chunks SET text=? WHERE paper_id=1", (text,))
        db.commit()

    def respond(payload: dict[str, Any]) -> dict[str, Any]:
        if "papers" in payload:
            return select_papers(payload, "North cohort")
        if "sources" in payload:
            cells = {e["quote"]: e for e in payload["sources"][0]["excerpts"]}
            assert cells["9"]["table_row"] == "South"
            assert cells["8"]["table_column"] == "Value | percent"
            return {"selections": [[cells["9"]["id"], cells["8"]["id"]]]}
        return {"supported": [True], "missing_parts": []}

    rc, result = invoke("What did North report for the southern sites?", respond)
    assert rc == 0
    assert [c["table_row"] for c in result["citations"]] == ["South", "South | West"]
    assert all(c["table_cell_match"] for c in result["verification"]["claims"])


@pytest.mark.usefixtures("workspace")
def test_non_text_response_is_a_structured_error() -> None:
    with respx.mock() as router:
        router.post("https://model.test/v1/chat/completions").respond(
            200, json={"choices": [{"message": {"content": [{"type": "text", "text": "str"}]}}]}
        )
        res = CliRunner().invoke(
            app, ["ask", "North enrollment?", "--extractive", "--mode", "exact", "--json"]
        )
    assert res.exit_code == 1 and not res.stdout
    assert json.loads(res.stderr)["error"]["code"] == "invalid_model_response"


def test_report_found_by_title_can_answer_with_different_words(workspace: Path) -> None:
    quote = "Collection lasted 48 hours."
    with closing(sqlite3.connect(workspace)) as db:
        db.execute("UPDATE chunks SET text=? WHERE paper_id=1", (quote,))
        db.commit()

    def respond(payload: dict[str, Any]) -> dict[str, Any]:
        if "papers" in payload:
            return select_papers(payload, "North cohort")
        if "sources" in payload:
            (candidate,) = payload["sources"][0]["excerpts"]
            assert candidate["quote"] == quote
            return {"selections": [[candidate["id"]]]}
        return {"supported": [True], "missing_parts": []}

    rc, result = invoke("North duration?", respond)
    assert rc == 0 and result["citations"][0]["quote"] == quote


@pytest.mark.parametrize(
    "reference", ["alpha.txt", "/inputs/alpha.txt", "https://doi.org/10.5555/alpha"]
)
def test_named_file_disambiguates_identically_titled_reports(
    workspace: Path, reference: str
) -> None:
    with closing(sqlite3.connect(workspace)) as db:
        db.execute("ALTER TABLE papers ADD COLUMN source_path TEXT")
        db.execute("ALTER TABLE papers ADD COLUMN doi TEXT")
        db.execute("UPDATE papers SET doi='10.5555/alpha' WHERE id=1")
        db.execute("UPDATE papers SET title='Bench results', abstract='' WHERE id IN (1,2)")
        for pid, name, value in [(1, "alpha.txt", 3), (2, "beta.txt", 7)]:
            db.execute("UPDATE papers SET source_path=? WHERE id=?", (name, pid))
            db.execute(
                "UPDATE chunks SET text=? WHERE paper_id=?", (f"Mean yield was {value} mL.", pid)
            )
        db.commit()

    def respond(payload: dict[str, Any]) -> dict[str, Any]:
        if "papers" in payload:
            wrong = next(p for p in payload["papers"] if "beta.txt" in p["identifiers"])
            return {"selections": [[wrong["id"]]]}
        if "sources" in payload:
            (source,) = payload["sources"]
            assert "alpha.txt" in source["identifiers"]
            return {"selections": [[source["excerpts"][0]["id"]]]}
        assert "alpha.txt" in payload["evidence"][0]["identifiers"]
        return {"supported": [True], "missing_parts": []}

    rc, result = invoke(f"Using only {reference}, what was the mean yield?", respond)
    assert rc == 0
    (citation,) = result["citations"]
    assert "file:alpha.txt#" in citation["handle"] and citation["quote"] == "Mean yield was 3 mL."


def test_named_file_can_be_compared_to_a_report_named_by_title(workspace: Path) -> None:
    with closing(sqlite3.connect(workspace)) as db:
        db.execute("ALTER TABLE papers ADD COLUMN source_path TEXT")
        db.execute("UPDATE papers SET source_path='alpha.txt' WHERE id=1")
        db.commit()

    def respond(payload: dict[str, Any]) -> dict[str, Any]:
        if "papers" in payload:
            return {
                "selections": [
                    [
                        p["id"]
                        for p in payload["papers"]
                        if p["title"] in ("North cohort", "South follow-up")
                    ]
                ]
            }
        if "sources" in payload:
            assert {p["title"] for p in payload["sources"]} == {"North cohort", "South follow-up"}
            return {"selections": [[p["excerpts"][0]["id"] for p in payload["sources"]]]}
        return {"supported": [True], "missing_parts": []}

    rc, result = invoke(
        "Compare the participant counts in alpha.txt and the South follow-up.", respond
    )
    assert rc == 0 and {c["quote"] for c in result["citations"]} == {NORTH, SOUTH}


def test_semantic_hit_survives_a_one_excerpt_limit(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chatty.rag import extractive
    from chatty.rag.retrieval import retrieve_passages

    with closing(sqlite3.connect(workspace)) as db:
        db.execute("UPDATE chunks SET text='Preamble.' WHERE paper_id=1")
        db.execute("INSERT INTO chunks VALUES(12,1,1,'Collection lasted 48 hours.')")
        db.commit()
    monkeypatch.setenv("CHATTY_RAG_TOP_CHUNKS", "1")
    hits = retrieve_passages(workspace.parent.parent, "48 hours", mode="exact", limit=1)
    hits["effective_mode"] = "semantic"
    monkeypatch.setattr(extractive, "retrieve_passages", lambda *_args, **_kwargs: hits)

    def respond(payload: dict[str, Any]) -> dict[str, Any]:
        if "papers" in payload:
            return select_papers(payload, "North cohort")
        if "sources" in payload:
            (candidate,) = payload["sources"][0]["excerpts"]
            assert candidate["quote"] == "Collection lasted 48 hours."
            return {"selections": [[candidate["id"]]]}
        return {"supported": [True], "missing_parts": []}

    rc, result = invoke("What was the North duration?", respond, "--mode", "semantic")
    assert rc == 0 and result["citations"][0]["quote"] == "Collection lasted 48 hours."


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Using only alpha.txt, not sub/alpha.txt, what was reported?", [NORTH]),
        ("Using only /inputs/sub/alpha.txt, what was reported?", [SOUTH]),
        (
            "What counts were reported using only alpha.txt, and what counts were reported using only sub/alpha.txt?",
            [NORTH, SOUTH],
        ),
    ],
)
def test_report_restriction_is_resolved_once_per_part(
    workspace: Path, question: str, expected: list[str]
) -> None:
    with closing(sqlite3.connect(workspace)) as db:
        db.execute("ALTER TABLE papers ADD COLUMN source_path TEXT")
        db.execute("UPDATE papers SET source_path='alpha.txt' WHERE id=1")
        db.execute("UPDATE papers SET source_path='sub/alpha.txt' WHERE id=2")
        db.commit()

    def respond(payload: dict[str, Any]) -> dict[str, Any]:
        if "papers" in payload:
            return {"selections": [[] for _ in expected]}
        if "sources" in payload:
            by_paper = {p["paper"]: p["excerpts"] for p in payload["sources"]}
            selected = []
            for part, quote in zip(payload["parts"], expected, strict=True):
                (paper,) = part["papers"]
                selected.append([next(e["id"] for e in by_paper[paper] if e["quote"] == quote)])
            return {"selections": selected}
        return {"supported": [True for _ in expected], "missing_parts": []}

    rc, result = invoke(question, respond)
    assert rc == 0 and [c["quote"] for c in result["citations"]] == expected


def test_only_baseline_data_is_a_method_constraint(workspace: Path) -> None:
    quote = "Using only baseline data, North measured an average yield of 3 mL."
    with closing(sqlite3.connect(workspace)) as db:
        db.execute("UPDATE chunks SET text=? WHERE paper_id=1", (quote,))
        db.commit()

    def respond(payload: dict[str, Any]) -> dict[str, Any]:
        if "papers" in payload:
            return select_papers(payload, "North cohort")
        if "sources" in payload:
            return {"selections": [[payload["sources"][0]["excerpts"][0]["id"]]]}
        return {"supported": [True], "missing_parts": []}

    rc, result = invoke("What yield did North measure using only baseline data?", respond)
    assert rc == 0 and result["citations"][0]["quote"] == quote


def test_each_part_can_cite_one_of_two_permitted_reports(workspace: Path) -> None:
    with closing(sqlite3.connect(workspace)) as db:
        db.execute("ALTER TABLE papers ADD COLUMN source_path TEXT")
        db.execute("UPDATE papers SET source_path='alpha.txt' WHERE id=1")
        db.execute("UPDATE papers SET source_path='sub/alpha.txt' WHERE id=2")
        db.commit()

    def respond(payload: dict[str, Any]) -> dict[str, Any]:
        if "papers" in payload:
            return select_papers(payload, "North cohort", "South follow-up")
        if "sources" in payload:
            ids = {e["quote"]: e["id"] for source in payload["sources"] for e in source["excerpts"]}
            return {"selections": [[ids[NORTH]], [ids[SOUTH]]]}
        return {"supported": [True, True], "missing_parts": []}

    rc, result = invoke(
        "Using only alpha.txt and sub/alpha.txt, what was the North count and what was the South count?",
        respond,
    )
    assert rc == 0 and [c["quote"] for c in result["citations"]] == [NORTH, SOUTH]


@pytest.mark.parametrize("reference", ["PMID:99999", "https://pubmed.ncbi.nlm.nih.gov/99999/"])
def test_unknown_pubmed_reference_cannot_fall_back_to_another_paper(
    workspace: Path, reference: str
) -> None:
    with closing(sqlite3.connect(workspace)) as db:
        db.execute("ALTER TABLE papers ADD COLUMN pmid TEXT")
        db.execute("UPDATE papers SET pmid='11111' WHERE id=1")
        db.commit()

    def respond(payload: dict[str, Any]) -> dict[str, Any]:
        assert "papers" in payload
        return select_papers(payload, "North cohort")

    rc, result = invoke(f"Using only {reference}, what was North enrollment?", respond)
    assert rc == 7 and not result["citations"]


@pytest.mark.parametrize("offline", [True, False])
def test_prompt_fits_by_bytes_without_tiktoken_vocabulary(
    monkeypatch: pytest.MonkeyPatch, offline: bool
) -> None:
    """Whether or not offline mode is set, a vocabulary that can't load means a byte count."""
    import tiktoken

    from chatty.config import Config
    from chatty.rag.extractive import _SELECT, _Prompt, _Selection
    from chatty.rag.models import is_offline_mode

    unreachable = MagicMock(side_effect=ConnectionError("unreachable"))
    monkeypatch.setattr(tiktoken, "get_encoding", unreachable)
    if offline:
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert is_offline_mode() is offline
    prompt = _Prompt(Config(), 8192, _SELECT, _Selection)

    def size(payload: dict[str, Any]) -> int:
        messages = [*prompt.messages(payload), prompt.schema_message]
        return sum(len(m.content.encode()) + 4 for m in messages)

    room = prompt.budget - size({"question": ""})
    assert size({"question": "x" * room}) == prompt.budget
    assert prompt.fits({"question": "x" * room})
    assert not prompt.fits({"question": "x" * (room + 1)})
    assert unreachable.call_count == (0 if offline else 1)


def test_prompt_counts_special_token_text_as_ordinary_text() -> None:
    """Text that contains <|endoftext|> is sized with tiktoken, never below the same text without it."""
    from chatty.config import Config
    from chatty.core.tokenizer import encoding
    from chatty.rag.extractive import _SELECT, _Prompt, _Selection

    config = Config()
    assert encoding(config.model) is not None
    prompt = _Prompt(config, 8192, _SELECT, _Selection)
    # About 0.75 tokens a character, so four characters a token undercounts it threefold.
    measurements = "7.3 ± 0.2 mg/L; "
    too_long = measurements * 600
    assert not prompt.fits({"question": too_long})
    assert not prompt.fits({"question": "<|endoftext|> " + too_long})
    # A byte count would refuse this one.
    shorter = {"question": "<|endoftext|> " + measurements * 400}
    assert sum(len(m.content.encode()) for m in prompt.messages(shorter)) > prompt.budget
    assert prompt.fits(shorter)


@pytest.fixture
def manual(workspace: Path) -> Path:
    with closing(sqlite3.connect(workspace)) as db:
        db.executescript("""
            ALTER TABLE papers ADD COLUMN source_path TEXT;
            UPDATE papers SET source_path='manuals/valley-compass.pdf', title='Valley compass',
                abstract='Valley compass overview' WHERE id=1;
            UPDATE papers SET source_path='south.txt' WHERE id=2;
            UPDATE chunks SET text='Valley compass overview. Unpack the latch.' WHERE id=11;
            INSERT INTO chunks VALUES(12,1,1,'Rotate both stops.'),
                (13,1,2,'Choose cobalt.');
        """)
    return workspace


@pytest.mark.parametrize("requested", ["setting", "voltage"])
@pytest.mark.parametrize(
    "source", ["the valley compass manual", "/inputs/manuals/valley-compass.pdf"]
)
@pytest.mark.usefixtures("manual")
def test_short_manual_offers_last_page_even_without_matching_terms(
    monkeypatch: pytest.MonkeyPatch, requested: str, source: str
) -> None:
    monkeypatch.setenv("CHATTY_RAG_TOP_CHUNKS", "1")

    def respond(payload: dict[str, Any]) -> dict[str, Any]:
        if "papers" in payload:
            return select_papers(payload, "Valley compass")
        if "sources" in payload:
            (source,) = payload["sources"]
            ids = {e["quote"]: e["id"] for e in source["excerpts"]}
            assert set(ids) == {
                "Valley compass overview.",
                "Unpack the latch.",
                "Rotate both stops.",
                "Choose cobalt.",
            }
            return {"selections": [[ids["Choose cobalt."]] if requested == "setting" else []]}
        return {"supported": [True], "missing_parts": []}

    rc, result = invoke(
        f"Using only {source}, which {requested} does the Valley compass specify?", respond
    )
    assert result["coverage"]["status"] == "full"
    if requested == "setting":
        assert rc == 0 and result["citations"][0]["quote"] == "Choose cobalt."
        assert "file:manuals/valley-compass.pdf#chunk:2~" in result["citations"][0]["handle"]
        assert result["verification"]["claims"][0]["quote_match"] == "exact"
    else:
        assert rc == 7 and not result["citations"]
        assert result["verification"]["code"] == "insufficient_evidence"


@pytest.mark.usefixtures("manual")
def test_named_files_outside_shortlist_share_the_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHATTY_RAG_TOP_PAPERS", "1")
    monkeypatch.setenv("CHATTY_RAG_TOP_CHUNKS", "1")

    def respond(payload: dict[str, Any]) -> dict[str, Any]:
        if "papers" in payload:
            return {"selections": [[], []]}
        if "sources" in payload:
            sources = {s["paper"]: s for s in payload["sources"]}
            selected = []
            for part, quote in zip(payload["parts"], ["Choose cobalt.", SOUTH], strict=True):
                (paper,) = part["papers"]
                selected.append(
                    [next(e["id"] for e in sources[paper]["excerpts"] if e["quote"] == quote)]
                )
            return {"selections": selected}
        return {"supported": [True, True], "missing_parts": []}

    rc, result = invoke(
        "Using only valley-compass.pdf, which setting is recommended, "
        "and what was reported using only south.txt?",
        respond,
    )
    assert rc == 0 and [c["quote"] for c in result["citations"]] == [
        "Choose cobalt.",
        SOUTH,
    ], result


@pytest.mark.parametrize(
    "reference,other",
    [
        ("valley-compass.pdf", "other/valley-compass.pdf"),
        ("the valley compass manual", "other/valley-compass.pdf"),
        ("the valley compass manual", "other/valley-compass.txt"),
    ],
)
def test_ambiguous_file_cannot_expand_an_exclusive_source(
    manual: Path, reference: str, other: str
) -> None:
    with closing(sqlite3.connect(manual)) as db:
        db.execute("UPDATE papers SET source_path=? WHERE id=2", (other,))
        db.commit()

    def respond(payload: dict[str, Any]) -> dict[str, Any]:
        assert "papers" in payload
        return select_papers(payload, "Valley compass")

    rc, result = invoke(f"Using only {reference}, what was South's setting?", respond)
    assert rc == 7 and not result["citations"]
    assert result["coverage"] == {"status": "unknown"}


@pytest.mark.parametrize("bound", ["characters", "context"])
def test_named_file_respects_selection_budget_and_scope(
    manual: Path, monkeypatch: pytest.MonkeyPatch, bound: str
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("CHATTY_CONTEXT_WINDOW", "2300")
    with closing(sqlite3.connect(manual)) as db:
        db.execute("UPDATE chunks SET text=? WHERE id=12", ("Rotate " * 400 + "both stops.",))
        db.commit()
    budget = 100 if bound == "characters" else 4000
    offered: list[str] = []

    def respond(payload: dict[str, Any]) -> dict[str, Any]:
        if "papers" in payload:
            return select_papers(payload, "South follow-up")
        (source,) = payload["sources"]
        assert source["identifiers"] == ["manuals/valley-compass.pdf"]
        offered.extend(e["quote"] for e in source["excerpts"])
        fields: list[str] = [
            *offered,
            *source["identifiers"],
            source["title"],
            source["description"],
        ]
        assert sum(len(value) for value in fields) <= budget
        return {"selections": [[]]}

    rc, result = invoke(
        "Using only valley-compass.pdf, what was the South follow-up setting?",
        respond,
        "--max-chars",
        str(budget),
    )
    assert rc == 7 and not result["citations"]
    assert offered and all("Rotate" not in q and q != SOUTH for q in offered)
    assert result["coverage"]["status"] == "partial"
    assert result["coverage"]["passages_shown_in_full"] < 3


def test_title_inside_file_reference_cannot_add_an_unrelated_source(manual: Path) -> None:
    with closing(sqlite3.connect(manual)) as db:
        db.execute("UPDATE papers SET title='Compass' WHERE id=2")
        db.commit()

    def respond(payload: dict[str, Any]) -> dict[str, Any]:
        if "papers" in payload:
            return select_papers(payload, "Compass")
        (source,) = payload["sources"]
        assert source["identifiers"] == ["manuals/valley-compass.pdf"]
        return {"selections": [[]]}

    rc, result = invoke("Using only valley-compass.pdf, what was the South setting?", respond)
    assert rc == 7 and not result["citations"]


@pytest.mark.parametrize("duplicate", [False, True])
def test_exclusive_file_spelling_requires_one_owner(manual: Path, duplicate: bool) -> None:
    with closing(sqlite3.connect(manual)) as db:
        db.execute(
            "UPDATE papers SET source_path='manuals/Valley-Compass.PDF' WHERE id=?",
            (2 if duplicate else 1,),
        )
        db.commit()
    offered: list[str] = []

    def respond(payload: dict[str, Any]) -> dict[str, Any]:
        if "papers" in payload:
            return select_papers(payload, "Valley compass")
        offered.extend(e["quote"] for s in payload["sources"] for e in s["excerpts"])
        return {"selections": [[]]}

    rc, result = invoke(
        "Using only manuals/valley-compass.pdf, what did the Valley compass and South report?",
        respond,
    )
    assert rc == 7 and not result["citations"]
    assert ("Choose cobalt." in offered) is not duplicate
    assert SOUTH not in offered


def test_exclusive_file_matching_uses_unicode_case_rules(manual: Path) -> None:
    with closing(sqlite3.connect(manual)) as db:
        db.execute("UPDATE papers SET source_path='manuals/étude.pdf' WHERE id=1")
        db.execute("UPDATE papers SET source_path='manuals/ÉTUDE.PDF' WHERE id=2")
        db.commit()

    def respond(payload: dict[str, Any]) -> dict[str, Any]:
        assert "papers" in payload
        return select_papers(payload, "South follow-up")

    rc, result = invoke(
        "Using only manuals/étude.pdf, what was the Valley compass and South follow-up setting?",
        respond,
    )
    assert rc == 7 and not result["citations"]


@pytest.mark.parametrize(
    "case,shown,whole",
    [
        ("all", 3, 3),
        ("first", 1, 1),
        ("cutoff", 1, 0),
        ("catalog", 0, 0),
        ("duplicate", 3, 2),
        ("abstract", 1, 1),
        ("table", 3, 2),
        ("clipped", 3, 2),
    ],
)
def test_extractive_coverage_only_counts_offered_evidence(
    manual: Path, case: str, shown: int, whole: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chatty.rag import extractive
    from chatty.rag.coverage import NamedFile, compact_file

    if case == "clipped":

        def clipped(workspace: Path, name: str, max_chars: int) -> NamedFile:
            doc = compact_file(workspace, name, max_chars)
            assert doc and doc.passages
            doc.passages[1].update(text="Rotate", text_truncated=True)
            return doc

        monkeypatch.setattr(extractive, "compact_file", clipped)
    budget = {"first": 85, "cutoff": 66, "catalog": 32}.get(case, 4000)
    with closing(sqlite3.connect(manual)) as db:
        if case == "first":
            db.execute("UPDATE chunks SET text='Valley compass. Unpack.' WHERE id=11")
            db.execute("UPDATE chunks SET text=? WHERE id IN (12,13)", ("Long page " * 20,))
        elif case == "duplicate":
            db.execute("UPDATE chunks SET text='Repeat. Repeat.' WHERE id=12")
        elif case == "abstract":
            db.execute("DELETE FROM chunks WHERE paper_id=1 AND id<>11")
            db.execute("UPDATE chunks SET ord=-1 WHERE id=11")
        elif case == "table":
            db.execute(
                "UPDATE chunks SET text='| Arm | Value |\n| --- | --- |\n| Dry | 45 |' WHERE id=12"
            )
        db.commit()
    offers: list[str] = []

    def respond(payload: dict[str, Any]) -> dict[str, Any]:
        if "papers" in payload:
            return {"selections": [[]]}
        (source,) = payload["sources"]
        offers.extend(e["quote"] for e in source["excerpts"])
        return {"selections": [[]]}

    rc, result = invoke(
        "Which voltage does the valley compass manual specify?", respond, "--max-chars", str(budget)
    )
    assert rc == 7 and result["verification"]["code"] == "insufficient_evidence"
    report = result["coverage"]
    count = 1 if case == "abstract" else 3
    assert report["document"] == "manuals/valley-compass.pdf"
    assert report["passages_shown"] == len(report["visible_passages"]) == shown
    assert report["passages_shown_in_full"] == whole
    assert report["indexed_passages"] == count
    assert report["status"] == ("full" if whole == count else "partial")
    assert report["all_indexed_text_shown"] is (whole == count)
    assert report["abstract_only"] is (case == "abstract")
    assert sum(p["characters"] for p in report["visible_passages"]) == sum(map(len, offers))
    assert f"{whole} of {count} indexed passages" in result["answer"]
    assert ("abstract only" in result["answer"]) is (case == "abstract")
    if case == "first":
        assert len(offers) == 2


@pytest.mark.usefixtures("manual")
def test_extractive_coverage_is_unknown_without_one_named_source() -> None:
    def respond(_payload: dict[str, Any]) -> dict[str, Any]:
        return {"selections": [[]]}

    rc, result = invoke("What voltage did South specify?", respond)
    assert rc == 7 and result["coverage"] == {"status": "unknown"}
    assert "coverage is unknown" in result["answer"]
