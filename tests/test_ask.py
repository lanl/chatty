import asyncio
import json
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest
import respx
from typer.testing import CliRunner

from chatty.cli import app


@pytest.fixture
def ask_demo(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://model.test/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "unused-test-key")
    monkeypatch.setenv("CHATTY_CONTEXT_WINDOW", "4096")
    monkeypatch.setenv("CHATTY_MODEL", "test-model")
    created = CliRunner().invoke(app, ["corpus", "create", "demo", "--example", "--json"])
    assert created.exit_code == 0, created.output
    return ["--corpus", "demo", "--mode", "exact", "--json"]


@pytest.mark.parametrize(("quote", "exit_code"), [("Black Beauties", 0), ("invented quotation", 7)])
def test_ask_checks_its_evidence_and_retries_only_an_unsupported_answer(
    ask_demo: list[str], quote: str, exit_code: int
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["model"] == "test-model" and payload["stream"] is False
        prompt = json.loads(payload["messages"][-1]["content"])
        assert prompt["question"] == '"Black Beauties"'
        assert "Black Beauties" in prompt["sources"][0]["text"]
        content = json.dumps(
            {
                "claims": [
                    {
                        "statement": "The report calls them Black Beauties.",
                        "handle": "S1",
                        "quote": quote,
                    }
                ]
            }
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    with respx.mock() as router:
        endpoint = router.post("https://model.test/v1/chat/completions").mock(side_effect=respond)
        result = CliRunner().invoke(app, ["ask", '"Black Beauties"', *ask_demo])
    assert result.exit_code == exit_code, (result.output, result.exception)
    assert endpoint.call_count == (1 if exit_code == 0 else 2)
    report = json.loads(result.stdout)
    assert report["verification"]["ok"] == (exit_code == 0)
    assert "Black Beauties" in report["answer"]
    (citation,) = report["citations"]
    assert citation["quote"] == quote and citation["handle"].startswith("evidence:")
    assert report["verification"]["claims"][0]["handle"] == citation["handle"]


def test_ask_empty_retrieval_skips_endpoint(ask_demo: list[str]) -> None:
    with respx.mock(assert_all_called=False) as router:
        result = CliRunner().invoke(app, ["ask", "unfindable-zzxxyy", *ask_demo])
        assert not router.calls
    assert result.exit_code == 7, result.output
    body = json.loads(result.stdout)
    assert body["citations"] == [] and not body["verification"]["ok"]


@pytest.mark.parametrize(
    ("repair", "expected", "status"),
    [
        ("empty", False, "unresolved"),
        ("subset", False, "unresolved"),
        ("missing-id-empty", False, "unresolved"),
        ("missing-id-subset", False, "unresolved"),
        ("missing-id-fixed", True, "verified"),
        ("unrelated", False, "unresolved"),
        ("malformed", False, "invalid_model_response"),
        ("exhausted", False, "invalid_model_response"),
        ("timeout", False, "endpoint_error"),
        ("corrected", True, "verified"),
    ],
)
def test_ask_preserves_verified_claims_and_unresolved_obligations_on_repair(
    ask_demo: list[str], monkeypatch: pytest.MonkeyPatch, repair: str, expected: bool, status: str
) -> None:
    good = {
        "statement": "The nickname is Black Beauties.",
        "handle": "S1",
        "quote": "Black Beauties",
    }
    bad = {
        "statement": "The nickname includes Beauties.",
        "handle": "S1",
        "quote": "invented quote",
    }
    fixed = {**bad, "quote": "Beauties"}
    if repair.startswith("missing-id"):
        bad["handle"] = "S999"
    if repair == "timeout":
        monkeypatch.setenv("CHATTY_TIMEOUT_S", "1")

    async def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        content = json.dumps({"claims": [good, bad]})
        if "response_format" in payload:
            prompt = json.loads(payload["messages"][-1]["content"])
            assert bad["statement"] in prompt["correction"]
            if repair == "timeout":
                await asyncio.sleep(10)
            if repair == "exhausted":
                return httpx.Response(
                    200,
                    json={"choices": [{"finish_reason": "length", "message": {"content": None}}]},
                )
            claims = {
                "empty": [],
                "subset": [good],
                "missing-id-empty": [],
                "missing-id-subset": [good],
                "missing-id-fixed": [fixed],
                "unrelated": [{**good, "statement": "An unrelated statement."}],
                "corrected": [fixed],
            }.get(repair)
            content = json.dumps({"claims": claims}) if claims is not None else "malformed"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    with respx.mock() as router:
        endpoint = router.post("https://model.test/v1/chat/completions").mock(side_effect=respond)
        result = CliRunner().invoke(app, ["ask", '"Black Beauties"', *ask_demo])
    assert result.exit_code == (0 if expected else 7), result.output
    # respx records the response only after the handler returns.
    assert endpoint.call_count == (1 if repair == "timeout" else 2)
    report = json.loads(result.stdout)
    assert report["ok"] is expected
    assert report["verification"]["code"] == ("ok" if expected else "claim_not_supported")
    assert [c["supported"] for c in report["verification"]["claims"]] == [True, expected]
    assert report["answer"] == f"{good['statement']} [1] {bad['statement']} [2]"
    if repair == "exhausted":
        assert "token limit" in report["repair"].pop("message")
    assert report["repair"] == {"status": status, "retained_supported_claims": [1]}


@pytest.mark.parametrize(
    ("statement", "label", "given", "retry_value", "expected", "checked_value"),
    [
        ("The output is 99%.", "Steel", 99, 12, False, "99"),
        ("The output is 99%.", "Steel", 99, None, False, "99"),
        ("The output is 99%.", "Steel", None, 12, False, "12"),
        ("The output is 12%.", "Steel", None, None, True, "12"),
        ("The output is 12 %/h.", "Steel", None, None, False, "12"),
        ("The output is 12 ms.", "Steel", None, None, False, "12"),
        ("Gear 1 output was 18 percent.", "Steel", None, None, False, "None"),
        ("Gear 1 output was 12 percent.", "Gear 1", None, None, True, "12"),
    ],
)
def test_ask_checks_the_claimed_table_measurement_after_repair(
    ask_demo: list[str],
    statement: str,
    label: str,
    given: int | None,
    retry_value: int | None,
    expected: bool,
    checked_value: str,
) -> None:
    import sqlite3
    from contextlib import closing

    from chatty.rag.litkit_provider import database_path

    created = CliRunner().invoke(app, ["corpus", "create", "sizes", "--json"])
    text = f"| Fixture | Output (%) |\n| --- | --- |\n| {label} | 12 |"
    with closing(sqlite3.connect(database_path(Path(json.loads(created.stdout)["path"])))) as db:
        db.executescript("""
            CREATE TABLE papers(id INTEGER PRIMARY KEY, title TEXT, doc_id TEXT);
            CREATE TABLE chunks(id INTEGER PRIMARY KEY, ord INTEGER, text TEXT, paper_id INTEGER);
            INSERT INTO papers VALUES(1, 'Output measurements', 'sizes');
        """)
        db.execute("INSERT INTO chunks VALUES (1, 0, ?, 1)", (text,))
        db.commit()
    args = ["sizes" if arg == "demo" else arg for arg in ask_demo]
    first = {
        "handle": "S1",
        "quote": f"{label} | 12",
        "statement": statement,
        "table_row": label,
        "table_column": "Output (%)",
        "value": given,
        "unit": "%" if given else None,
    }
    retry = {**first, "quote": "12", "value": retry_value, "unit": "%" if retry_value else None}

    def respond(request: httpx.Request) -> httpx.Response:
        claim = retry if "response_format" in json.loads(request.content) else first
        content = json.dumps({"claims": [claim]})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    with respx.mock() as router:
        endpoint = router.post("https://model.test/v1/chat/completions").mock(side_effect=respond)
        result = CliRunner().invoke(app, ["ask", label, *args])
    assert result.exit_code == (0 if expected else 7), result.output
    assert endpoint.call_count == (1 if expected else 2)
    report = json.loads(result.stdout)
    assert report["verification"]["claims"][0]["supported"] is expected
    assert str(report["citations"][0].get("value")) == checked_value


@pytest.mark.parametrize(
    ("statement", "quote", "supported"),
    [
        ("Depth at North was 15 ± 2 mm.", "15 ± 2 mm", True),
        ("Depth at North was 15 ± 4 mm.", "15 ± 2 mm", False),
        ("Depth at North was 15 ± 4 mm.", "| North | 15 ± 2 mm | 15 ± 4 mm |", False),
    ],
)
def test_ask_binds_stated_uncertainty_to_the_same_table_cell(
    statement: str, quote: str, supported: bool
) -> None:
    import sqlite3
    from contextlib import closing

    from chatty.config import Config
    from chatty.rag.answer import CitedStatement, Reply, _checked_answer
    from chatty.rag.litkit_provider import database_path

    created = CliRunner().invoke(app, ["corpus", "create", "depth", "--json"])
    workspace = Path(json.loads(created.stdout)["path"])
    source = "| Site | Depth | Width |\n| --- | --- | --- |\n| North | 15 ± 2 mm | 15 ± 4 mm |"
    with closing(sqlite3.connect(database_path(workspace))) as db:
        db.executescript("""
            CREATE TABLE papers(id INTEGER PRIMARY KEY, title TEXT, doc_id TEXT);
            CREATE TABLE chunks(id INTEGER PRIMARY KEY, ord INTEGER, text TEXT, paper_id INTEGER);
            INSERT INTO papers VALUES(1, 'Sites', 'depth');
        """)
        db.execute("INSERT INTO chunks VALUES (1, 0, ?, 1)", (source,))
        db.commit()
    claim = CitedStatement(
        handle="S1",
        statement=statement,
        quote=quote,
        value=15,
        unit="mm",
        table_row="North",
        table_column="Depth",
    )
    result = _checked_answer(
        Config(),
        workspace,
        "depth",
        {"S1": "paper:1#chunk:0"},
        [{"handle": "S1", "text": source}],
        Reply(claims=[claim]),
    )
    assert result["ok"] is supported
    assert result["verification"]["claims"][0]["supported"] is supported


@pytest.mark.parametrize(
    ("model", "configured", "sent"),
    [
        ("meta/muse-glimmer", None, None),
        ("meta/muse-glimmer", "high", "high"),
        ("test-model", None, None),
    ],
)
def test_ask_reasoning_effort_payload(
    ask_demo: list[str],
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    configured: str | None,
    sent: str | None,
) -> None:
    monkeypatch.setenv("CHATTY_MODEL", model)
    if configured:
        monkeypatch.setenv("CHATTY_REASONING_EFFORT", configured)
    with respx.mock() as router:
        endpoint = router.post("https://model.test/v1/chat/completions").respond(
            200, json={"choices": [{"message": {"content": '{"claims":[]}'}}]}
        )
        result = CliRunner().invoke(app, ["ask", '"Black Beauties"', *ask_demo])
    assert result.exit_code == 7, result.output
    payload = json.loads(endpoint.calls.last.request.content)
    assert payload.get("reasoning_effort") == sent
    assert ("reasoning_effort" in payload) == (sent is not None)


@pytest.mark.parametrize("limit", [None, 1])
def test_ask_waits_for_delayed_model_unless_a_deadline_is_configured(
    ask_demo: list[str], monkeypatch: pytest.MonkeyPatch, limit: int | None
) -> None:
    if limit is not None:
        monkeypatch.setenv("CHATTY_TIMEOUT_S", str(limit))
    deadlines = []
    timeout = asyncio.timeout

    def observed(seconds: float | None) -> asyncio.Timeout:
        deadlines.append(seconds)
        return timeout(seconds)

    monkeypatch.setattr(asyncio, "timeout", observed)

    async def delayed(request: httpx.Request) -> httpx.Response:
        assert request.extensions["timeout"]["read"] == limit
        await asyncio.sleep(2 if limit else 0.05)
        content = '{"claims":[{"handle":"S1","quote":"Black Beauties","statement":"The nickname was Black Beauties."}]}'
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    with respx.mock(assert_all_called=False) as router:
        router.post("https://model.test/v1/chat/completions").mock(side_effect=delayed)
        result = CliRunner().invoke(app, ["ask", '"Black Beauties"', *ask_demo])
    if limit is None:
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout)["verification"]["ok"]
        assert not any(d is not None for d in deadlines)
    else:
        assert result.exit_code == 1
        error = json.loads(result.stderr)["error"]
        assert error["code"] == "endpoint_error" and "timeout" in error["message"]


@pytest.mark.parametrize(
    ("reply", "exit_code"),
    [
        ("ordinary prose", 1),
        ('{"claims":[]}', 7),
        ('{"claims":[{"statement":"A claim","handle":"S999","quote":"Black Beauties"}]}', 1),
        ('{"claims":[{"statement":"A","handle":"S1","quote":"Black Beauties","unit":" "}]}', 1),
    ],
)
def test_ask_handles_malformed_abstaining_and_invented_citations(
    ask_demo: list[str], reply: str, exit_code: int
) -> None:
    with respx.mock() as router:
        router.post("https://model.test/v1/chat/completions").respond(
            200, json={"choices": [{"message": {"content": reply}}]}
        )
        result = CliRunner().invoke(app, ["ask", '"Black Beauties"', *ask_demo])
    assert result.exit_code == exit_code, result.output
    if exit_code == 1:
        assert json.loads(result.stderr)["error"]["code"] == "invalid_model_response"
    else:
        assert not json.loads(result.stdout)["verification"]["ok"]


def test_ask_fits_sources_inside_configured_window(
    ask_demo: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from chatty.client.openai_client import Message
    from chatty.core.compression import estimate_messages_tokens

    monkeypatch.setenv("CHATTY_CONTEXT_WINDOW", "320")
    with respx.mock() as router:
        endpoint = router.post("https://model.test/v1/chat/completions").respond(
            200, json={"choices": [{"message": {"content": '{"claims":[]}'}}]}
        )
        result = CliRunner().invoke(app, ["ask", '"Black Beauties"', *ask_demo])
    assert result.exit_code == 7, result.output
    messages = [Message(**m) for m in json.loads(endpoint.calls.last.request.content)["messages"]]
    assert estimate_messages_tokens(messages, "test-model") <= 240
    assert json.loads(messages[-1].content)["sources"]


def test_ask_citations_roundtrip_through_verify(ask_demo: list[str], tmp_path: Path) -> None:
    content = json.dumps(
        {"claims": [{"statement": "A nickname.", "handle": "S1", "quote": "Black Beauties"}]}
    )
    with respx.mock() as router:
        router.post("https://model.test/v1/chat/completions").respond(
            200, json={"choices": [{"message": {"content": content}}]}
        )
        result = CliRunner().invoke(app, ["ask", '"Black Beauties"', *ask_demo])
    path = tmp_path / "citations.jsonl"
    path.write_text("\n".join(json.dumps(c) for c in json.loads(result.stdout)["citations"]))
    check = CliRunner().invoke(app, ["verify", "--claims", str(path), "--corpus", "demo", "--json"])
    assert check.exit_code == 0, check.output


def test_ask_invalid_endpoint_url_returns_json(
    ask_demo: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:bad/v1")
    result = CliRunner().invoke(app, ["ask", '"Black Beauties"', *ask_demo])
    assert result.exit_code == 1 and json.loads(result.stderr)["error"]["code"] in {
        "invalid_config",
        "endpoint_error",
    }


@pytest.mark.parametrize(("quote", "ok"), [("GaugeProbe works", True), ("padding", False)])
def test_ask_verifies_only_visible_occurrences(ask_demo: list[str], quote: str, ok: bool) -> None:
    import sqlite3
    from contextlib import closing

    from chatty.rag.litkit_provider import database_path

    create = CliRunner().invoke(app, ["corpus", "create", "probe", "--json"])
    with closing(sqlite3.connect(database_path(Path(json.loads(create.stdout)["path"])))) as db:
        db.executescript("""
          CREATE TABLE papers(id INTEGER PRIMARY KEY, title TEXT, doc_id TEXT);
          CREATE TABLE chunks(id INTEGER PRIMARY KEY, ord INTEGER, text TEXT, paper_id INTEGER);
          INSERT INTO papers VALUES(1,'Notes','probe');
          INSERT INTO chunks VALUES(1,0,'GaugeProbe    works. Extra padding. GaugeProbe works.',1);
        """)
    args = list(ask_demo)
    args[args.index("demo")] = "probe"
    reply = json.dumps({"claims": [{"statement": "A result.", "handle": "S1", "quote": quote}]})
    with respx.mock() as router:
        router.post("https://model.test/v1/chat/completions").respond(
            200, json={"choices": [{"message": {"content": reply}}]}
        )
        result = CliRunner().invoke(app, ["ask", "GaugeProbe", "--max-chars", "24", *args])
    assert result.exit_code == (0 if ok else 7), (result.output, result.exception)
    row = json.loads(result.stdout)["verification"]["claims"][0]
    assert row["supported"] is ok
    if ok:
        assert row["quote_match"] == "normalized" and row["span"][0] == 0


def test_ask_uses_advertised_context_window_before_completion(
    ask_demo: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHATTY_CONTEXT_WINDOW", "auto")
    with respx.mock() as router:
        router.get("https://model.test/v1/models").respond(
            200, json={"data": [{"id": "test-model", "context_length": 32}]}
        )
        result = CliRunner().invoke(app, ["ask", '"Black Beauties"', *ask_demo])
        assert len(router.calls) == 1
    assert result.exit_code == 2, result.output
    assert json.loads(result.stderr)["error"]["code"] == "context_too_small"


@pytest.mark.parametrize(
    ("max_chars", "window", "oversized_title"),
    [(120, 8192, False), (12000, 1792, False), (12000, 1792, True)],
)
def test_ask_preserves_later_evidence_and_its_citation_under_either_limit(
    monkeypatch: pytest.MonkeyPatch, max_chars: int, window: int, oversized_title: bool
) -> None:
    import sqlite3
    from contextlib import closing

    from chatty.rag.litkit_provider import database_path

    cli = CliRunner()
    create = cli.invoke(app, ["corpus", "create", "logbook", "--json"])
    texts = [
        "Clockwork starts at dawn.",
        "Clockwork " + "w" * 78,
        "Clockwork " + "時" * 2500,
        "Clockwork stops at dusk.",
    ]
    with closing(sqlite3.connect(database_path(Path(json.loads(create.stdout)["path"])))) as db:
        db.executescript("""
            CREATE TABLE papers(id INTEGER PRIMARY KEY, title TEXT, doc_id TEXT);
            CREATE TABLE chunks(id INTEGER PRIMARY KEY, ord INTEGER, text TEXT, paper_id INTEGER);
            INSERT INTO papers VALUES(1,'Logbook','logbook');
        """)
        db.executemany(
            "INSERT INTO chunks VALUES(?, ?, ?, 1)", [(n + 1, n, t) for n, t in enumerate(texts)]
        )
        if oversized_title:
            db.execute("INSERT INTO papers VALUES(2, ?, 'appendix')", ("時" * window,))
            # The strongest keyword match has no room even for its title.
            db.execute("INSERT INTO chunks VALUES(5, 0, 'Clockwork Clockwork', 2)")
        db.commit()
    monkeypatch.setenv("OPENAI_BASE_URL", "https://model.test/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "unused-test-key")
    monkeypatch.setenv("CHATTY_MODEL", "test-model")
    monkeypatch.setenv("CHATTY_CONTEXT_WINDOW", str(window))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    flags = ["--corpus", "logbook", "--mode", "exact", "--max-chars", str(max_chars), "--json"]

    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        messages = payload["messages"]
        assert (
            sum(len(m["content"].encode()) + 4 for m in messages) + payload["max_tokens"] <= window
        )
        sources = json.loads(messages[-1]["content"])["sources"]
        assert sum(len(s["text"]) for s in sources) <= max_chars
        assert sources[0]["text"] == texts[0] and sources[-1]["text"] == texts[-1]
        claims = [
            {"statement": s["text"], "quote": s["text"], "handle": s["handle"]}
            for s in [sources[0], sources[-1]]
        ]
        return httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps({"claims": claims})}}]}
        )

    with respx.mock() as router:
        router.post("https://model.test/v1/chat/completions").mock(side_effect=respond)
        result = cli.invoke(app, ["ask", "Clockwork", *flags])
        assert result.exit_code == 0, (result.output, result.exception)
    second = json.loads(result.stdout)["citations"][1]["handle"]
    reopened = cli.invoke(
        app, ["context", second, "3", "--window", "0", "--corpus", "logbook", "--json"]
    )
    assert reopened.exit_code == 0, reopened.output
    assert json.loads(reopened.stdout)["chunks"][0]["text"] == texts[-1]


@pytest.mark.parametrize(
    ("field", "wrong", "supported"),
    [
        ("quote", "12%", True),
        ("table_row", "Copper", False),
        ("table_column", "Loss (%)", False),
        ("value", 18, False),
        ("unit", "ms", False),
        ("conditions", ["wind speed = 6 m/s"], True),
        ("conditions", ["wind speed = 8 m/s"], False),
        ("conditions", ["wind speed = 6 km/h"], False),
        ("conditions", ["ground speed = 6 m/s"], False),
        ("conditions", ["at a wind speed of 6 m/s", "after sunset"], False),
    ],
)
def test_ask_repairs_verbatim_measurements_without_changing_the_claim(
    ask_demo: list[str],
    field: str,
    wrong: object,
    supported: bool,
) -> None:
    import sqlite3
    from contextlib import closing

    from chatty.rag.litkit_provider import database_path

    cli = CliRunner()
    created = cli.invoke(app, ["corpus", "create", "meter", "--json"])
    table = field != "conditions"
    source = (
        "| Fixture | Output (%) | Loss (%) |\n| --- | --- | --- |\n| Steel | 12 | 18 |\n| Copper | 18 | 12 |"
        if table
        else "The meter reads 12 W at a wind speed of 6 m/s."
    )
    with closing(sqlite3.connect(database_path(Path(json.loads(created.stdout)["path"])))) as db:
        db.executescript("""
            CREATE TABLE papers(id INTEGER PRIMARY KEY, title TEXT, doc_id TEXT);
            CREATE TABLE chunks(id INTEGER PRIMARY KEY, ord INTEGER, text TEXT, paper_id INTEGER);
            INSERT INTO papers VALUES(1, 'Meter', 'meter');
        """)
        db.execute("INSERT INTO chunks VALUES (1, 0, ?, 1)", (source,))
        db.commit()
    args = ["meter" if arg == "demo" else arg for arg in ask_demo]
    correct = {
        "handle": "S1",
        "value": 12,
        "statement": "Steel output is 12%." if table else source,
    }
    if table:
        correct.update(quote="12", unit="%", table_row="Steel", table_column="Output (%)")
    else:
        correct.update(quote=source, unit="W", conditions=["at a wind speed of 6 m/s"])
    replies = [
        httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps({"claims": [claim]})}}]}
        )
        for claim in ({**correct, field: wrong}, correct)
    ]
    question = (
        "What is Steel output?" if table else "What does the meter read and at what wind speed?"
    )
    with respx.mock() as router:
        endpoint = router.post("https://model.test/v1/chat/completions").mock(side_effect=replies)
        result = cli.invoke(app, ["ask", question, *args])
    assert result.exit_code == (0 if supported else 7), result.output
    first, retry = [json.loads(call.request.content)["messages"] for call in endpoint.calls]
    instructions = first[0]["content"]
    assert "verbatim" in instructions and "conditions" in instructions
    assert "together" in instructions and "table_column" in instructions
    prompt = json.loads(retry[-1]["content"])
    assert prompt["sources"] == json.loads(first[-1]["content"])["sources"]
    assert correct["statement"] in prompt["correction"]
    assert ("table_column" if table else "verbatim") in prompt["correction"]
    report = json.loads(result.stdout)
    assert report["answer"] == f"{correct['statement']} [1]"
    (check,) = report["verification"]["claims"]
    (citation,) = report["citations"]
    assert check["supported"] is supported
    if supported:
        for key, value in correct.items():
            if key == "value":
                assert str(citation[key]) == str(value)
            elif key not in {"statement", "handle"}:
                assert citation[key] == value
        if table:
            assert check["measurement_unit_in_column"] and check["table_cell_match"]
        else:
            assert check["conditions"][0]["chunk_ords"] == [0]
    elif field == "conditions":
        assert isinstance(wrong, list)
        assert all(item in citation[field] for item in wrong)
    else:
        assert str(citation[field]) == str(wrong)


def test_ask_reports_conditions_supplied_by_model(ask_demo: list[str]) -> None:
    content = json.dumps(
        {
            "claims": [
                {
                    "statement": "Reported at the polar station.",
                    "handle": "S1",
                    "quote": "Black Beauties",
                    "conditions": ["polar station"],
                }
            ]
        }
    )
    with respx.mock() as router:
        router.post("https://model.test/v1/chat/completions").respond(
            200, json={"choices": [{"message": {"content": content}}]}
        )
        result = CliRunner().invoke(app, ["ask", '"Black Beauties"', *ask_demo])
    assert result.exit_code == 7, result.output
    report = json.loads(result.stdout)
    assert report["citations"][0]["conditions"] == ["polar station"]
    assert report["verification"]["claims"][0]["conditions"] == [
        {"condition": "polar station", "chunk_ords": []}
    ]


# About 0.75 tokens a character, so four characters a token undercounts it threefold.
MEASUREMENTS = "7.3 ± 0.2 mg/L; "


@pytest.mark.parametrize("offline", [True, False])
def test_ask_sizes_prompt_by_bytes_without_tiktoken_vocabulary(
    monkeypatch: pytest.MonkeyPatch, offline: bool
) -> None:
    """Whether or not offline mode is set, a vocabulary that can't load means a byte count."""
    import tiktoken

    from chatty.config import Config
    from chatty.rag import answer
    from chatty.rag.models import is_offline_mode

    unreachable = MagicMock(side_effect=ConnectionError("unreachable"))
    monkeypatch.setattr(tiktoken, "get_encoding", unreachable)
    if offline:
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert is_offline_mode() is offline
    window = 2048
    budget = window - answer._response_allowance(window)
    passage = MEASUREMENTS * 1000
    fitted, sources = answer._fit_messages(
        Config(),
        "Which concentration?",
        [{"handle": "S1", "title": "Assay", "text": passage}],
        window,
    )
    kept = sources[0]["text"]
    assert kept and passage.startswith(kept)
    size = sum(len(m.content.encode()) + 4 for m in fitted)
    # The longest passage prefix whose prompt fits at one token per byte.
    assert size <= budget < size + len(passage[len(kept)].encode())
    assert unreachable.call_count == (0 if offline else 1)


def test_ask_counts_special_token_text_as_ordinary_text() -> None:
    """A passage that contains <|endoftext|> is still sized with tiktoken."""
    from chatty.config import Config
    from chatty.core.tokenizer import encoding
    from chatty.rag import answer

    config = Config()
    enc = encoding(config.model)
    assert enc is not None
    window = 2048
    budget = window - answer._response_allowance(window)
    passage = "<|endoftext|> " + MEASUREMENTS * 1000
    fitted, sources = answer._fit_messages(
        config,
        "Which concentration?",
        [{"handle": "S1", "title": "Assay", "text": passage}],
        window,
    )
    assert sources[0]["text"].startswith("<|endoftext|> 7.3")
    # The endpoint receives the marker as text, so count it as text.
    assert sum(len(enc.encode_ordinary(m.content)) + 4 for m in fitted) <= budget
    # More than a byte count would have kept.
    assert sum(len(m.content.encode()) + 4 for m in fitted) > budget


@pytest.mark.parametrize("text", ["状态", "状态描述"])
def test_ask_can_fit_a_token_even_when_its_first_character_costs_more(text: str) -> None:
    from chatty.config import Config
    from chatty.core.compression import estimate_messages_tokens
    from chatty.rag.answer import _fit_messages

    config = Config(model="gpt-4")
    question = "What was the status?" + " Parameter m." * 50
    expected = {"handle": "S1", "title": "sample", "text": "状态"}
    messages, _ = _fit_messages(config, question, [expected], 8192)
    budget = estimate_messages_tokens(messages, config.model)
    window = 4 * budget // 3
    sources = [
        {**expected, "text": text},
        {"handle": "S2", "title": "Other title " * 500, "text": "no"},
    ]
    fitted, shown = _fit_messages(config, question, sources, window)
    assert shown == [expected]
    assert estimate_messages_tokens(fitted, config.model) <= budget


def test_ask_corrects_unknown_source_using_the_same_visible_passages(ask_demo: list[str]) -> None:
    prompts = []

    def respond(request: httpx.Request) -> httpx.Response:
        data = json.loads(request.content)
        prompt = json.loads(data["messages"][-1]["content"])
        prompts.append(prompt)
        allowed = [source["handle"] for source in prompt["sources"]]
        if len(prompts) == 2:
            schema = data["response_format"]["json_schema"]["schema"]
            assert (
                schema["properties"]["claims"]["items"]["properties"]["handle"]["enum"] == allowed
            )
        else:
            assert "response_format" not in data
        assert data["max_tokens"] == 1024
        content = json.dumps(
            {
                "claims": [
                    {
                        "statement": "A nickname.",
                        "handle": "S999" if len(prompts) == 1 else "S1",
                        "quote": "Black Beauties",
                    }
                ]
            }
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    with respx.mock() as router:
        router.post("https://model.test/v1/chat/completions").mock(side_effect=respond)
        result = CliRunner().invoke(app, ["ask", '"Black Beauties"', *ask_demo])
    assert result.exit_code == 0, result.output
    assert len(prompts) == 2 and prompts[0]["sources"] == prompts[1]["sources"]
    assert "source ID" in prompts[1]["correction"]
    assert json.loads(result.stdout)["citations"][0]["handle"].startswith("evidence:")


@pytest.mark.parametrize(
    "rejection",
    [
        httpx.Response(
            400,
            json={
                "error": {"message": "response_format json_schema is not supported on this model"}
            },
        ),
        httpx.Response(
            422,
            json={
                "detail": [
                    {
                        "loc": ["body", "response_format", "type"],
                        "type": "literal_error",
                        "msg": "Input should be 'json_object' or 'text'",
                        "input": "json_schema",
                    }
                ]
            },
        ),
    ],
)
def test_ask_handles_fenced_json_when_provider_rejects_structured_repair(
    ask_demo: list[str], rejection: httpx.Response
) -> None:
    content = '```json\n{"claims":[{"statement":"A nickname.","handle":"S1","quote":"Black Beauties"}]}\n```'
    with respx.mock() as router:
        endpoint = router.post("https://model.test/v1/chat/completions").mock(
            side_effect=[
                httpx.Response(200, json={"choices": [{"message": {"content": "malformed"}}]}),
                rejection,
                httpx.Response(200, json={"choices": [{"message": {"content": content}}]}),
            ]
        )
        result = CliRunner().invoke(app, ["ask", '"Black Beauties"', *ask_demo])
    assert result.exit_code == 0, result.output
    assert ["response_format" in json.loads(call.request.content) for call in endpoint.calls] == [
        False,
        True,
        False,
    ]
    assert json.loads(result.stdout)["ok"]


@pytest.mark.parametrize(
    ("content", "prompt_tokens", "recover", "calls"),
    [("", 5500, True, 2), ("  ", None, False, 2), (None, 6144, False, 1)],
)
def test_ask_empty_length_limited_completion(
    ask_demo: list[str],
    monkeypatch: pytest.MonkeyPatch,
    content: str | None,
    prompt_tokens: int | None,
    recover: bool,
    calls: int,
) -> None:
    monkeypatch.setenv("CHATTY_CONTEXT_WINDOW", "8192")
    body: dict[str, object] = {
        "choices": [
            {
                "finish_reason": "length",
                "message": {"content": content, "reasoning": "private scratch"},
            }
        ]
    }
    if prompt_tokens is not None:
        body["usage"] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": 2048,
            "completion_tokens_details": {"reasoning_tokens": 2045},
        }
    success = '{"claims":[{"handle":"S1","quote":"Black Beauties","statement":"A nickname."}]}'
    with respx.mock() as router:
        endpoint = router.post("https://model.test/v1/chat/completions").mock(
            side_effect=[
                httpx.Response(200, json=body),
                httpx.Response(
                    200, json={"choices": [{"message": {"content": success}}]} if recover else body
                ),
            ]
        )
        result = CliRunner().invoke(app, ["ask", '"Black Beauties"', *ask_demo])
    assert endpoint.call_count == calls
    first, *retry = [json.loads(call.request.content) for call in endpoint.calls]
    assert first.pop("max_tokens") == 2048
    assert "reasoning_effort" not in first
    assert "private scratch" not in result.output
    if retry:
        assert 2048 < retry[0].pop("max_tokens") <= min(4096, 8192 - (prompt_tokens or 0))
        assert retry[0] == first
    if recover:
        assert result.exit_code == 0 and json.loads(result.stdout)["ok"]
    else:
        assert result.exit_code == 1
        error = json.loads(result.stderr)["error"]
        assert error["code"] == "invalid_model_response"
        assert "token limit" in error["message"] and "--max-chars" in error["message"]


def test_ask_negotiates_token_limit_without_dropping_it(ask_demo: list[str]) -> None:
    with respx.mock() as router:
        endpoint = router.post("https://model.test/v1/chat/completions").mock(
            side_effect=[
                httpx.Response(
                    400,
                    json={
                        "error": {
                            "param": "max_tokens",
                            "code": "unsupported_parameter",
                            "message": "Use max_completion_tokens instead",
                        }
                    },
                ),
                httpx.Response(200, json={"choices": [{"message": {"content": '{"claims":[]}'}}]}),
            ]
        )
        result = CliRunner().invoke(app, ["ask", '"Black Beauties"', *ask_demo])
    assert result.exit_code == 7
    first, second = [json.loads(call.request.content) for call in endpoint.calls]
    assert first.pop("max_tokens") == second.pop("max_completion_tokens") == 1024
    assert first == second


@pytest.mark.parametrize(
    "choice",
    [
        {"message": {"content": None, "refusal": "Unable to comply."}},
        {"message": {"content": None}, "finish_reason": "content_filter"},
    ],
)
def test_ask_refusal_exits_without_retry(ask_demo: list[str], choice: dict[str, object]) -> None:
    with respx.mock() as router:
        endpoint = router.post("https://model.test/v1/chat/completions").respond(
            200, json={"choices": [choice]}
        )
        result = CliRunner().invoke(app, ["ask", '"Black Beauties"', *ask_demo])
    assert result.exit_code == 1 and endpoint.call_count == 1
    assert json.loads(result.stderr)["error"]["code"] == "endpoint_error"


def test_ask_reserves_correction_space_when_passages_fill_the_window(
    ask_demo: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from chatty.rag import answer

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(
        answer,
        "retrieve_passages",
        lambda *_args, **_kwargs: {
            "results": [
                {
                    "evidence_handle": "unused",
                    "paper_title": "Long passage",
                    "text": "evidence " * 2000,
                    "text_truncated": False,
                }
            ]
        },
    )
    first = '{"claims":[{"statement":"An attempted finding","handle":"S999","quote":"unseen"}]}'
    with respx.mock() as router:
        endpoint = router.post("https://model.test/v1/chat/completions").mock(
            side_effect=[
                httpx.Response(200, json={"choices": [{"message": {"content": first}}]}),
                httpx.Response(200, json={"choices": [{"message": {"content": '{"claims":[]}'}}]}),
            ]
        )
        result = CliRunner().invoke(app, ["ask", "question", *ask_demo])
    assert result.exit_code == 7, result.output
    prompts = [
        json.loads(json.loads(call.request.content)["messages"][-1]["content"])
        for call in endpoint.calls
    ]
    assert len(prompts) == 2
    assert prompts[0]["sources"] == prompts[1]["sources"]
    assert "S999" in prompts[1]["correction"] and "An attempted finding" in prompts[1]["correction"]


def test_ask_does_not_treat_an_unrelated_provider_error_as_unsupported_format(
    ask_demo: list[str],
) -> None:
    with respx.mock() as router:
        endpoint = router.post("https://model.test/v1/chat/completions").respond(
            400, json={"error": {"message": "model not allowed"}}
        )
        result = CliRunner().invoke(app, ["ask", '"Black Beauties"', *ask_demo])
    assert endpoint.call_count == 1 and result.exit_code == 1
    assert json.loads(result.stderr)["error"]["code"] == "endpoint_error"


@pytest.mark.parametrize("message", [None, []])
def test_ask_malformed_provider_message_reports_json(ask_demo: list[str], message: object) -> None:
    with respx.mock() as router:
        endpoint = router.post("https://model.test/v1/chat/completions").respond(
            200, json={"choices": [{"message": message}]}
        )
        result = CliRunner().invoke(app, ["ask", '"Black Beauties"', *ask_demo])
    assert result.exit_code == 1 and endpoint.call_count == 1
    assert json.loads(result.stderr)["error"]["code"] == "invalid_model_response"
