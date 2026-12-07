import json

import httpx
import pytest
import respx
from typer.testing import CliRunner

from chatty.cli import app


@pytest.fixture
def ask_demo(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://model.test/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "unused-test-key")
    monkeypatch.setenv("CHATTY_MODEL", "test-model")
    created = CliRunner().invoke(app, ["corpus", "create", "demo", "--example", "--json"])
    assert created.exit_code == 0, created.output
    return ["--corpus", "demo", "--mode", "exact", "--json"]


@pytest.mark.parametrize(("quote", "exit_code"), [("Black Beauties", 0), ("invented quotation", 7)])
def test_ask_runs_one_configured_turn_and_checks_its_evidence(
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
    assert endpoint.call_count == 1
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
    ("reply", "exit_code"),
    [
        ("ordinary prose", 1),
        ('{"claims":[]}', 7),
        ('{"claims":[{"statement":"A claim","handle":"S999","quote":"Black Beauties"}]}', 1),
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
