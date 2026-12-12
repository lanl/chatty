"""Chat RAG's token budget: streamed token counts and the notice when no passage fits."""

import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import httpx
import pytest
import respx
from pydantic import SecretStr
from textual.widgets import Static

from chatty.client.openai_client import Message
from chatty.config import Config, ConfigWithSources
from chatty.rag.litkit_provider import LitkitProvider, RetrievedChunk
from chatty.ui.app import ChatApp
from chatty.ui.widgets import ChatInput, ChatLog, CitationsWidget

COMPLETIONS = "https://test.invalid/v1/chat/completions"


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ConfigWithSources:
    monkeypatch.setattr(LitkitProvider, "_check_litkit_installed", lambda _self: None)
    monkeypatch.setattr(LitkitProvider, "_validate_workspace", lambda _self: None)
    found = ([RetrievedChunk(1, "Binding saturated above 1 µM.", "Paper")], [42])
    monkeypatch.setattr(LitkitProvider, "_retrieve_chunks", Mock(return_value=found))
    return ConfigWithSources(
        Config(
            base_url="https://test.invalid/v1",
            api_key=SecretStr("test-key"),
            rag_provider="litkit",
            rag_rewrite_enabled=False,
            session_path=str(tmp_path),
            context_window=32000,
            stream=True,
        )
    )


def streamed(text: str, usage: dict[str, int]) -> httpx.Response:
    """An SSE reply whose last chunk reports usage, as include_usage asks."""
    chunks: list[dict[str, Any]] = [
        {"choices": [{"delta": {"content": text}}], "usage": None},
        {"choices": [], "usage": usage},
    ]
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
    return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})


async def submit(app: ChatApp, question: str) -> None:
    app.query_one(ChatInput).text = question
    app.action_submit()
    await app.workers.wait_for_complete()


@respx.mock
async def test_streamed_reply_records_endpoint_token_count(settings: ConfigWithSources) -> None:
    usage = {"prompt_tokens": 1200, "completion_tokens": 34, "total_tokens": 1234}
    route = respx.post(COMPLETIONS).mock(return_value=streamed("Saturated [1.1].", usage))
    app = ChatApp(config_with_sources=settings)
    async with app.run_test() as pilot:
        await submit(app, "Where did binding saturate?")
        await pilot.pause()
        assert app.conversation is not None
        assert app.conversation.server_reported_tokens == 1234
        assert app.conversation.get_token_display() == "1,234 / 32,000 tokens"

    payload = json.loads(route.calls.last.request.content)
    assert payload["stream"] is True
    assert payload["stream_options"] == {"include_usage": True}


@respx.mock
async def test_notice_when_no_passage_fits(settings: ConfigWithSources) -> None:
    usage = {"prompt_tokens": 40, "completion_tokens": 5, "total_tokens": 45}
    route = respx.post(COMPLETIONS).mock(side_effect=lambda _r: streamed("An answer.", usage))
    # The reply's 2,000-token reserve leaves no room for a passage.
    settings.config.context_window = 2000
    app = ChatApp(config_with_sources=settings)
    async with app.run_test() as pilot:
        await submit(app, "Where did binding saturate?")
        await pilot.pause()
        log = app.query_one(ChatLog)
        notice = log.query_one(CitationsWidget).query_one(".citations-notice", Static)
        assert "none fit" in str(notice.content)
        assert "Ctrl+J" in str(notice.content)
        assert "Ctrl+N" in str(notice.content)
        prompt = json.loads(route.calls.last.request.content)["messages"][-1]["content"]
        assert prompt == "Where did binding saturate?"

        # With room again, a regenerated reply cites the passage in place of the notice.
        assert app.conversation is not None
        app.conversation.set_context_window(32000)
        await pilot.press("ctrl+r")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert len(log.query(CitationsWidget)) == 1
        sources = log.query_one(CitationsWidget)
        assert not sources.query(".citations-notice")
        assert len(sources.query(".citation")) == 1


@respx.mock
async def test_regenerate_keeps_the_endpoint_count_offline(
    settings: ConfigWithSources, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The replaced reply's count bounds the shorter history, so passages still fit."""
    monkeypatch.setattr("chatty.rag.litkit_provider.encoding", lambda _model: None)
    usage = {"prompt_tokens": 2900, "completion_tokens": 100, "total_tokens": 3000}
    route = respx.post(COMPLETIONS).mock(side_effect=lambda _r: streamed("Saturated.", usage))
    settings.config.context_window = 8192
    app = ChatApp(config_with_sources=settings)
    async with app.run_test() as pilot:
        await submit(app, "Where did binding saturate?")
        assert app.conversation is not None
        assert app.conversation.server_reported_tokens == 3000
        # An earlier exchange that the endpoint's count covers but its bytes overflow
        methods = "The assay titrated the ligand against the purified receptor. " * 120
        app.conversation.messages[1:1] = [
            Message("user", "Summarize the methods."),
            Message("assistant", methods),
        ]
        assert len(methods.encode()) > 8192 - 2000

        await pilot.press("ctrl+r")
        await app.workers.wait_for_complete()
        await pilot.pause()

        prompt = json.loads(route.calls.last.request.content)["messages"][-1]["content"]
        assert "Binding saturated above 1 µM." in prompt
        assert not app.query_one(ChatLog).query(".citations-notice")
