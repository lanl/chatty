"""Tests for OpenAI-compatible async client."""

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from typing import cast
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import respx
from pydantic import SecretStr

from chatty.client.openai_client import (
    APIError,
    AssistantMessage,
    AuthenticationError,
    ChatStream,
    Message,
    OpenAIClient,
    RateLimitError,
)
from chatty.config import Config


@pytest.fixture
def mock_config() -> Config:
    """Create a mock config for testing."""
    return Config(
        base_url="https://api.test.com/v1",
        api_key=SecretStr("test-key"),
        model="gpt-4",
        temperature=0.7,
        timeout_s=30,
    )


@pytest.fixture
def client(mock_config: Config) -> OpenAIClient:
    """Create a client instance for testing."""
    return OpenAIClient(mock_config)


@pytest.fixture
def sample_messages() -> list[Message]:
    """Sample messages for testing."""
    return [
        Message(role="system", content="You are helpful."),
        Message(role="user", content="Hello!"),
    ]


class TestMessage:
    """Tests for Message dataclass."""

    def test_message_creation(self) -> None:
        """Test creating a message."""
        msg = Message(role="user", content="Hello")
        assert msg.role == "user"
        assert msg.content == "Hello"

    def test_assistant_message_creation(self) -> None:
        """Test creating an assistant message."""
        msg = AssistantMessage(content="Hi there!", usage={"total_tokens": 10})
        assert msg.content == "Hi there!"
        assert msg.usage == {"total_tokens": 10}

    def test_assistant_message_no_usage(self) -> None:
        """Test assistant message without usage."""
        msg = AssistantMessage(content="Response")
        assert msg.usage is None


class TestOpenAIClientNonStreaming:
    """Tests for non-streaming chat completion."""

    @respx.mock
    @pytest.mark.asyncio
    async def test_chat_non_streaming_success(
        self, client: OpenAIClient, sample_messages: list[Message]
    ) -> None:
        """Test successful non-streaming chat."""
        respx.post("https://api.test.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "Hello back!"}}],
                    "usage": {"total_tokens": 15},
                },
            )
        )

        result = await client.chat(sample_messages, stream=False)

        assert isinstance(result, AssistantMessage)
        assert result.content == "Hello back!"
        assert result.usage == {"total_tokens": 15}
        assert result.finish_reason is None

        await client.close()

    @respx.mock
    async def test_complete_preserves_length_finish_reason(
        self, client: OpenAIClient, sample_messages: list[Message]
    ) -> None:
        usage = {"completion_tokens": 2048, "completion_tokens_details": {"reasoning_tokens": 2045}}
        respx.post("https://api.test.com/v1/chat/completions").respond(
            200,
            json={
                "choices": [
                    {"message": {"content": "", "reasoning": "private"}, "finish_reason": "length"}
                ],
                "usage": usage,
            },
        )
        result = await client.complete(sample_messages)
        await client.close()
        assert result.finish_reason == "length" and result.content == ""
        assert result.usage == usage and "private" not in repr(result)

    @pytest.mark.parametrize("effort", [None, "none"])
    @respx.mock
    @pytest.mark.asyncio
    async def test_chat_request_format(
        self, client: OpenAIClient, sample_messages: list[Message], effort: str | None
    ) -> None:
        """Test that request is formatted correctly."""
        client.config.reasoning_effort = effort
        route = respx.post("https://api.test.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={"choices": [{"message": {"content": "OK"}}]},
            )
        )

        await client.chat(sample_messages, stream=False)

        assert route.called
        request = route.calls.last.request
        body = json.loads(request.content)

        if effort is None:
            assert "reasoning_effort" not in body
        else:
            assert body["reasoning_effort"] == effort
        assert body["model"] == "gpt-4"
        assert body["temperature"] == 0.7
        assert body["stream"] is False
        assert len(body["messages"]) == 2
        assert body["messages"][0]["role"] == "system"
        assert body["messages"][1]["role"] == "user"

        await client.close()

    @respx.mock
    @pytest.mark.asyncio
    async def test_chat_authentication_header(
        self, client: OpenAIClient, sample_messages: list[Message]
    ) -> None:
        """Test that auth header is set correctly."""
        route = respx.post("https://api.test.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={"choices": [{"message": {"content": "OK"}}]},
            )
        )

        await client.chat(sample_messages, stream=False)

        request = route.calls.last.request
        assert request.headers["Authorization"] == "Bearer test-key"

        await client.close()


class TestOpenAIClientStreaming:
    """Tests for streaming chat completion."""

    @respx.mock
    @pytest.mark.asyncio
    async def test_chat_streaming_success(
        self, client: OpenAIClient, sample_messages: list[Message]
    ) -> None:
        """Test successful streaming chat."""
        sse_data = (
            b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":" world"}}]}\n\n'
            b"data: [DONE]\n\n"
        )

        respx.post("https://api.test.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                content=sse_data,
                headers={"content-type": "text/event-stream"},
            )
        )

        result = await client.chat(sample_messages, stream=True)
        stream = cast(AsyncIterator[str], result)
        tokens = [token async for token in stream]

        assert tokens == ["Hello", " world"]

        await client.close()

    @respx.mock
    @pytest.mark.asyncio
    async def test_chat_streaming_empty_deltas(
        self, client: OpenAIClient, sample_messages: list[Message]
    ) -> None:
        """Test streaming handles empty deltas."""
        sse_data = (
            b'data: {"choices":[{"delta":{}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'
            b"data: [DONE]\n\n"
        )

        respx.post("https://api.test.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                content=sse_data,
                headers={"content-type": "text/event-stream"},
            )
        )

        result = await client.chat(sample_messages, stream=True)
        stream = cast(AsyncIterator[str], result)
        tokens = [token async for token in stream]

        assert tokens == ["Hi"]

        await client.close()

    @respx.mock
    @pytest.mark.asyncio
    async def test_chat_streaming_malformed_json(
        self, client: OpenAIClient, sample_messages: list[Message]
    ) -> None:
        """Test streaming skips malformed JSON."""
        sse_data = (
            b'data: not-json\n\ndata: {"choices":[{"delta":{"content":"OK"}}]}\n\ndata: [DONE]\n\n'
        )

        respx.post("https://api.test.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                content=sse_data,
                headers={"content-type": "text/event-stream"},
            )
        )

        result = await client.chat(sample_messages, stream=True)
        stream = cast(AsyncIterator[str], result)
        tokens = [token async for token in stream]

        assert tokens == ["OK"]

        await client.close()

    @respx.mock
    @pytest.mark.asyncio
    async def test_chat_streaming_reports_usage(
        self, client: OpenAIClient, sample_messages: list[Message]
    ) -> None:
        """A streamed reply asks for usage and keeps the final chunk's report."""
        usage = {"prompt_tokens": 20, "completion_tokens": 2, "total_tokens": 22}
        sse_data = (
            b'data: {"choices":[{"delta":{"content":"Hello"}}],"usage":null}\n\n'
            b'data: {"choices":[{"delta":{"content":" world"}}],"usage":null}\n\n'
            + f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n".encode()
            + b"data: [DONE]\n\n"
        )
        route = respx.post("https://api.test.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                200, content=sse_data, headers={"content-type": "text/event-stream"}
            )
        )

        stream = cast(ChatStream, await client.chat(sample_messages, stream=True))
        assert stream.usage is None
        assert [token async for token in stream] == ["Hello", " world"]
        assert stream.usage == usage
        payload = json.loads(route.calls.last.request.content)
        assert payload["stream_options"] == {"include_usage": True}

        await client.close()

    @pytest.mark.parametrize(
        ("status", "body"),
        [
            (400, {"error": {"message": "Unrecognized request argument supplied: stream_options"}}),
            (400, {"message": "Invalid request body"}),
            (
                422,
                {
                    "detail": [
                        {
                            "type": "extra_forbidden",
                            "loc": ["body", "stream_options"],
                            "msg": "Extra inputs are not permitted",
                        }
                    ]
                },
            ),
        ],
        ids=["unrecognized", "unnamed", "extra-forbidden"],
    )
    @respx.mock
    @pytest.mark.asyncio
    async def test_chat_streaming_without_usage_when_endpoint_rejects_it(
        self,
        client: OpenAIClient,
        sample_messages: list[Message],
        status: int,
        body: dict[str, object],
    ) -> None:
        """An endpoint that rejects stream_options streams without it from then on."""

        def respond(request: httpx.Request) -> httpx.Response:
            if "stream_options" in json.loads(request.content):
                return httpx.Response(status, json=body)
            return httpx.Response(
                200,
                content=b'data: {"choices":[{"delta":{"content":"OK"}}]}\n\ndata: [DONE]\n\n',
                headers={"content-type": "text/event-stream"},
            )

        route = respx.post("https://api.test.com/v1/chat/completions").mock(side_effect=respond)

        for _ in range(2):
            stream = cast(ChatStream, await client.chat(sample_messages, stream=True))
            assert [token async for token in stream] == ["OK"]
            assert stream.usage is None
        sent = [json.loads(call.request.content) for call in route.calls]
        assert ["stream_options" in payload for payload in sent] == [True, False, False]

        await client.close()

    @respx.mock
    @pytest.mark.asyncio
    async def test_chat_streaming_other_bad_request_keeps_asking_for_usage(
        self, client: OpenAIClient, sample_messages: list[Message]
    ) -> None:
        """A request that fails without stream_options too reports the error and keeps it."""
        route = respx.post("https://api.test.com/v1/chat/completions").mock(
            return_value=httpx.Response(
                400, json={"error": {"message": "This model's maximum context length is 8192"}}
            )
        )

        for _ in range(2):
            stream = await client.chat(sample_messages, stream=True)
            with pytest.raises(APIError, match="maximum context length"):
                async for _token in cast(ChatStream, stream):
                    pass
        sent = [json.loads(call.request.content) for call in route.calls]
        assert ["stream_options" in payload for payload in sent] == [True, False, True, False]

        await client.close()


class TestOpenAIClientRetry:
    """Tests for retry logic."""

    @respx.mock
    @pytest.mark.asyncio
    async def test_retry_on_429(self, client: OpenAIClient, sample_messages: list[Message]) -> None:
        """Test client retries on rate limit."""
        call_count = 0

        def rate_limit_then_succeed(_request: httpx.Request) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                return httpx.Response(429, headers={"Retry-After": "0.01"})
            return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})

        respx.post("https://api.test.com/v1/chat/completions").mock(
            side_effect=rate_limit_then_succeed
        )

        result = await client.chat(sample_messages, stream=False)

        assert isinstance(result, AssistantMessage)
        assert result.content == "OK"
        assert call_count == 2

        await client.close()

    @respx.mock
    @pytest.mark.asyncio
    async def test_retry_on_500(self, client: OpenAIClient, sample_messages: list[Message]) -> None:
        """Test client retries on server error."""
        call_count = 0

        def server_error_then_succeed(_request: httpx.Request) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                return httpx.Response(500, text="Internal Server Error")
            return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})

        respx.post("https://api.test.com/v1/chat/completions").mock(
            side_effect=server_error_then_succeed
        )

        # Patch sleep to speed up test
        with patch("chatty.client.openai_client.asyncio.sleep", new=AsyncMock()):
            result = await client.chat(sample_messages, stream=False)

        assert isinstance(result, AssistantMessage)
        assert call_count == 2

        await client.close()

    @respx.mock
    @pytest.mark.asyncio
    async def test_rate_limit_exhausted(
        self, client: OpenAIClient, sample_messages: list[Message]
    ) -> None:
        """Test RateLimitError after retries exhausted."""
        respx.post("https://api.test.com/v1/chat/completions").mock(
            return_value=httpx.Response(429, headers={"Retry-After": "0.01"})
        )

        with (
            patch("chatty.client.openai_client.asyncio.sleep", new=AsyncMock()),
            pytest.raises(RateLimitError) as exc_info,
        ):
            await client.chat(sample_messages, stream=False)

        assert "Rate limited after 3 attempts" in str(exc_info.value)

        await client.close()

    @respx.mock
    @pytest.mark.parametrize(
        "header, expected",
        [
            ("0", 0),
            ("0.25", 0.25),
            ("60", 60),
            ("nan", 1),
            ("inf", 1),
            ("-inf", 1),
            ("-3", 1),
            ("invalid date", 1),
            ("Sat, 25 Jan 2020 12:00:00 GMT", 0),
        ],
    )
    async def test_retry_delay(self, client: OpenAIClient, header: str, expected: float) -> None:
        route = respx.get("https://api.test.com/v1/models").mock(
            side_effect=[
                httpx.Response(429, headers={"Retry-After": header}),
                httpx.Response(200, json={"data": []}),
            ]
        )
        with patch("chatty.client.openai_client.asyncio.sleep", new_callable=AsyncMock) as sleep:
            assert await client.models() == []
        sleep.assert_awaited_once_with(expected)
        assert route.call_count == 2
        await client.close()

    @respx.mock
    @pytest.mark.parametrize("status, error", [(429, RateLimitError), (503, APIError)])
    @pytest.mark.parametrize("as_date", [False, True])
    async def test_long_retry_after_fails_without_sleeping(
        self, client: OpenAIClient, status: int, error: type[Exception], as_date: bool
    ) -> None:
        header = format_datetime(datetime.now(UTC) + timedelta(hours=1)) if as_date else "3600"
        route = respx.get("https://api.test.com/v1/models").respond(
            status, headers={"Retry-After": header}
        )
        with (
            patch("chatty.client.openai_client.asyncio.sleep", new_callable=AsyncMock) as sleep,
            pytest.raises(error, match=r"Try again in 3[56]\d{2} seconds"),
        ):
            await client.models()
        sleep.assert_not_awaited()
        assert route.call_count == 1
        await client.close()

    @respx.mock
    async def test_valid_integer_delay_beyond_float_range(self, client: OpenAIClient) -> None:
        route = respx.get("https://api.test.com/v1/models").respond(
            429, headers={"Retry-After": "9" * 309}
        )
        with (
            patch("chatty.client.openai_client.asyncio.sleep", new_callable=AsyncMock) as sleep,
            pytest.raises(RateLimitError, match="retry delay is too long"),
        ):
            await client.models()
        sleep.assert_not_awaited()
        assert route.call_count == 1
        await client.close()


class TestOpenAIClientErrors:
    """Tests for error handling."""

    @respx.mock
    @pytest.mark.asyncio
    async def test_authentication_error_401(
        self, client: OpenAIClient, sample_messages: list[Message]
    ) -> None:
        """Test 401 raises AuthenticationError."""
        respx.post("https://api.test.com/v1/chat/completions").mock(
            return_value=httpx.Response(401, json={"error": {"message": "Invalid key"}})
        )

        with pytest.raises(AuthenticationError) as exc_info:
            await client.chat(sample_messages, stream=False)

        assert "Invalid API key" in str(exc_info.value)

        await client.close()

    @respx.mock
    @pytest.mark.asyncio
    async def test_authentication_error_403(
        self, client: OpenAIClient, sample_messages: list[Message]
    ) -> None:
        """Test 403 raises AuthenticationError."""
        respx.post("https://api.test.com/v1/chat/completions").mock(
            return_value=httpx.Response(403, json={"error": {"message": "Forbidden"}})
        )

        with pytest.raises(AuthenticationError) as exc_info:
            await client.chat(sample_messages, stream=False)

        assert "does not have access" in str(exc_info.value)

        await client.close()

    @respx.mock
    @pytest.mark.asyncio
    async def test_api_error_404(
        self, client: OpenAIClient, sample_messages: list[Message]
    ) -> None:
        """Test 404 raises APIError."""
        respx.post("https://api.test.com/v1/chat/completions").mock(
            return_value=httpx.Response(404)
        )

        with pytest.raises(APIError) as exc_info:
            await client.chat(sample_messages, stream=False)

        assert "Endpoint not found" in str(exc_info.value)

        await client.close()

    @respx.mock
    @pytest.mark.asyncio
    async def test_streaming_auth_error(
        self, client: OpenAIClient, sample_messages: list[Message]
    ) -> None:
        """Test streaming handles auth errors."""
        respx.post("https://api.test.com/v1/chat/completions").mock(
            return_value=httpx.Response(401, json={"error": {"message": "Bad key"}})
        )

        result = await client.chat(sample_messages, stream=True)
        stream = cast(AsyncIterator[str], result)

        with pytest.raises(AuthenticationError):
            async for _ in stream:
                pass

        await client.close()


@pytest.mark.parametrize("stream", [True, False])
async def test_generation_can_wait_for_the_endpoint_or_be_cancelled(
    client: OpenAIClient, sample_messages: list[Message], stream: bool
) -> None:
    client.config.timeout_s = None
    received = asyncio.Event()
    release = asyncio.Event()

    async def delayed(request: httpx.Request) -> httpx.Response:
        limits = request.extensions["timeout"]
        assert limits["read"] is None
        assert all(limits[key] == 60 for key in ("connect", "write", "pool"))
        received.set()
        await release.wait()
        if stream:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                text='data: {"choices":[{"delta":{"content":"Done"}}]}\n\ndata: [DONE]\n\n',
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": "Done"}}]})

    async def consume() -> str | None:
        result = await client.chat(sample_messages, stream=stream)
        if isinstance(result, AssistantMessage):
            return result.content
        return "".join([token async for token in result])

    with respx.mock() as router:
        router.post("https://api.test.com/v1/chat/completions").mock(side_effect=delayed)
        for cancel in [True, False]:
            received.clear()
            task = asyncio.create_task(consume())
            await asyncio.wait_for(received.wait(), 5)
            assert not task.done()
            if cancel:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                release.set()
                assert await task == "Done"
    await client.close()


class TestOpenAIClientModels:
    """Tests for models endpoint."""

    @respx.mock
    @pytest.mark.parametrize(
        ("fields", "expected"),
        [
            ({"max_model_len": 32768}, 32768),
            ({"context_length": None, "context_window": "8192"}, 8192),
            ({"max_context_length": 4096}, 4096),
            ({"context_length": 32768.0}, 32768),
            ({"context_window": -1}, None),
            ({"context_length": True}, None),
            ({"context_length": 1.5}, None),
            ({"max_tokens": 2048}, None),
        ],
    )
    async def test_model_context_length(
        self,
        client: OpenAIClient,
        fields: dict[str, object],
        expected: int | None,
    ) -> None:
        respx.get("https://api.test.com/v1/models").respond(
            json={
                "data": [
                    {"id": "other", "context_length": 99999},
                    {"id": "unfamiliar", **fields},
                ]
            }
        )
        assert await client.get_model_context_length("unfamiliar") == expected
        await client.close()

    @respx.mock
    async def test_context_lookup_bounds_retry_after(self, client: OpenAIClient) -> None:
        client.config.timeout_s = 1
        respx.get("https://api.test.com/v1/models").respond(429, headers={"Retry-After": "60"})
        with pytest.raises(APIError, match="lookup timed out"):
            await client.get_model_context_length("unfamiliar")
        await client.close()

    @pytest.mark.parametrize("context", [True, False])
    @respx.mock
    async def test_metadata_deadline_with_unlimited_generation(
        self, client: OpenAIClient, monkeypatch: pytest.MonkeyPatch, context: bool
    ) -> None:
        client.config.timeout_s = None
        monkeypatch.setattr("chatty.client.openai_client.DEFAULT_NETWORK_TIMEOUT", 0.05)
        respx.get("https://api.test.com/v1/models").respond(429, headers={"Retry-After": "60"})
        with pytest.raises(APIError, match="metadata lookup timed out"):
            if context:
                await client.get_model_context_length("local")
            else:
                await client.models()
        await client.close()

    @respx.mock
    @pytest.mark.asyncio
    async def test_list_models(self, client: OpenAIClient) -> None:
        """Test listing available models."""
        respx.get("https://api.test.com/v1/models").mock(
            return_value=httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "gpt-4"},
                        {"id": "gpt-3.5-turbo"},
                    ]
                },
            )
        )

        models = await client.models()

        assert models == ["gpt-4", "gpt-3.5-turbo"]

        await client.close()

    @respx.mock
    @pytest.mark.asyncio
    async def test_list_models_empty(self, client: OpenAIClient) -> None:
        """Test listing models when none available."""
        respx.get("https://api.test.com/v1/models").mock(
            return_value=httpx.Response(200, json={"data": []})
        )

        models = await client.models()

        assert models == []

        await client.close()
