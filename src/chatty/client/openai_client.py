"""Async HTTP client for OpenAI-compatible APIs.

This module provides an async client for chat completions using any
OpenAI-compatible API endpoint (OpenAI, Azure OpenAI, vLLM, Ollama, etc.).

Features
--------
- Async HTTP requests via httpx
- SSE streaming with proper cancellation
- Exponential backoff retry on transient failures
- Actionable error messages for all failure modes

Retry Strategy
--------------
Requests are retried with exponential backoff for transient failures:

    Attempt 1: immediate
    Attempt 2: wait 1s (or Retry-After header)
    Attempt 3: wait 2s (or Retry-After header)

A server-requested delay above 60 seconds is reported to the caller immediately.

Retryable conditions:
    - HTTP 429 (Too Many Requests)
    - HTTP 500, 502, 503, 504 (Server Errors)
    - Connection errors (network unreachable, etc.)
    - Timeout errors

Non-retryable conditions (fail immediately):
    - HTTP 401/403 (Authentication errors)
    - HTTP 404 (Endpoint not found)
    - HTTP 400 (Bad request / validation errors)

Error Hierarchy
---------------
All errors inherit from ChattyClientError for easy catching:

    ChattyClientError (base)
    ├── AuthenticationError  # 401, 403
    ├── RateLimitError       # 429 after retries exhausted
    └── APIError             # All other API errors

Each error includes an actionable message suggesting what to fix.

Usage Examples
--------------
Basic non-streaming chat:

    >>> from chatty.client.openai_client import OpenAIClient, Message
    >>> from chatty.config import load_config
    >>>
    >>> config = load_config().config
    >>> client = OpenAIClient(config)
    >>>
    >>> messages = [
    ...     Message(role="system", content="You are helpful."),
    ...     Message(role="user", content="Hello!"),
    ... ]
    >>> response = await client.chat(messages, stream=False)
    >>> print(response.content)
    "Hello! How can I help you today?"

Streaming chat with token-by-token display:

    >>> stream = await client.chat(messages, stream=True)
    >>> async for token in stream:
    ...     print(token, end="", flush=True)
    >>> stream.usage  # The endpoint's token counts, if it reported them
    {"prompt_tokens": 20, "completion_tokens": 9, "total_tokens": 29}

Cancellation during streaming (e.g., user presses Esc):

    >>> import asyncio
    >>> stream = await client.chat(messages, stream=True)
    >>> task = asyncio.create_task(consume_stream(stream))
    >>> # Later, when user cancels:
    >>> task.cancel()  # Stream cleans up automatically

Error handling:

    >>> from chatty.client.openai_client import (
    ...     ChattyClientError, AuthenticationError, RateLimitError
    ... )
    >>> try:
    ...     response = await client.chat(messages, stream=False)
    ... except AuthenticationError:
    ...     print("Check your API key")
    ... except RateLimitError:
    ...     print("Too many requests, try again later")
    ... except ChattyClientError as e:
    ...     print(f"Client error: {e}")

Always close the client when done:

    >>> await client.close()

Configuration
-------------
The client reads settings from Config, including:
    - base_url: API endpoint (e.g., "https://api.openai.com/v1")
    - api_key or api_key_file: Authentication
    - model: Model name to use
    - temperature: Sampling temperature
    - timeout_s: Optional inference timeout in seconds
    - ca_bundle, verify_tls: TLS settings
    - http_proxy: Proxy configuration
"""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from email.utils import parsedate_to_datetime
from typing import TYPE_CHECKING, Any

import httpx
import httpx_sse

from chatty.client.http import build_async_client

if TYPE_CHECKING:
    from chatty.config import Config


# Retry configuration
MAX_RETRIES = 2
RETRY_STATUS_CODES = {429, 500, 502, 503, 504}
BASE_BACKOFF_SECONDS = 1.0
MAX_RETRY_AFTER_SECONDS = 60
DEFAULT_NETWORK_TIMEOUT = 60.0


class ChattyClientError(Exception):
    """Base client error with actionable message."""

    pass


class AuthenticationError(ChattyClientError):
    """401/403 - Invalid API key."""

    pass


class RateLimitError(ChattyClientError):
    """429 - Rate limited (after retries exhausted)."""

    pass


class APIError(ChattyClientError):
    """Other API errors."""

    pass


class UnsupportedTokenParameter(APIError):
    """The endpoint expects max_completion_tokens in place of max_tokens."""


class UnsupportedResponseFormat(APIError):
    """The endpoint explicitly rejected structured output before generating a reply."""


def _retry_after_seconds(header: str | None, fallback: float) -> float:
    """Return the server's delay, or the usual backoff for an invalid header."""
    if not header:
        return fallback
    try:
        seconds = Decimal(header)
    except InvalidOperation:
        try:
            when = parsedate_to_datetime(header)
            if when.tzinfo is None:
                when = when.replace(tzinfo=UTC)  # Obsolete HTTP asctime format
            return max(0.0, (when - datetime.now(UTC)).total_seconds())
        except (ValueError, TypeError, OverflowError):
            return fallback
    return float(seconds) if seconds.is_finite() and seconds >= 0 else fallback


@dataclass
class Message:
    """A chat message."""

    role: str  # "system", "user", or "assistant"
    content: str
    citation_turn: int | None = None  # Local session metadata, omitted from API requests


@dataclass
class AssistantMessage:
    """Response from the LLM."""

    content: str
    usage: dict[str, int] | None = None
    finish_reason: str | None = None


class ChatStream(AsyncIterator[str]):
    """The text of a streamed reply, token by token.

    Once the stream ends, usage holds the token counts the endpoint reported for the
    request, or None if it reported none.
    """

    def __init__(self, items: AsyncGenerator[str | dict[str, int], None]) -> None:
        """Wrap a generator of text and usage reports."""
        self._items = items
        self.usage: dict[str, int] | None = None

    async def __anext__(self) -> str:
        while True:
            item = await anext(self._items)
            if isinstance(item, str):
                return item
            self.usage = item

    async def aclose(self) -> None:
        """Close the response early."""
        await self._items.aclose()


def model_context_length(metadata: dict[str, Any], model: str) -> int | None:
    """Read the selected model's token limit from an OpenAI-compatible /models response."""
    for entry in metadata.get("data", []):
        if not isinstance(entry, dict) or entry.get("id") != model:
            continue
        for field in ("max_model_len", "context_length", "context_window", "max_context_length"):
            value = entry.get(field)
            if isinstance(value, float) and value.is_integer():
                value = int(value)
            elif isinstance(value, str):
                try:
                    value = int(value)
                except ValueError:
                    continue
            if type(value) is int and value > 0:
                return value
        break
    return None


class OpenAIClient:
    """Async client for OpenAI-compatible chat completions API.

    Features:
    - Exponential backoff retry on 429/5xx (max 2 retries)
    - SSE streaming with proper cancellation
    - Actionable error messages
    """

    def __init__(self, config: Config) -> None:
        """Initialize the client with configuration."""
        self.config = config
        self._token_parameter = "max_tokens"
        self._stream_usage = True
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create the HTTP client."""
        if self._client is None:
            self._client = build_async_client(
                self.config, timeout=self.config.timeout_s or DEFAULT_NETWORK_TIMEOUT
            )
        return self._client

    def _generation_timeout(self) -> httpx.Timeout:
        # Slow inference can wait indefinitely between bytes while connect,
        # request-body writes and connection-pool acquisition stay bounded.
        return httpx.Timeout(
            self.config.timeout_s or DEFAULT_NETWORK_TIMEOUT, read=self.config.timeout_s
        )

    def _get_headers(self) -> dict[str, str]:
        """Get request headers with authentication."""
        return {
            "Authorization": f"Bearer {self.config.get_api_key()}",
            "Content-Type": "application/json",
        }

    def _build_payload(self, messages: list[Message], stream: bool = False) -> dict[str, Any]:
        """Build the request payload."""
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": self.config.temperature,
            "stream": stream,
        }
        if self.config.reasoning_effort is not None:
            payload["reasoning_effort"] = self.config.reasoning_effort
        return payload

    async def _request_with_retry(
        self,
        method: str,
        url: str,
        *,
        max_retries: int = MAX_RETRIES,
        **kwargs: Any,
    ) -> httpx.Response:
        """Make request with exponential backoff retry.

        Retries on:
        - 429 Too Many Requests
        - 5xx Server Errors
        - Connection errors

        Args:
            method: HTTP method (GET, POST, etc.)
            url: Request URL
            **kwargs: Additional arguments passed to httpx

        Returns:
            httpx.Response on success

        Raises:
            RateLimitError: After retries exhausted on 429
            APIError: After retries exhausted on 5xx
            ChattyClientError: On connection errors after retries
        """
        client = await self._get_client()
        last_error: Exception | None = None

        for attempt in range(max_retries + 1):
            try:
                response = await client.request(method, url, **kwargs)

                # Handle specific error codes
                if response.status_code == 401:
                    raise AuthenticationError(
                        "Invalid API key. Check OPENAI_API_KEY or api_key_file."
                    )
                if response.status_code == 403:
                    raise AuthenticationError("API key does not have access to this endpoint.")
                if response.status_code == 404:
                    raise APIError(
                        f"Endpoint not found: {url}. "
                        "Check that base_url points to an OpenAI-compatible API."
                    )

                # Success - return response
                if response.status_code < 400:
                    return response

                # Retryable errors
                if response.status_code in RETRY_STATUS_CODES:
                    wait_time = _retry_after_seconds(
                        response.headers.get("Retry-After"), BASE_BACKOFF_SECONDS * (2**attempt)
                    )
                    if wait_time > MAX_RETRY_AFTER_SECONDS:
                        message = (
                            f"Try again in {math.ceil(wait_time):g} seconds."
                            if math.isfinite(wait_time)
                            else "The requested retry delay is too long. Try again later."
                        )
                        if response.status_code == 429:
                            raise RateLimitError(f"Rate limited. {message}")
                        raise APIError(f"Server error {response.status_code}. {message}")

                    if attempt < max_retries:
                        await asyncio.sleep(wait_time)
                        continue

                    # Retries exhausted
                    if response.status_code == 429:
                        raise RateLimitError(
                            f"Rate limited after {max_retries + 1} attempts. Try again later."
                        )
                    raise APIError(
                        f"Server error {response.status_code} after {max_retries + 1} attempts."
                    )

                # Non-retryable error
                try:
                    error_data = response.json()
                    error_msg = error_data.get("error", {}).get("message", response.text[:200])
                except Exception:
                    error_msg = response.text[:200]

                if response.status_code in (400, 422):
                    payload = kwargs.get("json", {})
                    error_text = response.text.lower()
                    unsupported = any(
                        term in error_text
                        for term in (
                            "not supported",
                            "unsupported",
                            "does not support",
                            "unknown parameter",
                            "unrecognized",
                            "not permitted",
                            "not allowed",
                            "unexpected",
                            "extra_forbidden",
                        )
                    )
                    if (
                        "max_tokens" in payload
                        and "max_tokens" in error_text
                        and (unsupported or "max_completion_tokens" in error_text)
                    ):
                        raise UnsupportedTokenParameter(str(error_msg))
                    format_named = any(
                        term in error_text
                        for term in ("response_format", "json_schema", "structured output")
                    )
                    enum_rejected = any(
                        term in error_text
                        for term in (
                            "literal_error",
                            "input should be",
                            "must be one of",
                            "must be '",
                        )
                    )
                    if (
                        "response_format" in payload
                        and format_named
                        and (unsupported or enum_rejected)
                    ):
                        raise UnsupportedResponseFormat(str(error_msg))
                raise APIError(f"API error {response.status_code}: {error_msg}")

            except httpx.ConnectError as e:
                last_error = e
                if attempt < max_retries:
                    wait_time = BASE_BACKOFF_SECONDS * (2**attempt)
                    await asyncio.sleep(wait_time)
                    continue
                raise ChattyClientError(
                    f"Connection failed after {max_retries + 1} attempts: {e}"
                ) from e

            except httpx.TimeoutException as e:
                last_error = e
                if attempt < max_retries:
                    wait_time = BASE_BACKOFF_SECONDS * (2**attempt)
                    await asyncio.sleep(wait_time)
                    continue
                raise ChattyClientError(
                    f"Request timed out after {max_retries + 1} attempts. "
                    f"The HTTP transport reported {type(e).__name__}."
                ) from e

        # Should not reach here, but just in case
        raise ChattyClientError(f"Request failed: {last_error}")

    async def chat(
        self,
        messages: list[Message],
        stream: bool = True,
    ) -> AssistantMessage | ChatStream:
        """Send a chat completion request.

        Args:
            messages: List of messages in the conversation
            stream: Whether to stream the response

        Returns:
            If stream=False: AssistantMessage with complete response
            If stream=True: ChatStream yielding tokens, with usage once it ends
        """
        if stream:
            return ChatStream(self._chat_stream(messages))
        return await self.complete(messages)

    async def complete(
        self,
        messages: list[Message],
        *,
        response_format: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        max_retries: int = MAX_RETRIES,
    ) -> AssistantMessage:
        """Request one non-streaming completion, optionally constraining its output."""
        url = f"{self.config.base_url}/chat/completions"
        payload = self._build_payload(messages, stream=False)
        if response_format is not None:
            payload["response_format"] = response_format
        if max_tokens is not None:
            payload[self._token_parameter] = max_tokens
        headers = self._get_headers()
        while True:
            try:
                response = await self._request_with_retry(
                    "POST",
                    url,
                    json=payload,
                    headers=headers,
                    max_retries=max_retries,
                    timeout=self._generation_timeout(),
                )
                break
            except UnsupportedTokenParameter:
                self._token_parameter = "max_completion_tokens"
                payload[self._token_parameter] = payload.pop("max_tokens")
            except UnsupportedResponseFormat:
                del payload["response_format"]
        data = response.json()
        choice = data["choices"][0]
        if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
            raise TypeError("Expected a chat completion with a message object.")
        if choice["message"].get("refusal") or choice.get("finish_reason") == "content_filter":
            raise APIError("The model declined this completion.")
        reason = choice.get("finish_reason")
        message = choice["message"]
        return AssistantMessage(
            content=""
            if reason == "length" and message.get("content") is None
            else message["content"],
            usage=data.get("usage"),
            finish_reason=reason if isinstance(reason, str) else None,
        )

    async def _chat_stream(
        self, messages: list[Message]
    ) -> AsyncGenerator[str | dict[str, int], None]:
        """Streaming chat completion with proper cancellation.

        Uses httpx-sse for SSE parsing. The async context manager ensures
        proper cleanup on cancellation (e.g., user presses Esc).

        Streamed chunks carry no token usage unless the request asks for it with
        stream_options. Not every endpoint takes that option, and not every one that
        rejects it says so, so a request it fails with 400 or 422 is sent once more
        without it. If that succeeds, this client stops sending it.

        Yields:
            Token strings as they arrive, and the endpoint's usage report if it sends one
        """
        client = await self._get_client()
        url = f"{self.config.base_url}/chat/completions"
        payload = self._build_payload(messages, stream=True)
        if self._stream_usage:
            payload["stream_options"] = {"include_usage": True}
        headers = self._get_headers()
        retried_without_usage = False

        while True:
            async with httpx_sse.aconnect_sse(
                client,
                "POST",
                url,
                json=payload,
                headers=headers,
                timeout=self._generation_timeout(),
            ) as event_source:
                response = event_source.response
                # Check for errors before streaming
                if response.status_code == 401:
                    raise AuthenticationError(
                        "Invalid API key. Check OPENAI_API_KEY or api_key_file."
                    )
                if response.status_code == 403:
                    raise AuthenticationError("API key does not have access to this endpoint.")
                if response.status_code >= 400:
                    # Read error body
                    await response.aread()
                    if response.status_code in (400, 422) and "stream_options" in payload:
                        del payload["stream_options"]
                        retried_without_usage = True
                        continue
                    try:
                        error_data = response.json()
                        error_msg = error_data.get("error", {}).get("message", response.text[:200])
                    except Exception:
                        error_msg = response.text[:200]
                    raise APIError(f"API error {response.status_code}: {error_msg}")
                if retried_without_usage:
                    self._stream_usage = False

                # Stream SSE events
                async for sse in event_source.aiter_sse():
                    if sse.data == "[DONE]":
                        break

                    try:
                        chunk = json.loads(sse.data)
                    except json.JSONDecodeError:
                        # Skip malformed chunks
                        continue
                    if not isinstance(chunk, dict):
                        continue
                    # With include_usage, the last chunk reports usage and has no choices.
                    usage = chunk.get("usage")
                    if isinstance(usage, dict) and type(usage.get("total_tokens")) is int:
                        yield usage
                    choices = chunk.get("choices") or [{}]
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content")
                    if isinstance(content, str) and content:
                        yield content
                return

    async def models(self) -> list[str]:
        """List available models."""
        data = await self._model_metadata()
        return [model["id"] for model in data.get("data", [])]

    async def get_model_context_length(self, model: str) -> int | None:
        """Get context length for a specific model.

        Fetches the token limit advertised for this deployment from /models.

        Args:
            model: Model ID to look up.

        Returns:
            Context length in tokens, or None if not available.

        Raises:
            ChattyClientError: If the request fails.
        """
        return model_context_length(await self._model_metadata(), model)

    async def _model_metadata(self) -> dict[str, Any]:
        # A model list or context-window lookup should also bound retry delays.
        timeout = self.config.timeout_s or DEFAULT_NETWORK_TIMEOUT
        try:
            async with asyncio.timeout(timeout):
                response = await self._request_with_retry(
                    "GET", f"{self.config.base_url}/models", headers=self._get_headers()
                )
        except TimeoutError as e:
            raise APIError(f"Model metadata lookup timed out after {timeout:g}s.") from e
        data: dict[str, Any] = response.json()
        return data

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None
