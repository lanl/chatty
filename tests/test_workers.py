"""Tests for workers module.

Tests the async worker functions extracted from ChatApp:
- fetch_context_window
- fetch_and_show_models
- send_message
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, call

import pytest

from chatty.client.openai_client import AssistantMessage, ChatStream, ChattyClientError
from chatty.rag.provider import RAGMetadata
from chatty.ui.workers import (
    fetch_and_show_models,
    fetch_context_window,
    send_message,
)


@pytest.fixture
def mock_app() -> MagicMock:
    """Create a mock ChatApp for testing workers."""
    app = MagicMock()
    app.client = MagicMock()
    app.conversation = MagicMock()
    app.conversation.messages = []
    app.conversation.get_token_display.return_value = "100/128000"
    app.conversation.server_reported_tokens = None
    app.config = MagicMock()
    app.config.model = "gpt-4"
    app.rag_provider = MagicMock()
    app.transcript = MagicMock()
    app._pending_user_text = "test message"
    app._current_model = "gpt-4"
    app._context_window_ready = asyncio.Event()
    app._context_window_ready.set()
    app.streaming = True
    app.current_worker = MagicMock()
    app.last_rag_metadata = None

    # Mock query_one to return mock widgets
    mock_chat_log = MagicMock()
    mock_status_bar = MagicMock()
    mock_status_bar.last_response_time = 1.5

    def query_one_side_effect(selector: str, _widget_type: type | None = None) -> MagicMock:
        if "chat-log" in selector:
            return mock_chat_log
        if "status-bar" in selector:
            return mock_status_bar
        return MagicMock()

    app.query_one = MagicMock(side_effect=query_one_side_effect)

    return app


# ============================================================================
# fetch_context_window Tests
# ============================================================================


class TestFetchContextWindow:
    """Tests for fetch_context_window function."""

    @pytest.mark.asyncio
    async def test_fetch_context_window_no_client(self, mock_app: MagicMock) -> None:
        """Does nothing when client is None."""
        mock_app.client = None
        await fetch_context_window(mock_app)
        # Should not raise error

    @pytest.mark.asyncio
    async def test_fetch_context_window_no_conversation(self, mock_app: MagicMock) -> None:
        """Does nothing when conversation is None."""
        mock_app.conversation = None
        await fetch_context_window(mock_app)
        # Should not raise error

    @pytest.mark.asyncio
    async def test_fetch_context_window_success(self, mock_app: MagicMock) -> None:
        """Successfully fetches and sets context window."""
        mock_app.client.get_model_context_length = AsyncMock(return_value=128000)

        await fetch_context_window(mock_app)

        mock_app.conversation.set_context_window.assert_called_once_with(128000)
        # Status bar should be updated
        status_bar = mock_app.query_one("#status-bar")
        status_bar.update_status.assert_called()

    @pytest.mark.asyncio
    async def test_fetch_context_window_no_context_length(self, mock_app: MagicMock) -> None:
        """Shows error when endpoint returns None for context_length."""
        mock_app.client.get_model_context_length = AsyncMock(return_value=None)

        await fetch_context_window(mock_app)

        # Should show error message
        chat_log = mock_app.query_one("#chat-log")
        chat_log.add_message.assert_called()
        call_args = chat_log.add_message.call_args[0]
        assert call_args[0] == "error"
        assert "context_window" in call_args[1]

    @pytest.mark.asyncio
    async def test_fetch_context_window_client_error(self, mock_app: MagicMock) -> None:
        """Shows error when client raises ChattyClientError."""
        mock_app.client.get_model_context_length = AsyncMock(
            side_effect=ChattyClientError("Connection failed")
        )

        await fetch_context_window(mock_app)

        chat_log = mock_app.query_one("#chat-log")
        chat_log.add_message.assert_called()
        call_args = chat_log.add_message.call_args[0]
        assert call_args[0] == "error"
        assert "failed to fetch" in call_args[1].lower()

    @pytest.mark.asyncio
    async def test_fetch_context_window_generic_error(self, mock_app: MagicMock) -> None:
        """Shows error for unexpected exceptions."""
        mock_app.client.get_model_context_length = AsyncMock(
            side_effect=RuntimeError("Unexpected error")
        )

        await fetch_context_window(mock_app)

        chat_log = mock_app.query_one("#chat-log")
        chat_log.add_message.assert_called()
        call_args = chat_log.add_message.call_args[0]
        assert call_args[0] == "error"
        assert "failed to determine" in call_args[1].lower()


# ============================================================================
# fetch_and_show_models Tests
# ============================================================================


class TestFetchAndShowModels:
    """Tests for fetch_and_show_models function."""

    @pytest.mark.asyncio
    async def test_fetch_models_no_client(self, mock_app: MagicMock) -> None:
        """Does nothing when client is None."""
        mock_app.client = None
        await fetch_and_show_models(mock_app)
        # Should not raise error

    @pytest.mark.asyncio
    async def test_fetch_models_success(self, mock_app: MagicMock) -> None:
        """Successfully fetches models and shows picker."""
        mock_app.client.models = AsyncMock(return_value=["gpt-4", "gpt-3.5-turbo"])

        await fetch_and_show_models(mock_app)

        # Should push ModelPickerModal
        mock_app.push_screen.assert_called_once()
        call_args = mock_app.push_screen.call_args[0]
        from chatty.ui.modals import ModelPickerModal

        assert isinstance(call_args[0], ModelPickerModal)

    @pytest.mark.asyncio
    async def test_fetch_models_empty_list(self, mock_app: MagicMock) -> None:
        """Shows manual input modal when models list is empty."""
        mock_app.client.models = AsyncMock(return_value=[])

        await fetch_and_show_models(mock_app)

        # Should push ModelInputModal instead
        mock_app.push_screen.assert_called_once()
        call_args = mock_app.push_screen.call_args[0]
        from chatty.ui.modals import ModelInputModal

        assert isinstance(call_args[0], ModelInputModal)

    @pytest.mark.asyncio
    async def test_fetch_models_client_error(self, mock_app: MagicMock) -> None:
        """Shows manual input modal on ChattyClientError."""
        mock_app.client.models = AsyncMock(side_effect=ChattyClientError("/models not supported"))

        await fetch_and_show_models(mock_app)

        # Should push ModelInputModal
        mock_app.push_screen.assert_called_once()
        call_args = mock_app.push_screen.call_args[0]
        from chatty.ui.modals import ModelInputModal

        assert isinstance(call_args[0], ModelInputModal)

    @pytest.mark.asyncio
    async def test_fetch_models_generic_error(self, mock_app: MagicMock) -> None:
        """Shows error message on unexpected exception."""
        mock_app.client.models = AsyncMock(side_effect=RuntimeError("Network timeout"))

        await fetch_and_show_models(mock_app)

        chat_log = mock_app.query_one("#chat-log")
        chat_log.add_message.assert_called()
        call_args = chat_log.add_message.call_args[0]
        assert call_args[0] == "error"
        assert "failed to fetch" in call_args[1].lower()


# ============================================================================
# send_message Tests
# ============================================================================


class TestSendMessage:
    """Tests for send_message function."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error", [ChattyClientError("retrieval failed"), RuntimeError("retrieval failed")]
    )
    async def test_retrieval_failure_records_user_before_error(
        self, mock_app: MagicMock, error: Exception
    ) -> None:
        mock_app.rag_provider.augment = AsyncMock(side_effect=error)

        await send_message(mock_app)

        records = mock_app.transcript.log_message.call_args_list
        assert records[0] == call("user", "test message")
        assert records[1].args[0] == "error"
        assert len(records) == 2
        mock_app.client.chat.assert_not_called()

    @pytest.mark.asyncio
    async def test_retrieval_failure_writes_user_to_transcript(
        self, mock_app: MagicMock, tmp_path: Path
    ) -> None:
        from chatty.config import Config
        from chatty.core.transcript import TranscriptLogger

        logger = TranscriptLogger(Config(transcript_enabled=True, transcript_path=str(tmp_path)))
        path = logger.start_session()
        assert path is not None
        mock_app.transcript = logger
        mock_app.rag_provider.augment = AsyncMock(side_effect=RuntimeError("retrieval failed"))

        try:
            await send_message(mock_app)
        finally:
            logger.close()

        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        assert [(record["role"], record["content"]) for record in records] == [
            ("user", "test message"),
            ("error", "Unexpected error: retrieval failed"),
        ]

    @pytest.mark.asyncio
    async def test_chat_failure_preserves_rag_metadata_without_duplicate_user(
        self, mock_app: MagicMock
    ) -> None:
        metadata = RAGMetadata(chunk_count=5)
        mock_app.rag_provider.augment = AsyncMock(return_value=([], metadata))
        mock_app.client.chat = AsyncMock(side_effect=ChattyClientError("chat failed"))

        await send_message(mock_app)

        assert mock_app.transcript.log_message.call_args_list == [
            call("user", "test message", rag_metadata=metadata),
            call("error", "chat failed"),
        ]

    @pytest.mark.asyncio
    async def test_send_message_no_client(self, mock_app: MagicMock) -> None:
        """Does nothing when client is None."""
        mock_app.client = None
        await send_message(mock_app)
        # Should not raise error

    @pytest.mark.asyncio
    async def test_send_message_no_conversation(self, mock_app: MagicMock) -> None:
        """Does nothing when conversation is None."""
        mock_app.conversation = None
        await send_message(mock_app)
        # Should not raise error

    @pytest.mark.asyncio
    async def test_send_message_no_pending_text(self, mock_app: MagicMock) -> None:
        """Does nothing when no pending text."""
        mock_app._pending_user_text = ""
        await send_message(mock_app)
        # Client should not be called
        mock_app.client.chat.assert_not_called()

    @pytest.mark.asyncio
    async def test_send_message_streaming_success(self, mock_app: MagicMock) -> None:
        """Successfully sends message in streaming mode."""
        mock_app.streaming = True
        mock_app._pending_user_text = "Hello"

        # Mock RAG provider with proper metadata
        mock_app.rag_provider.augment = AsyncMock(
            return_value=([{"role": "user", "content": "Hello"}], RAGMetadata())
        )

        # Mock streaming response
        async def mock_stream() -> AsyncGenerator[str, None]:
            for token in ["Hello", " there", "!"]:
                yield token

        mock_app.client.chat = AsyncMock(return_value=ChatStream(mock_stream()))

        # Mock chat log add_message to return a mock widget
        mock_msg_widget = MagicMock()
        mock_msg_widget.is_streaming = False
        chat_log = mock_app.query_one("#chat-log")
        chat_log.add_message.return_value = mock_msg_widget

        await send_message(mock_app)

        # Verify streaming was done
        assert [call.args[0] for call in mock_msg_widget.append_content.call_args_list] == [
            "Hello",
            " there",
            "!",
        ]
        mock_msg_widget.finish_streaming.assert_called_once()

        # Verify conversation was updated
        mock_app.conversation.add_user_message.assert_called_with("Hello")
        mock_app.conversation.add_assistant_message.assert_called()

        # Verify transcript was logged
        mock_app.transcript.log_message.assert_called()

    @pytest.mark.asyncio
    async def test_send_message_non_streaming_success(self, mock_app: MagicMock) -> None:
        """Successfully sends message in non-streaming mode."""
        mock_app.streaming = False
        mock_app._pending_user_text = "Hello"

        # Mock RAG provider with proper metadata
        mock_app.rag_provider.augment = AsyncMock(
            return_value=([{"role": "user", "content": "Hello"}], RAGMetadata())
        )

        # Mock non-streaming response
        response = AssistantMessage(
            content="Hi there!",
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        )
        mock_app.client.chat = AsyncMock(return_value=response)

        chat_log = mock_app.query_one("#chat-log")

        await send_message(mock_app)

        # Verify message was added
        chat_log.add_message.assert_called()
        # Find the assistant message call
        assistant_calls = [c for c in chat_log.add_message.call_args_list if c[0][0] == "assistant"]
        assert len(assistant_calls) == 1

        # Verify conversation was updated
        mock_app.conversation.add_user_message.assert_called_with("Hello")
        mock_app.conversation.add_assistant_message.assert_called()

    @pytest.mark.asyncio
    async def test_send_message_client_error(self, mock_app: MagicMock) -> None:
        """Shows error on ChattyClientError."""
        mock_app._pending_user_text = "Hello"
        mock_app.rag_provider.augment = AsyncMock(
            return_value=([{"role": "user", "content": "Hello"}], RAGMetadata())
        )
        mock_app.client.chat = AsyncMock(side_effect=ChattyClientError("API error"))

        await send_message(mock_app)

        chat_log = mock_app.query_one("#chat-log")
        error_calls = [c for c in chat_log.add_message.call_args_list if c[0][0] == "error"]
        assert len(error_calls) == 1

        # Status bar should show error
        status_bar = mock_app.query_one("#status-bar")
        status_bar.update_status.assert_called_with(status="Error")

        # Transcript should log error
        mock_app.transcript.log_message.assert_called()

    @pytest.mark.asyncio
    async def test_send_message_generic_error(self, mock_app: MagicMock) -> None:
        """Shows error on unexpected exception."""
        mock_app._pending_user_text = "Hello"
        mock_app.rag_provider.augment = AsyncMock(
            return_value=([{"role": "user", "content": "Hello"}], RAGMetadata())
        )
        mock_app.client.chat = AsyncMock(side_effect=RuntimeError("Unexpected error"))

        await send_message(mock_app)

        chat_log = mock_app.query_one("#chat-log")
        error_calls = [c for c in chat_log.add_message.call_args_list if c[0][0] == "error"]
        assert len(error_calls) == 1
        assert "unexpected" in error_calls[0][0][1].lower()

    @pytest.mark.asyncio
    async def test_send_message_clears_worker(self, mock_app: MagicMock) -> None:
        """Worker is cleared after completion."""
        mock_app._pending_user_text = "Hello"
        mock_app.streaming = False
        mock_app.rag_provider.augment = AsyncMock(
            return_value=([{"role": "user", "content": "Hello"}], RAGMetadata())
        )

        response = AssistantMessage(content="Hi!", usage=None)
        mock_app.client.chat = AsyncMock(return_value=response)

        await send_message(mock_app)

        assert mock_app.current_worker is None

    @pytest.mark.asyncio
    async def test_send_message_clears_worker_on_error(self, mock_app: MagicMock) -> None:
        """Worker is cleared even on error."""
        mock_app._pending_user_text = "Hello"
        mock_app.rag_provider.augment = AsyncMock(
            return_value=([{"role": "user", "content": "Hello"}], RAGMetadata())
        )
        mock_app.client.chat = AsyncMock(side_effect=ChattyClientError("Failed"))

        await send_message(mock_app)

        assert mock_app.current_worker is None

    @pytest.mark.asyncio
    async def test_send_message_updates_status_thinking(self, mock_app: MagicMock) -> None:
        """Status bar shows 'Thinking...' during processing with NullProvider."""
        from chatty.rag.provider import NullProvider

        mock_app._pending_user_text = "Hello"
        mock_app.streaming = False
        # Use NullProvider to get "Thinking..." status (not "Searching corpus...")
        mock_app.rag_provider = NullProvider()

        response = AssistantMessage(content="Hi!", usage=None)
        mock_app.client.chat = AsyncMock(return_value=response)

        await send_message(mock_app)

        status_bar = mock_app.query_one("#status-bar")
        # First call should be "Thinking..." for NullProvider
        first_call = status_bar.update_status.call_args_list[0]
        assert first_call[1].get("status") == "Thinking..."

    @pytest.mark.asyncio
    async def test_send_message_updates_status_searching_corpus(self, mock_app: MagicMock) -> None:
        """Status bar shows 'Searching corpus...' during RAG retrieval."""
        mock_app._pending_user_text = "Hello"
        mock_app.streaming = False
        # Non-NullProvider shows "Searching corpus..." first
        mock_app.rag_provider.augment = AsyncMock(
            return_value=([{"role": "user", "content": "Hello"}], RAGMetadata())
        )

        response = AssistantMessage(content="Hi!", usage=None)
        mock_app.client.chat = AsyncMock(return_value=response)

        await send_message(mock_app)

        status_bar = mock_app.query_one("#status-bar")
        # First call should be "Searching corpus..." for RAG providers
        first_call = status_bar.update_status.call_args_list[0]
        assert first_call[1].get("status") == "Searching corpus..."
        # Second call should be "Thinking..." after RAG completes
        second_call = status_bar.update_status.call_args_list[1]
        assert second_call[1].get("status") == "Thinking..."

    @pytest.mark.asyncio
    async def test_send_message_stores_rag_metadata(self, mock_app: MagicMock) -> None:
        """RAG metadata is stored on app."""
        mock_app._pending_user_text = "Hello"
        mock_app.streaming = False

        rag_metadata = RAGMetadata(sources=[], chunk_count=5)
        mock_app.rag_provider.augment = AsyncMock(
            return_value=([{"role": "user", "content": "Hello"}], rag_metadata)
        )

        response = AssistantMessage(content="Hi!", usage=None)
        mock_app.client.chat = AsyncMock(return_value=response)

        await send_message(mock_app)

        assert mock_app.last_rag_metadata == rag_metadata


# ============================================================================
# extract_cited_indices Tests
# ============================================================================


class TestExtractCitations:
    """Tests for extract_citations function (supports [N] and [T.N] formats)."""

    def test_empty_text(self) -> None:
        """Returns empty list for empty text."""
        from chatty.ui.workers import extract_citations

        assert extract_citations("") == []

    def test_no_citations(self) -> None:
        """Returns empty list when no citations present."""
        from chatty.ui.workers import extract_citations

        text = "This is a response with no citations."
        assert extract_citations(text) == []

    def test_simple_citation(self) -> None:
        """Extracts simple [N] citation."""
        from chatty.ui.workers import extract_citations

        text = "This claim is supported by evidence [1]."
        assert extract_citations(text) == [(None, 1)]

    def test_turn_prefixed_citation(self) -> None:
        """Extracts turn-prefixed [T.N] citation."""
        from chatty.ui.workers import extract_citations

        text = "According to source [2.3], this is correct."
        assert extract_citations(text) == [(2, 3)]

    def test_multiple_turn_prefixed(self) -> None:
        """Extracts multiple turn-prefixed citations."""
        from chatty.ui.workers import extract_citations

        text = "Sources [1.1] and [1.2] support this, also [2.1]."
        assert extract_citations(text) == [(1, 1), (1, 2), (2, 1)]

    def test_mixed_formats(self) -> None:
        """Extracts both simple and turn-prefixed citations (T.N first)."""
        from chatty.ui.workers import extract_citations

        text = "See [1], [2.3], and [4] for more info."
        # Turn-prefixed citations come first due to processing order
        result = extract_citations(text)
        assert result == [(2, 3), (None, 1), (None, 4)]

    def test_comma_separated_simple(self) -> None:
        """Extracts comma-separated simple citations."""
        from chatty.ui.workers import extract_citations

        text = "Multiple sources [1, 2, 3] support this."
        assert extract_citations(text) == [(None, 1), (None, 2), (None, 3)]

    def test_duplicate_removal(self) -> None:
        """Removes duplicate citations."""
        from chatty.ui.workers import extract_citations

        text = "First [1.2], second [1.2], third [3]."
        assert extract_citations(text) == [(1, 2), (None, 3)]

    def test_double_digit_turn_and_index(self) -> None:
        """Handles double-digit turn and index numbers."""
        from chatty.ui.workers import extract_citations

        text = "See sources [10.15] and [20.25]."
        assert extract_citations(text) == [(10, 15), (20, 25)]


class TestExtractCitedIndices:
    """Tests for extract_cited_indices function (legacy, simple [N] only)."""

    def test_empty_text(self) -> None:
        """Returns empty set for empty text."""
        from chatty.ui.workers import extract_cited_indices

        assert extract_cited_indices("") == set()

    def test_no_citations(self) -> None:
        """Returns empty set when no citations present."""
        from chatty.ui.workers import extract_cited_indices

        text = "This is a response with no citations."
        assert extract_cited_indices(text) == set()

    def test_single_citation(self) -> None:
        """Extracts single citation."""
        from chatty.ui.workers import extract_cited_indices

        text = "This claim is supported by evidence [1]."
        assert extract_cited_indices(text) == {1}

    def test_multiple_citations(self) -> None:
        """Extracts multiple separate citations."""
        from chatty.ui.workers import extract_cited_indices

        text = "Claim A [1] and claim B [2] and claim C [3]."
        assert extract_cited_indices(text) == {1, 2, 3}

    def test_comma_separated_citations(self) -> None:
        """Extracts comma-separated citations like [1, 3, 7]."""
        from chatty.ui.workers import extract_cited_indices

        text = "This is supported by multiple sources [1, 3, 7]."
        assert extract_cited_indices(text) == {1, 3, 7}

    def test_no_spaces_in_comma_list(self) -> None:
        """Extracts citations without spaces like [1,3,7]."""
        from chatty.ui.workers import extract_cited_indices

        text = "Multiple sources support this [1,3,7]."
        assert extract_cited_indices(text) == {1, 3, 7}

    def test_duplicate_citations(self) -> None:
        """Deduplicates repeated citations."""
        from chatty.ui.workers import extract_cited_indices

        text = "First claim [1], second claim [1], third claim [2]."
        assert extract_cited_indices(text) == {1, 2}

    def test_mixed_single_and_multi(self) -> None:
        """Handles mix of single and multi-citation brackets."""
        from chatty.ui.workers import extract_cited_indices

        text = "Claim A [1]. Claim B [2, 3]. Claim C [4]."
        assert extract_cited_indices(text) == {1, 2, 3, 4}

    def test_ignores_non_citation_brackets(self) -> None:
        """Ignores brackets that aren't citations."""
        from chatty.ui.workers import extract_cited_indices

        text = "The array [x, y, z] is not a citation but [1] is."
        assert extract_cited_indices(text) == {1}

    def test_double_digit_citations(self) -> None:
        """Handles double-digit citation numbers."""
        from chatty.ui.workers import extract_cited_indices

        text = "Sources [10], [15], and [20, 25] support this."
        assert extract_cited_indices(text) == {10, 15, 20, 25}
