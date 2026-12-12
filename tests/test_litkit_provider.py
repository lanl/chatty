"""Tests for LitkitProvider."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from textwrap import dedent
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest

from chatty.core.conversation import Conversation
from chatty.rag.provider import RAGMetadata, RAGSource

# About 0.75 tokens a character, so four characters a token undercounts it threefold.
MEASUREMENTS = "7.3 ± 0.2 mg/L; "


class TestLitkitProviderInit:
    """Tests for LitkitProvider initialization."""

    def test_init_raises_when_litkit_not_installed(self, tmp_path: Path) -> None:
        """LitkitProvider raises LitkitNotInstalledError if litkit not installed."""
        # Create minimal workspace with standard litkit layout
        (tmp_path / "indices").mkdir()
        (tmp_path / "indices" / "papers.faiss").touch()
        (tmp_path / "indices" / "chunks.faiss").touch()
        (tmp_path / "sqlite").mkdir()
        (tmp_path / "sqlite" / "litkit.sqlite3").touch()

        with (
            patch.dict("sys.modules", {"litkit": None}),
            patch(
                "chatty.rag.litkit_provider.LitkitProvider._check_litkit_installed"
            ) as mock_check,
        ):
            from chatty.rag.litkit_provider import LitkitNotInstalledError

            mock_check.side_effect = LitkitNotInstalledError()

            with pytest.raises(LitkitNotInstalledError) as exc_info:
                from chatty.rag.litkit_provider import LitkitProvider

                LitkitProvider(workspace=tmp_path)

            assert "litkit package not installed" in str(exc_info.value)

    def test_init_raises_workspace_not_found(self) -> None:
        """LitkitProvider raises WorkspaceNotFoundError if workspace doesn't exist."""
        from chatty.rag.litkit_provider import WorkspaceNotFoundError

        # Mock litkit being installed
        with patch("chatty.rag.litkit_provider.LitkitProvider._check_litkit_installed"):
            from chatty.rag.litkit_provider import LitkitProvider

            with pytest.raises(WorkspaceNotFoundError) as exc_info:
                LitkitProvider(workspace=Path("/nonexistent/workspace"))

            assert "workspace not found" in str(exc_info.value)

    def test_init_raises_faiss_not_found(self, tmp_path: Path) -> None:
        """LitkitProvider raises FAISSIndexNotFoundError if FAISS indices missing."""
        from chatty.rag.litkit_provider import FAISSIndexNotFoundError

        # Create workspace without indices/ directory
        (tmp_path / "sqlite").mkdir()
        (tmp_path / "sqlite" / "litkit.sqlite3").touch()

        with patch("chatty.rag.litkit_provider.LitkitProvider._check_litkit_installed"):
            from chatty.rag.litkit_provider import LitkitProvider

            with pytest.raises(FAISSIndexNotFoundError) as exc_info:
                LitkitProvider(workspace=tmp_path)

            assert "FAISS index not found" in str(exc_info.value)

    def test_init_raises_database_not_found(self, tmp_path: Path) -> None:
        """LitkitProvider raises DatabaseNotFoundError if SQLite DB missing."""
        from chatty.rag.litkit_provider import DatabaseNotFoundError

        # Create workspace with indices but no sqlite/
        (tmp_path / "indices").mkdir()
        (tmp_path / "indices" / "papers.faiss").touch()
        (tmp_path / "indices" / "chunks.faiss").touch()

        with patch("chatty.rag.litkit_provider.LitkitProvider._check_litkit_installed"):
            from chatty.rag.litkit_provider import LitkitProvider

            with pytest.raises(DatabaseNotFoundError) as exc_info:
                LitkitProvider(workspace=tmp_path)

            assert "SQLite database not found" in str(exc_info.value)

    def test_init_success_with_valid_workspace(self, tmp_path: Path) -> None:
        """LitkitProvider initializes successfully with valid workspace."""
        # Create valid workspace with standard litkit layout
        (tmp_path / "indices").mkdir()
        (tmp_path / "indices" / "papers.faiss").touch()
        (tmp_path / "indices" / "chunks.faiss").touch()
        (tmp_path / "sqlite").mkdir()
        (tmp_path / "sqlite" / "litkit.sqlite3").touch()

        with patch("chatty.rag.litkit_provider.LitkitProvider._check_litkit_installed"):
            from chatty.rag.litkit_provider import LitkitProvider

            provider = LitkitProvider(
                workspace=tmp_path,
                top_papers=100,
                top_chunks=10,
            )

            assert provider._workspace == tmp_path
            assert provider._top_papers == 100
            assert provider._top_chunks == 10
            assert provider._db_path == tmp_path / "sqlite" / "litkit.sqlite3"

    @pytest.mark.parametrize("missing", ["chunks.faiss", "papers.faiss"])
    def test_partial_index_names_missing_file(self, tmp_path: Path, missing: str) -> None:
        from chatty.rag.litkit_provider import FAISSIndexNotFoundError, LitkitProvider

        indices = tmp_path / "indices"
        indices.mkdir()
        for name in {"chunks.faiss", "papers.faiss"} - {missing}:
            (indices / name).touch()
        (tmp_path / "sqlite").mkdir()
        (tmp_path / "sqlite/litkit.sqlite3").touch()
        with (
            patch.object(LitkitProvider, "_check_litkit_installed"),
            pytest.raises(FAISSIndexNotFoundError, match=missing),
        ):
            LitkitProvider(workspace=tmp_path)


class TestLitkitProviderRetrieve:
    """Tests for subprocess retrieval and its error handling."""

    @pytest.fixture
    def valid_workspace(self, tmp_path: Path) -> Path:
        """Create a valid workspace directory with standard litkit layout."""
        (tmp_path / "indices").mkdir()
        (tmp_path / "indices" / "papers.faiss").touch()
        (tmp_path / "indices" / "chunks.faiss").touch()
        (tmp_path / "sqlite").mkdir()
        (tmp_path / "sqlite" / "litkit.sqlite3").touch()
        return tmp_path

    def test_retrieve_chunks_empty_result(self, valid_workspace: Path) -> None:
        """_retrieve_chunks handles empty paper shortlist (returns empty tuple)."""
        import json

        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = json.dumps({"chunks": [], "paper_ids": []})
        mock_result.stderr = ""

        with (
            patch("chatty.rag.litkit_provider.LitkitProvider._check_litkit_installed"),
            patch("chatty.rag.litkit_provider.subprocess.run", return_value=mock_result),
        ):
            from chatty.rag.litkit_provider import LitkitProvider

            provider = LitkitProvider(workspace=valid_workspace)
            chunks, paper_ids = provider._retrieve_chunks("test query")

            assert chunks == []
            assert paper_ids == []

    @pytest.mark.parametrize("settings", [{"nprobe": 32, "nlist": 1024}, {}], ids=["ivfpq", "flat"])
    async def test_augment_uses_litkit_ranked_ids(
        self, valid_workspace: Path, monkeypatch: pytest.MonkeyPatch, settings: dict[str, int]
    ) -> None:
        """Run the retrieval subprocess against litkit's (ranked IDs, settings) contract."""
        from chatty.rag.litkit_provider import LitkitProvider

        package = valid_workspace / "litkit"
        package.mkdir()
        (package / "__init__.py").touch()
        (package / "db.py").write_text("def connect_db(path): return None\n")
        (package / "cli.py").write_text(
            dedent(f"""
                from types import SimpleNamespace

                def get_runtime(): pass

                def deps():
                    return SimpleNamespace(make_paper_embedder=lambda: (object(), {{}}),
                                           make_chunk_embedder=lambda: (object(), {{}}))

                def shortlist_papers(query, k, *, embedder):
                    return [100, 200]

                def search_chunks_constrained(query, paper_ids, k, *, embedder):
                    return [20, 10], {settings!r}

                def get_chunks(conn, ids):
                    rows = {{
                        10: dict(id=10, paper_title="Paper A", text="Excerpt A", pmid="12345"),
                        20: dict(id=20, paper_title="Paper B", text="Excerpt B", pmcid="PMC67890"),
                    }}
                    return [rows[i] for i in ids]
            """)
        )
        monkeypatch.setenv("PYTHONPATH", str(valid_workspace))
        with patch.object(LitkitProvider, "_check_litkit_installed"):
            provider = LitkitProvider(workspace=valid_workspace)

        messages, metadata = await provider.augment(Conversation(), "test query")

        assert provider._last_paper_ids == [100, 200]
        assert [(s.title, s.full_text, s.pmid, s.pmcid) for s in metadata.sources] == [
            ("Paper B", "Excerpt B", None, "PMC67890"),
            ("Paper A", "Excerpt A", "12345", None),
        ]
        assert all(source.score is None for source in metadata.sources)
        assert "[1.1] Paper B (PMCID: PMC67890)\nExcerpt B" in messages[-1].content
        assert "[1.2] Paper A (PMID: 12345)\nExcerpt A" in messages[-1].content

    def test_retrieve_chunks_subprocess_error(self, valid_workspace: Path) -> None:
        """_retrieve_chunks raises LitkitError on subprocess failure."""
        import json

        mock_result = MagicMock()
        mock_result.returncode = 1
        mock_result.stdout = ""
        mock_result.stderr = json.dumps({"error": "Test error"})

        with (
            patch("chatty.rag.litkit_provider.LitkitProvider._check_litkit_installed"),
            patch("chatty.rag.litkit_provider.subprocess.run", return_value=mock_result),
        ):
            from chatty.rag.litkit_provider import LitkitError, LitkitProvider

            provider = LitkitProvider(workspace=valid_workspace)
            with pytest.raises(LitkitError) as exc_info:
                provider._retrieve_chunks("test query")

            assert "Test error" in str(exc_info.value)

    def test_retrieve_chunks_timeout(self, valid_workspace: Path) -> None:
        """_retrieve_chunks raises LitkitError on timeout."""
        import subprocess

        with (
            patch("chatty.rag.litkit_provider.LitkitProvider._check_litkit_installed"),
            patch(
                "chatty.rag.litkit_provider.subprocess.run",
                side_effect=subprocess.TimeoutExpired("cmd", 120),
            ),
        ):
            from chatty.rag.litkit_provider import LitkitError, LitkitProvider

            provider = LitkitProvider(workspace=valid_workspace)
            with pytest.raises(LitkitError) as exc_info:
                provider._retrieve_chunks("test query")

            assert "timed out" in str(exc_info.value)

    def test_retrieve_chunks_with_reuse_paper_ids(self, valid_workspace: Path) -> None:
        """_retrieve_chunks passes paper_ids to subprocess for reuse."""
        import json

        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = json.dumps({"chunks": [], "paper_ids": [1, 2, 3]})
        mock_result.stderr = ""

        with (
            patch("chatty.rag.litkit_provider.LitkitProvider._check_litkit_installed"),
            patch(
                "chatty.rag.litkit_provider.subprocess.run", return_value=mock_result
            ) as mock_run,
        ):
            from chatty.rag.litkit_provider import LitkitProvider

            provider = LitkitProvider(workspace=valid_workspace)
            provider._retrieve_chunks("test query", reuse_paper_ids=[1, 2, 3])

            assert json.loads(mock_run.call_args.kwargs["input"]) == {
                "queries": ["test query"],
                "paper_ids": [1, 2, 3],
            }


class TestLitkitProviderTokenBudget:
    """Tests for token budget fitting logic."""

    @pytest.fixture
    def provider(self, tmp_path: Path) -> Any:
        """Create a LitkitProvider for testing."""
        (tmp_path / "indices").mkdir()
        (tmp_path / "indices" / "papers.faiss").touch()
        (tmp_path / "indices" / "chunks.faiss").touch()
        (tmp_path / "sqlite").mkdir()
        (tmp_path / "sqlite" / "litkit.sqlite3").touch()

        with patch("chatty.rag.litkit_provider.LitkitProvider._check_litkit_installed"):
            from chatty.rag.litkit_provider import LitkitProvider

            return LitkitProvider(workspace=tmp_path)

    def test_fit_to_budget_empty_chunks(self, provider: Any) -> None:
        """_fit_to_budget returns empty list for empty input."""
        result = provider._fit_to_budget([], 1000)
        assert result == []

    def test_fit_to_budget_zero_budget(self, provider: Any) -> None:
        """_fit_to_budget returns empty list for zero budget."""
        from chatty.rag.litkit_provider import RetrievedChunk

        chunks = [RetrievedChunk(chunk_id=1, text="Test chunk", paper_title="Paper")]
        result = provider._fit_to_budget(chunks, 0)
        assert result == []

    def test_fit_to_budget_negative_budget(self, provider: Any) -> None:
        """_fit_to_budget returns empty list for negative budget."""
        from chatty.rag.litkit_provider import RetrievedChunk

        chunks = [RetrievedChunk(chunk_id=1, text="Test chunk", paper_title="Paper")]
        result = provider._fit_to_budget(chunks, -100)
        assert result == []

    def test_fit_to_budget_all_fit(self, provider: Any) -> None:
        """_fit_to_budget returns all chunks when they fit in budget."""
        from chatty.rag.litkit_provider import RetrievedChunk

        chunks = [
            RetrievedChunk(chunk_id=1, text="Short text", paper_title="Paper 1"),
            RetrievedChunk(chunk_id=2, text="Another text", paper_title="Paper 2"),
        ]
        # Large budget should fit all chunks
        result = provider._fit_to_budget(chunks, 10000)
        assert len(result) == 2

    def test_fit_to_budget_by_bytes_without_tiktoken_vocabulary(self, provider: Any) -> None:
        """Without the vocabulary, passages are fitted at one token per byte, trying it once."""
        import tiktoken

        from chatty.rag.litkit_provider import RetrievedChunk
        from chatty.rag.models import is_offline_mode

        real = tiktoken.get_encoding("cl100k_base")
        chunks = [
            RetrievedChunk(i, f"Passage {i}. " + MEASUREMENTS * 30, "Paper") for i in range(5)
        ]
        unreachable = MagicMock(side_effect=ConnectionError("unreachable"))
        assert not is_offline_mode()
        with patch.object(tiktoken, "get_encoding", unreachable):
            fitted = provider._fit_to_budget(chunks, 1400)

        # 521 bytes a passage, so 200 + 2 * (521 + 50) = 1342 fits and a third doesn't.
        assert [len(c.text.encode()) for c in chunks] == [521] * 5
        assert fitted == chunks[:2]
        # The real count fits too. At four characters a token, all five would have.
        assert 200 + sum(len(real.encode_ordinary(c.text)) + 50 for c in fitted) <= 1400
        assert 200 + sum(len(c.text) // 4 + 50 for c in chunks) <= 1400
        unreachable.assert_called_once_with("cl100k_base")

    def test_fit_to_budget_truncates_by_bytes_without_tiktoken_vocabulary(
        self, provider: Any
    ) -> None:
        """A first passage too long for the budget is cut to its byte allowance."""
        import tiktoken

        from chatty.rag.litkit_provider import RetrievedChunk

        chunk = RetrievedChunk(1, MEASUREMENTS * 100, "Paper")
        with patch.object(tiktoken, "get_encoding", side_effect=ConnectionError("unreachable")):
            (fitted,) = provider._fit_to_budget([chunk], 394)

        # 394 - 200 formatting - 50 source header leaves 144 bytes: 141 before "...",
        # eight 17-byte measurements and "7.3 ", whose next byte starts "±".
        assert fitted.text == MEASUREMENTS * 8 + "7.3..."
        assert len(fitted.text.encode()) <= 144

    def test_special_token_text_counted_as_ordinary_text(self, provider: Any) -> None:
        """Text containing <|endoftext|> reaches the endpoint as text, so tiktoken counts it."""
        from chatty.core.tokenizer import encoding

        enc = encoding(None)
        assert enc is not None
        text = "<|endoftext|> " + MEASUREMENTS * 100
        tokens = provider._estimate_tokens(text)
        assert tokens == len(enc.encode_ordinary(text))
        assert tokens > 2 * (len(text) // 4)
        truncated = provider._truncate_to_tokens(text, 10)
        assert truncated.startswith("<|endoftext|>") and truncated.endswith("...")
        assert len(enc.encode_ordinary(truncated)) <= 10

    def test_fit_to_budget_keeps_first_ranked_copy_of_text(self, provider: Any) -> None:
        from chatty.rag.litkit_provider import RetrievedChunk

        first = RetrievedChunk(8, "Same excerpt", "First source")
        duplicate = RetrievedChunk(1, "Same  excerpt", "Duplicate source")
        second = RetrievedChunk(4, "Another excerpt", "Second source")

        assert provider._fit_to_budget([first, duplicate, second], 1000) == [first, second]

    def test_fit_to_budget_truncates_when_needed(self, provider: Any) -> None:
        """_fit_to_budget truncates chunks list when budget exceeded."""
        from chatty.rag.litkit_provider import RetrievedChunk

        # Create chunks with substantial text
        chunks = [
            RetrievedChunk(
                chunk_id=i,
                text="A" * 1000,  # ~250 tokens each
                paper_title=f"Paper {i}",
            )
            for i in range(10)
        ]
        # Small budget should only fit a few chunks
        result = provider._fit_to_budget(chunks, 500)
        assert len(result) < 10

    def test_estimate_tokens_with_tiktoken(self, provider: Any) -> None:
        """_estimate_tokens uses tiktoken when available."""
        # tiktoken should be available in test environment
        tokens = provider._estimate_tokens("Hello, world!")
        assert isinstance(tokens, int)
        assert tokens > 0
        assert tokens < 100  # Should be small for short text

    def test_estimate_tokens_without_tiktoken_counts_bytes(self, provider: Any) -> None:
        """Without tiktoken installed, _estimate_tokens counts UTF-8 bytes."""
        with patch.dict("sys.modules", {"tiktoken": None}):
            # Force ImportError for tiktoken
            assert provider._estimate_tokens(MEASUREMENTS) == 17

    @pytest.mark.parametrize("error", [ConnectionError("unreachable"), ValueError("hash mismatch")])
    def test_estimate_tokens_offline_counts_bytes(self, provider: Any, error: Exception) -> None:
        """When tiktoken can't load its vocabulary, _estimate_tokens counts UTF-8 bytes."""
        import tiktoken

        from chatty.rag.models import is_offline_mode

        # 16 ASCII characters, "±" in two bytes and six CJK characters in three each.
        text = "Kd 3.2 nM ± 0.4; 表皮生长因子"
        assert not is_offline_mode()
        with patch.object(tiktoken, "get_encoding", side_effect=error):
            assert provider._estimate_tokens(text) == 16 + 2 + 6 * 3

    def test_truncate_to_tokens(self, provider: Any) -> None:
        """_truncate_to_tokens truncates text to fit token budget."""
        long_text = "This is a very long text. " * 100
        truncated = provider._truncate_to_tokens(long_text, 10)
        assert len(truncated) < len(long_text)
        assert truncated.endswith("...")

    @pytest.mark.parametrize("error", [ConnectionError("unreachable"), ValueError("hash mismatch")])
    def test_truncate_to_tokens_offline_keeps_bytes(self, provider: Any, error: Exception) -> None:
        """Without the vocabulary, truncation keeps whole characters within the byte allowance."""
        import tiktoken

        text = "表皮生长因子" * 50  # three bytes a character
        with patch.object(tiktoken, "get_encoding", side_effect=error):
            assert provider._truncate_to_tokens(text, 10) == "表皮..."
            assert provider._truncate_to_tokens(text, 900) == text

    def test_conversation_count_is_the_smaller_upper_bound(self, provider: Any) -> None:
        """The endpoint's count also covers the last turn's passages, which history doesn't keep."""
        conversation = Conversation(model="gpt-4")
        conversation.add_user_message("Question")
        conversation.add_assistant_message("Answer")
        history = provider._estimate_conversation_tokens(conversation)

        conversation.server_reported_tokens = history + 3000
        assert provider._estimate_conversation_tokens(conversation) == history
        conversation.server_reported_tokens = history - 1
        assert provider._estimate_conversation_tokens(conversation) == history - 1

    def test_truncate_to_tokens_short_text(self, provider: Any) -> None:
        """_truncate_to_tokens returns original text if under budget."""
        short_text = "Hello"
        truncated = provider._truncate_to_tokens(short_text, 100)
        assert truncated == short_text


class TestLitkitProviderFormatting:
    """Tests for context formatting and metadata building."""

    @pytest.fixture
    def provider(self, tmp_path: Path) -> Any:
        """Create a LitkitProvider for testing."""
        (tmp_path / "indices").mkdir()
        (tmp_path / "indices" / "papers.faiss").touch()
        (tmp_path / "indices" / "chunks.faiss").touch()
        (tmp_path / "sqlite").mkdir()
        (tmp_path / "sqlite" / "litkit.sqlite3").touch()

        with patch("chatty.rag.litkit_provider.LitkitProvider._check_litkit_installed"):
            from chatty.rag.litkit_provider import LitkitProvider

            return LitkitProvider(workspace=tmp_path)

    def test_format_context_empty(self, provider: Any) -> None:
        """_format_context returns empty string for empty chunks."""
        result = provider._format_context([], turn=1)
        assert result == ""

    def test_format_context_with_chunks(self, provider: Any) -> None:
        """_format_context formats chunks with source info."""
        from chatty.rag.litkit_provider import RetrievedChunk

        chunks = [
            RetrievedChunk(
                chunk_id=1,
                text="Test content about HIV.",
                paper_title="Paper A",
                pmid="12345",
            ),
            RetrievedChunk(
                chunk_id=2,
                text="More content about treatments.",
                paper_title="Paper B",
                pmcid="PMC67890",
            ),
        ]
        result = provider._format_context(chunks, turn=1)

        # Uses [T.N] format where T is turn number
        assert "[1.1] Paper A (PMID: 12345)" in result
        assert "Test content about HIV." in result
        assert "[1.2] Paper B (PMCID: PMC67890)" in result
        assert "More content about treatments." in result
        assert "[T.N]" in result  # Citation format explanation

    def test_build_metadata(self, provider: Any) -> None:
        """_build_metadata creates RAGMetadata with RAGSource objects."""
        from chatty.rag.litkit_provider import RetrievedChunk

        chunks = [
            RetrievedChunk(
                chunk_id=1,
                text="Short text",
                paper_title="Paper A",
                pmid="12345",
            ),
        ]
        metadata = provider._build_metadata(chunks, total_chunks=5, retrieval_time_s=1.2)

        assert isinstance(metadata, RAGMetadata)
        assert len(metadata.sources) == 1
        assert isinstance(metadata.sources[0], RAGSource)
        assert metadata.sources[0].title == "Paper A"
        assert metadata.sources[0].pmid == "12345"
        assert metadata.sources[0].score is None
        assert metadata.sources[0].snippet == "Short text"
        assert metadata.retrieval_time_s == 1.2
        assert metadata.chunk_count == 5

    def test_pdf_source_location(self, provider: Any) -> None:
        from chatty.rag.litkit_provider import RetrievedChunk

        chunk = RetrievedChunk(
            2, "Level the base.", "Gauge setup", source_path="north/gauge.pdf", page=2
        )
        assert "[3.1] Gauge setup · north/gauge.pdf, p. 2" in provider._format_context(
            [chunk], turn=3
        )
        (source,) = provider._build_metadata([chunk], total_chunks=1, retrieval_time_s=0.1).sources
        assert (source.source_path, source.page) == ("north/gauge.pdf", 2)

    def test_build_metadata_truncates_long_snippets(self, provider: Any) -> None:
        """_build_metadata truncates long snippets in metadata."""
        from chatty.rag.litkit_provider import RetrievedChunk

        chunks = [
            RetrievedChunk(
                chunk_id=1,
                text="A" * 500,  # Long text
                paper_title="Paper A",
            ),
        ]
        metadata = provider._build_metadata(chunks, total_chunks=1, retrieval_time_s=0.5)

        assert len(metadata.sources[0].snippet) <= 203  # 200 + "..."

    def test_build_metadata_with_pmcid(self, provider: Any) -> None:
        """_build_metadata includes PMCID in RAGSource."""
        from chatty.rag.litkit_provider import RetrievedChunk

        chunks = [
            RetrievedChunk(
                chunk_id=1,
                text="Some text",
                paper_title="Paper B",
                pmcid="PMC12345",
            ),
        ]
        metadata = provider._build_metadata(chunks, total_chunks=1, retrieval_time_s=0.3)

        assert metadata.sources[0].pmcid == "PMC12345"
        assert metadata.sources[0].pmid is None


class TestLitkitProviderAugment:
    """Tests for the async augment method."""

    @pytest.fixture
    def provider(self, tmp_path: Path) -> Any:
        """Create a LitkitProvider for testing."""
        (tmp_path / "indices").mkdir()
        (tmp_path / "indices" / "papers.faiss").touch()
        (tmp_path / "indices" / "chunks.faiss").touch()
        (tmp_path / "sqlite").mkdir()
        (tmp_path / "sqlite" / "litkit.sqlite3").touch()

        with patch("chatty.rag.litkit_provider.LitkitProvider._check_litkit_installed"):
            from chatty.rag.litkit_provider import LitkitProvider

            return LitkitProvider(workspace=tmp_path)

    @pytest.fixture
    def conversation(self) -> Conversation:
        """Create a conversation for testing."""
        conv = Conversation(model="gpt-4")
        conv.add_system_message("You are a helpful assistant.")
        conv.add_user_message("Previous question")
        conv.add_assistant_message("Previous answer")
        return conv

    @pytest.mark.asyncio
    async def test_augment_no_chunks_found(self, provider: Any, conversation: Conversation) -> None:
        """augment returns original messages when no chunks found."""
        with patch.object(provider, "_retrieve_chunks", return_value=([], [])):
            messages, metadata = await provider.augment(conversation, "new question")

        # Should have original messages plus new user message
        assert len(messages) == len(conversation.messages) + 1
        assert messages[-1].role == "user"
        assert messages[-1].content == "new question"
        assert metadata.sources == []
        # Should still have retrieval time even with no results
        assert metadata.retrieval_time_s >= 0

    @pytest.mark.asyncio
    async def test_augment_with_chunks(self, provider: Any, conversation: Conversation) -> None:
        """augment injects context into user message."""
        from chatty.rag.litkit_provider import RetrievedChunk

        chunks = [
            RetrievedChunk(
                chunk_id=1,
                text="Relevant content",
                paper_title="Paper A",
                pmid="12345",
            ),
        ]
        with (
            patch.object(provider, "_retrieve_chunks", return_value=(chunks, [100])),
            patch.object(provider, "_fit_to_budget", return_value=chunks),
        ):
            messages, metadata = await provider.augment(conversation, "new question")

        # User message should contain context
        assert len(messages) == len(conversation.messages) + 1
        assert messages[-1].role == "user"
        assert "Relevant content" in messages[-1].content
        assert "Question: new question" in messages[-1].content
        assert len(metadata.sources) == 1
        # Check RAGSource structure
        assert isinstance(metadata.sources[0], RAGSource)
        assert metadata.sources[0].title == "Paper A"
        assert metadata.sources[0].pmid == "12345"
        assert metadata.retrieval_time_s >= 0
        assert metadata.chunk_count == 1

    @pytest.mark.asyncio
    async def test_augment_respects_token_budget(
        self, provider: Any, conversation: Conversation
    ) -> None:
        """augment calls _fit_to_budget with calculated available tokens."""
        from chatty.rag.litkit_provider import RetrievedChunk

        chunks = [
            RetrievedChunk(
                chunk_id=1,
                text="Content",
                paper_title="Paper",
            ),
        ]

        fit_called_with: list[tuple[Any, ...]] = []

        def mock_fit(chunks_arg: list[Any], available: int) -> list[Any]:
            fit_called_with.append((chunks_arg, available))
            return chunks_arg

        with (
            patch.object(provider, "_retrieve_chunks", return_value=(chunks, [100])),
            patch.object(provider, "_fit_to_budget", side_effect=mock_fit),
        ):
            await provider.augment(conversation, "question")

        assert len(fit_called_with) == 1
        # Should have calculated available budget based on conversation state
        assert fit_called_with[0][1] > 0

    @pytest.mark.asyncio
    async def test_augment_fits_small_window_without_tiktoken_vocabulary(
        self, provider: Any
    ) -> None:
        """Offline, dense passages and the conversation are sized by bytes and leave the reply room."""
        import tiktoken

        from chatty.rag.litkit_provider import RetrievedChunk
        from chatty.rag.models import is_offline_mode

        real = tiktoken.get_encoding("cl100k_base")
        conversation = Conversation(model="gpt-4", context_window=4096)
        conversation.add_system_message("You are a helpful assistant.")
        conversation.add_user_message("Which concentrations were measured?")
        conversation.add_assistant_message(MEASUREMENTS * 10)  # streamed, so no usage
        chunks = [
            RetrievedChunk(i, f"Passage {i}. " + MEASUREMENTS * 30, f"Paper {i}") for i in range(8)
        ]
        response_buffer = 2000
        room = conversation.context_window - response_buffer
        # Every passage would overflow the window, though four characters a token fits them all.
        assert sum(len(real.encode_ordinary(c.text)) for c in chunks) > room
        assert sum(len(c.text) // 4 + 50 for c in chunks) + 200 < room - 200

        assert not is_offline_mode()
        with (
            patch.object(tiktoken, "get_encoding", side_effect=ConnectionError("unreachable")),
            patch.object(provider, "_retrieve_chunks", return_value=(chunks, [100])),
        ):
            messages, metadata = await provider.augment(conversation, "And the variance?")

        # 4096 - 2000 - 245 conversation bytes leaves 1851: 200 + 2 * (521 + 50) fits.
        assert len(metadata.sources) == 2
        assert sum(len(real.encode_ordinary(m.content)) + 4 for m in messages) <= room

    @pytest.mark.parametrize("reported", [False, True], ids=["byte-count", "endpoint-count"])
    @pytest.mark.asyncio
    async def test_augment_offline_long_conversation_fits_by_endpoint_count(
        self, provider: Any, reported: bool
    ) -> None:
        """Offline, the endpoint's count leaves room for passages that a byte count doesn't."""
        import tiktoken

        from chatty.rag.litkit_provider import RetrievedChunk

        real = tiktoken.get_encoding("cl100k_base")
        reply = "Binding was weak at low concentrations and saturated above one micromolar. " * 40
        conversation = Conversation(model="gpt-4", context_window=8192)
        conversation.add_system_message("You are a helpful assistant.")
        for i in range(4):
            conversation.add_user_message(f"Question {i}?")
            conversation.add_assistant_message(reply)
        history = sum(len(real.encode_ordinary(m.content)) + 4 for m in conversation.messages)
        # Four replies in bytes fill the window less the reply's reserve.
        assert sum(len(m.content.encode()) + 4 for m in conversation.messages) > 8192 - 2000
        if reported:
            # The last request's count, which also covered that turn's passages
            conversation.server_reported_tokens = history + 1500
        chunks = [RetrievedChunk(i, f"Passage {i}. " + reply[:300], f"Paper {i}") for i in range(4)]

        with (
            patch.object(tiktoken, "get_encoding", side_effect=ConnectionError("unreachable")),
            patch.object(provider, "_retrieve_chunks", return_value=(chunks, [100])),
        ):
            messages, metadata = await provider.augment(conversation, "And at high ones?")

        assert len(metadata.sources) == (4 if reported else 0)
        assert metadata.none_fit is not reported
        assert ("Passage 0." in messages[-1].content) is reported


class TestLitkitProviderRewriter:
    """Tests for LitkitProvider query rewriting integration."""

    @pytest.fixture
    def provider(self, tmp_path: Path) -> Any:
        """Create a LitkitProvider for testing."""
        (tmp_path / "indices").mkdir()
        (tmp_path / "indices" / "papers.faiss").touch()
        (tmp_path / "indices" / "chunks.faiss").touch()
        (tmp_path / "sqlite").mkdir()
        (tmp_path / "sqlite" / "litkit.sqlite3").touch()

        with patch("chatty.rag.litkit_provider.LitkitProvider._check_litkit_installed"):
            from chatty.rag.litkit_provider import LitkitProvider

            return LitkitProvider(workspace=tmp_path, rewrite_enabled=True)

    @pytest.fixture
    def provider_rewrite_disabled(self, tmp_path: Path) -> Any:
        """Create a LitkitProvider with rewriting disabled."""
        (tmp_path / "indices").mkdir()
        (tmp_path / "indices" / "papers.faiss").touch()
        (tmp_path / "indices" / "chunks.faiss").touch()
        (tmp_path / "sqlite").mkdir()
        (tmp_path / "sqlite" / "litkit.sqlite3").touch()

        with patch("chatty.rag.litkit_provider.LitkitProvider._check_litkit_installed"):
            from chatty.rag.litkit_provider import LitkitProvider

            return LitkitProvider(workspace=tmp_path, rewrite_enabled=False)

    @pytest.fixture
    def conversation(self) -> Conversation:
        """Create a conversation with history for testing."""
        conv = Conversation(model="gpt-4")
        conv.add_system_message("You are a helpful assistant.")
        conv.add_user_message("Tell me about HIV treatments")
        conv.add_assistant_message("HIV treatments include various antiretroviral drugs...")
        return conv

    @pytest.mark.asyncio
    @pytest.mark.parametrize("with_client", [True, False])
    async def test_topic_change_refreshes_shortlist_for_next_followup(
        self, provider: Any, with_client: bool
    ) -> None:
        from chatty.client.openai_client import AssistantMessage, OpenAIClient

        conversation = Conversation()
        first = "Describe solar eclipses"
        switch = "How does a microscope work?"
        followup = "What are its limitations?"
        rewritten = "What are the limitations of a microscope?"
        client = MagicMock(spec=OpenAIClient) if with_client else None
        if client:
            client.chat = AsyncMock(return_value=AssistantMessage(content=rewritten))

        with patch.object(
            provider, "_retrieve_chunks", side_effect=[([], [10]), ([], [20]), ([], [20])]
        ) as retrieve:
            await provider.augment(conversation, first, client)
            conversation.add_user_message(first)
            conversation.add_assistant_message("The Moon blocks the Sun.")
            _, fresh = await provider.augment(conversation, switch, client)
            assert fresh.query_mode == "NEW_TOPIC"
            assert fresh.rewritten_query is None
            if client:
                client.chat.assert_not_awaited()

            conversation.add_user_message(switch)
            conversation.add_assistant_message("A microscope uses lenses.")
            _, continuation = await provider.augment(conversation, followup, client)

        assert continuation.query_mode == "FOLLOWUP"
        assert retrieve.call_args_list == [
            call(first, None),
            call(switch, None),
            call(rewritten if with_client else followup, [20]),
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("citation", "expected_ids"),
        [("[2.1]", [20]), ("[1.1]", None), ("[1.1, 2.1] and [2.2]", None)],
    )
    async def test_citation_uses_only_a_matching_shortlist(
        self, provider: Any, citation: str, expected_ids: list[int] | None
    ) -> None:
        from chatty.rag.litkit_provider import RetrievedChunk

        conversation = Conversation()
        first = RetrievedChunk(1, "The Moon blocks the Sun.", "Eclipses")
        second = RetrievedChunk(2, "Microscopes use lenses.", "Microscopy")
        with patch.object(
            provider, "_retrieve_chunks", side_effect=[([first], [10]), ([second], [20]), ([], [])]
        ) as retrieve:
            for question in ["Describe solar eclipses", "How does a microscope work?"]:
                _, result = await provider.augment(conversation, question)
                conversation.add_user_message(question)
                conversation.add_assistant_message(
                    result.sources[0].snippet, citation_turn=result.turn_number
                )
            followup = f"Summarize {citation}"
            _, result = await provider.augment(conversation, followup)

        assert result.query_mode == "REFERENCE"
        assert retrieve.call_args == call(followup, expected_ids)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("has_chunks", [False, True], ids=["no-chunks", "no-budget"])
    async def test_no_sources_preserves_last_cited_shortlist(
        self, provider: Any, has_chunks: bool
    ) -> None:
        from chatty.rag.litkit_provider import RetrievedChunk

        conversation = Conversation()
        chunks = [RetrievedChunk(1, "A microscope uses lenses.", "Optics")]
        with patch.object(
            provider,
            "_retrieve_chunks",
            side_effect=[(chunks, [10, 20]), (chunks if has_chunks else [], [20, 10]), ([], [])],
        ) as retrieve:
            question = "Describe microscopes"
            _, result = await provider.augment(conversation, question)
            conversation.add_user_message(question)
            conversation.add_assistant_message(
                "See Optics [1.1].", citation_turn=result.turn_number
            )
            conversation.context_window = 1
            _, empty = await provider.augment(conversation, "What are its limitations?")
            assert not empty.sources
            conversation.add_user_message("What are its limitations?")
            conversation.add_assistant_message("No sources found.")
            await provider.augment(conversation, "Summarize [1.1]")

        assert retrieve.call_args == call("Summarize [1.1]", [10, 20])

    @pytest.mark.asyncio
    async def test_paper_reference_skips_a_shortlist_that_produced_no_sources(
        self, provider: Any
    ) -> None:
        from chatty.rag.litkit_provider import RetrievedChunk

        conversation = Conversation()
        chunks = [RetrievedChunk(1, "A solar eclipse.", "Optics")]
        with patch.object(
            provider, "_retrieve_chunks", side_effect=[(chunks, [10]), ([], [20]), ([], [])]
        ) as retrieve:
            _, eclipse = await provider.augment(conversation, "Describe solar eclipses")
            conversation.add_user_message("Describe solar eclipses")
            conversation.add_assistant_message("Optics [1.1]", citation_turn=eclipse.turn_number)
            await provider.augment(conversation, "Describe microscopes")
            conversation.add_user_message("Describe microscopes")
            conversation.add_assistant_message("No sources found.")
            await provider.augment(conversation, "What does paper 1 say?")

        assert retrieve.call_args == call("What does paper 1 say?", None)

    @pytest.mark.asyncio
    async def test_augment_rewrites_short_query(
        self, provider: Any, conversation: Conversation
    ) -> None:
        """augment() rewrites short follow-up queries when client provided."""
        from chatty.client.openai_client import AssistantMessage, OpenAIClient

        # Use spec=OpenAIClient so isinstance check passes
        client = MagicMock(spec=OpenAIClient)
        client.chat = AsyncMock(
            return_value=AssistantMessage(content="What are the side effects of HIV treatments?")
        )

        with patch.object(provider, "_retrieve_chunks", return_value=([], [])) as mock_retrieve:
            await provider.augment(conversation, "What about side effects?", client=client)

            # Rewriter should have been called (client.chat was called)
            client.chat.assert_called_once()
            # Retrieval should use rewritten query (with None for reuse_paper_ids)
            mock_retrieve.assert_called_once()
            call_args = mock_retrieve.call_args
            assert call_args[0][0] == "What are the side effects of HIV treatments?"

    @pytest.mark.asyncio
    async def test_augment_skips_rewrite_without_client(
        self, provider: Any, conversation: Conversation
    ) -> None:
        """augment() skips rewriting when no client provided."""
        with patch.object(provider, "_retrieve_chunks", return_value=([], [])) as mock_retrieve:
            await provider.augment(conversation, "What about side effects?")

            # Retrieval should use original query (no rewriting)
            mock_retrieve.assert_called_once()
            call_args = mock_retrieve.call_args
            assert call_args[0][0] == "What about side effects?"

    @pytest.mark.asyncio
    async def test_augment_skips_rewrite_for_long_query(
        self, provider: Any, conversation: Conversation
    ) -> None:
        """augment() skips rewriting for long queries."""
        from chatty.client.openai_client import OpenAIClient

        client = MagicMock(spec=OpenAIClient)
        client.chat = AsyncMock()

        long_query = "What about its limitations? " + "x" * 900

        with patch.object(provider, "_retrieve_chunks", return_value=([], [])) as mock_retrieve:
            await provider.augment(conversation, long_query, client=client)

            # Rewriter should NOT have been called
            client.chat.assert_not_called()
            # Retrieval should use original query
            mock_retrieve.assert_called_once()
            call_args = mock_retrieve.call_args
            assert call_args[0][0] == long_query

    @pytest.mark.asyncio
    async def test_augment_skips_rewrite_when_disabled(
        self, provider_rewrite_disabled: Any, conversation: Conversation
    ) -> None:
        """augment() skips rewriting when rewrite_enabled=False."""
        from chatty.client.openai_client import OpenAIClient

        client = MagicMock(spec=OpenAIClient)
        client.chat = AsyncMock()

        with patch.object(
            provider_rewrite_disabled, "_retrieve_chunks", return_value=([], [])
        ) as mock_retrieve:
            await provider_rewrite_disabled.augment(conversation, "What about it?", client=client)

            # Rewriter should NOT have been called
            client.chat.assert_not_called()
            # Retrieval should use original query
            mock_retrieve.assert_called_once()
            call_args = mock_retrieve.call_args
            assert call_args[0][0] == "What about it?"

    @pytest.mark.asyncio
    async def test_augment_falls_back_on_rewrite_error(
        self, provider: Any, conversation: Conversation
    ) -> None:
        """augment() uses original query if rewriting fails."""
        from chatty.client.openai_client import OpenAIClient

        # Use spec=OpenAIClient so isinstance check passes
        client = MagicMock(spec=OpenAIClient)
        client.chat = AsyncMock(side_effect=Exception("LLM error"))

        with patch.object(provider, "_retrieve_chunks", return_value=([], [])) as mock_retrieve:
            await provider.augment(conversation, "What about it?", client=client)

            # Rewriter was called but failed
            client.chat.assert_called_once()
            # Retrieval should use original query (fallback)
            mock_retrieve.assert_called_once()
            call_args = mock_retrieve.call_args
            assert call_args[0][0] == "What about it?"

    def test_init_with_rewrite_enabled(self, tmp_path: Path) -> None:
        """LitkitProvider accepts rewrite_enabled parameter."""
        (tmp_path / "indices").mkdir()
        (tmp_path / "indices" / "papers.faiss").touch()
        (tmp_path / "indices" / "chunks.faiss").touch()
        (tmp_path / "sqlite").mkdir()
        (tmp_path / "sqlite" / "litkit.sqlite3").touch()

        with patch("chatty.rag.litkit_provider.LitkitProvider._check_litkit_installed"):
            from chatty.rag.litkit_provider import LitkitProvider

            provider = LitkitProvider(workspace=tmp_path, rewrite_enabled=True)
            assert provider._rewriter.enabled is True

            provider_disabled = LitkitProvider(workspace=tmp_path, rewrite_enabled=False)
            assert provider_disabled._rewriter.enabled is False


class TestLitkitProviderReranking:
    """Tests for LitkitProvider LLM reranking functionality."""

    @pytest.fixture
    def provider(self, tmp_path: Path) -> Any:
        """Create a LitkitProvider for testing."""
        (tmp_path / "indices").mkdir()
        (tmp_path / "indices" / "papers.faiss").touch()
        (tmp_path / "indices" / "chunks.faiss").touch()
        (tmp_path / "sqlite").mkdir()
        (tmp_path / "sqlite" / "litkit.sqlite3").touch()

        with patch("chatty.rag.litkit_provider.LitkitProvider._check_litkit_installed"):
            from chatty.rag.litkit_provider import LitkitProvider

            return LitkitProvider(workspace=tmp_path, rerank=True, rerank_top_n=5)

    @pytest.fixture
    def provider_rerank_disabled(self, tmp_path: Path) -> Any:
        """Create a LitkitProvider with reranking disabled."""
        (tmp_path / "indices").mkdir()
        (tmp_path / "indices" / "papers.faiss").touch()
        (tmp_path / "indices" / "chunks.faiss").touch()
        (tmp_path / "sqlite").mkdir()
        (tmp_path / "sqlite" / "litkit.sqlite3").touch()

        with patch("chatty.rag.litkit_provider.LitkitProvider._check_litkit_installed"):
            from chatty.rag.litkit_provider import LitkitProvider

            return LitkitProvider(workspace=tmp_path, rerank=False)

    def test_parse_rerank_scores_valid_json(self, provider: Any) -> None:
        """_parse_rerank_scores parses valid JSON array."""
        scores = provider._parse_rerank_scores("[5, 4, 3, 2, 1]", 5)
        assert scores == [5, 4, 3, 2, 1]

    def test_parse_rerank_scores_with_whitespace(self, provider: Any) -> None:
        """_parse_rerank_scores handles whitespace in response."""
        scores = provider._parse_rerank_scores("  [5, 4, 3]  \n", 3)
        assert scores == [5, 4, 3]

    def test_parse_rerank_scores_with_markdown_fence(self, provider: Any) -> None:
        """_parse_rerank_scores strips markdown code fences."""
        response = "```json\n[5, 4, 3]\n```"
        scores = provider._parse_rerank_scores(response, 3)
        assert scores == [5, 4, 3]

    def test_parse_rerank_scores_clamps_values(self, provider: Any) -> None:
        """_parse_rerank_scores clamps scores to 1-5 range."""
        scores = provider._parse_rerank_scores("[10, 0, -5, 3]", 4)
        assert scores == [5, 1, 1, 3]  # 10->5, 0->1, -5->1

    def test_parse_rerank_scores_fills_missing(self, provider: Any) -> None:
        """_parse_rerank_scores fills missing scores with default (3)."""
        scores = provider._parse_rerank_scores("[5, 4]", 5)
        assert scores == [5, 4, 3, 3, 3]

    def test_parse_rerank_scores_handles_invalid_entries(self, provider: Any) -> None:
        """_parse_rerank_scores replaces invalid entries with default."""
        scores = provider._parse_rerank_scores('[5, "bad", null, 2]', 4)
        assert scores == [5, 3, 3, 2]

    def test_parse_rerank_scores_invalid_json_raises(self, provider: Any) -> None:
        """_parse_rerank_scores raises ValueError for invalid JSON."""
        with pytest.raises(ValueError, match="Invalid JSON"):
            provider._parse_rerank_scores("not json", 3)

    def test_parse_rerank_scores_non_array_raises(self, provider: Any) -> None:
        """_parse_rerank_scores raises ValueError for non-array JSON."""
        with pytest.raises(ValueError, match="Expected JSON array"):
            provider._parse_rerank_scores('{"scores": [1,2,3]}', 3)

    @pytest.mark.asyncio
    async def test_rerank_chunks_empty_list(self, provider: Any) -> None:
        """_rerank_chunks returns empty list for empty input."""
        client = MagicMock()
        result = await provider._rerank_chunks("query", [], client, top_n=5)
        assert result == []

    @pytest.mark.asyncio
    async def test_rerank_chunks_fewer_than_top_n(self, provider: Any) -> None:
        """_rerank_chunks returns all chunks if fewer than top_n."""
        from chatty.rag.litkit_provider import RetrievedChunk

        chunks = [
            RetrievedChunk(chunk_id=1, text="Chunk 1", paper_title="Paper"),
            RetrievedChunk(chunk_id=2, text="Chunk 2", paper_title="Paper"),
        ]
        client = MagicMock()
        # Should not call client.chat since chunks < top_n
        result = await provider._rerank_chunks("query", chunks, client, top_n=5)
        assert len(result) == 2
        client.chat.assert_not_called()

    @pytest.mark.asyncio
    async def test_rerank_chunks_sorts_by_score(self, provider: Any) -> None:
        """_rerank_chunks sorts chunks by LLM-assigned scores."""
        from chatty.client.openai_client import AssistantMessage, OpenAIClient
        from chatty.rag.litkit_provider import RetrievedChunk

        chunks = [
            RetrievedChunk(chunk_id=1, text="Chunk 1", paper_title="P1"),
            RetrievedChunk(chunk_id=2, text="Chunk 2", paper_title="P2"),
            RetrievedChunk(chunk_id=3, text="Chunk 3", paper_title="P3"),
            RetrievedChunk(chunk_id=4, text="Chunk 4", paper_title="P4"),
            RetrievedChunk(chunk_id=5, text="Chunk 5", paper_title="P5"),
            RetrievedChunk(chunk_id=6, text="Chunk 6", paper_title="P6"),
        ]

        # LLM scores: chunk 3 is best (5), chunk 1 is worst (1)
        client = MagicMock(spec=OpenAIClient)
        client.chat = AsyncMock(return_value=AssistantMessage(content="[1, 2, 5, 3, 4, 2]"))

        result = await provider._rerank_chunks("query", chunks, client, top_n=3)

        # Should return top 3 by LLM score: chunk 3 (5), chunk 5 (4), chunk 4 (3)
        assert len(result) == 3
        assert result[0].chunk_id == 3  # Score 5
        assert result[1].chunk_id == 5  # Score 4
        assert result[2].chunk_id == 4  # Score 3

    @pytest.mark.asyncio
    async def test_rerank_chunks_fallback_on_error(self, provider: Any) -> None:
        """_rerank_chunks falls back to original order on LLM error."""
        from chatty.client.openai_client import OpenAIClient
        from chatty.rag.litkit_provider import RetrievedChunk

        chunks = [
            RetrievedChunk(chunk_id=1, text="Chunk 1", paper_title="P1"),
            RetrievedChunk(chunk_id=2, text="Chunk 2", paper_title="P2"),
            RetrievedChunk(chunk_id=3, text="Chunk 3", paper_title="P3"),
            RetrievedChunk(chunk_id=4, text="Chunk 4", paper_title="P4"),
        ]

        client = MagicMock(spec=OpenAIClient)
        client.chat = AsyncMock(side_effect=Exception("LLM error"))

        result = await provider._rerank_chunks("query", chunks, client, top_n=2)

        # Should return first 2 chunks (fallback to original order)
        assert len(result) == 2
        assert result[0].chunk_id == 1
        assert result[1].chunk_id == 2

    @pytest.mark.asyncio
    async def test_rerank_chunks_fallback_on_parse_error(self, provider: Any) -> None:
        """_rerank_chunks falls back on JSON parse error."""
        from chatty.client.openai_client import AssistantMessage, OpenAIClient
        from chatty.rag.litkit_provider import RetrievedChunk

        chunks = [
            RetrievedChunk(chunk_id=1, text="Chunk 1", paper_title="P1"),
            RetrievedChunk(chunk_id=2, text="Chunk 2", paper_title="P2"),
            RetrievedChunk(chunk_id=3, text="Chunk 3", paper_title="P3"),
        ]

        client = MagicMock(spec=OpenAIClient)
        client.chat = AsyncMock(return_value=AssistantMessage(content="invalid json response"))

        result = await provider._rerank_chunks("query", chunks, client, top_n=2)

        # Should return first 2 chunks (fallback)
        assert len(result) == 2
        assert result[0].chunk_id == 1
        assert result[1].chunk_id == 2

    def test_init_with_rerank_enabled(self, tmp_path: Path) -> None:
        """LitkitProvider accepts rerank and rerank_top_n parameters."""
        (tmp_path / "indices").mkdir()
        (tmp_path / "indices" / "papers.faiss").touch()
        (tmp_path / "indices" / "chunks.faiss").touch()
        (tmp_path / "sqlite").mkdir()
        (tmp_path / "sqlite" / "litkit.sqlite3").touch()

        with patch("chatty.rag.litkit_provider.LitkitProvider._check_litkit_installed"):
            from chatty.rag.litkit_provider import LitkitProvider

            provider = LitkitProvider(workspace=tmp_path, rerank=True, rerank_top_n=15)
            assert provider._rerank is True
            assert provider._rerank_top_n == 15

            provider_disabled = LitkitProvider(workspace=tmp_path, rerank=False)
            assert provider_disabled._rerank is False

    @pytest.mark.asyncio
    async def test_augment_fits_reranked_chunks_in_citation_order(self, provider: Any) -> None:
        from chatty.client.openai_client import AssistantMessage, OpenAIClient
        from chatty.rag.litkit_provider import RetrievedChunk

        @dataclass
        class ScoredChunk(RetrievedChunk):
            # A conflicting retrieval score exposes any second sort during budget fitting.
            score: float = 0.0

        chunks = [ScoredChunk(i, f"Excerpt {i}", f"Paper {i}", score=1 / i) for i in range(1, 7)]
        client = MagicMock(spec=OpenAIClient)
        client.chat = AsyncMock(return_value=AssistantMessage(content="[1, 3, 2, 5, 4, 2]"))
        # Space for two excerpts after the response and formatting reservations.
        conversation = Conversation(context_window=2310)
        with patch.object(provider, "_retrieve_chunks", return_value=(chunks, [100])):
            messages, metadata = await provider.augment(conversation, "test query", client=client)

        assert [source.title for source in metadata.sources] == ["Paper 4", "Paper 5"]
        assert "[1.1] Paper 4\nExcerpt 4" in messages[-1].content
        assert "[1.2] Paper 5\nExcerpt 5" in messages[-1].content
        assert "Paper 2" not in messages[-1].content

    @pytest.mark.asyncio
    async def test_augment_skips_reranking_without_client(self, provider: Any) -> None:
        """augment() skips reranking when no client provided."""
        from chatty.rag.litkit_provider import RetrievedChunk

        chunks = [RetrievedChunk(chunk_id=i, text=f"C{i}", paper_title="P") for i in range(10)]

        conversation = Conversation(model="gpt-4")
        conversation.add_system_message("System")

        with (
            patch.object(provider, "_retrieve_chunks", return_value=(chunks, [100])),
            patch.object(provider, "_rerank_chunks") as mock_rerank,
        ):
            await provider.augment(conversation, "test query", client=None)
            # _rerank_chunks should NOT have been called
            mock_rerank.assert_not_called()

    @pytest.mark.asyncio
    async def test_augment_skips_reranking_when_disabled(
        self, provider_rerank_disabled: Any
    ) -> None:
        """augment() skips reranking when rerank=False."""
        from chatty.client.openai_client import OpenAIClient
        from chatty.rag.litkit_provider import RetrievedChunk

        chunks = [RetrievedChunk(chunk_id=i, text=f"C{i}", paper_title="P") for i in range(10)]

        conversation = Conversation(model="gpt-4")
        conversation.add_system_message("System")

        client = MagicMock(spec=OpenAIClient)

        with (
            patch.object(
                provider_rerank_disabled, "_retrieve_chunks", return_value=(chunks, [100])
            ),
            patch.object(provider_rerank_disabled, "_rerank_chunks") as mock_rerank,
        ):
            await provider_rerank_disabled.augment(conversation, "test query", client=client)
            # _rerank_chunks should NOT have been called
            mock_rerank.assert_not_called()


class TestLitkitProviderMultiQuery:
    """Tests for LitkitProvider multi-query retrieval functionality."""

    @pytest.fixture
    def provider(self, tmp_path: Path) -> Any:
        """Create a LitkitProvider with multi-query enabled."""
        (tmp_path / "indices").mkdir()
        (tmp_path / "indices" / "papers.faiss").touch()
        (tmp_path / "indices" / "chunks.faiss").touch()
        (tmp_path / "sqlite").mkdir()
        (tmp_path / "sqlite" / "litkit.sqlite3").touch()

        with patch("chatty.rag.litkit_provider.LitkitProvider._check_litkit_installed"):
            from chatty.rag.litkit_provider import LitkitProvider

            return LitkitProvider(workspace=tmp_path, multi_query=True, multi_query_count=3)

    @pytest.fixture
    def provider_multi_disabled(self, tmp_path: Path) -> Any:
        """Create a LitkitProvider with multi-query disabled."""
        (tmp_path / "indices").mkdir()
        (tmp_path / "indices" / "papers.faiss").touch()
        (tmp_path / "indices" / "chunks.faiss").touch()
        (tmp_path / "sqlite").mkdir()
        (tmp_path / "sqlite" / "litkit.sqlite3").touch()

        with patch("chatty.rag.litkit_provider.LitkitProvider._check_litkit_installed"):
            from chatty.rag.litkit_provider import LitkitProvider

            return LitkitProvider(workspace=tmp_path, multi_query=False)

    def test_init_with_multi_query_enabled(self, tmp_path: Path) -> None:
        """LitkitProvider accepts multi_query and multi_query_count."""
        (tmp_path / "indices").mkdir()
        (tmp_path / "indices" / "papers.faiss").touch()
        (tmp_path / "indices" / "chunks.faiss").touch()
        (tmp_path / "sqlite").mkdir()
        (tmp_path / "sqlite" / "litkit.sqlite3").touch()

        with patch("chatty.rag.litkit_provider.LitkitProvider._check_litkit_installed"):
            from chatty.rag.litkit_provider import LitkitProvider

            provider = LitkitProvider(workspace=tmp_path, multi_query=True, multi_query_count=5)
            assert provider._multi_query is True
            assert provider._multi_query_count == 5

    @pytest.mark.asyncio
    async def test_new_topic_generates_variants_without_previous_topic(self, provider: Any) -> None:
        from chatty.client.openai_client import AssistantMessage, OpenAIClient

        conversation = Conversation()
        conversation.add_user_message("Describe lunar eclipses")
        client = MagicMock(spec=OpenAIClient)
        client.chat = AsyncMock(return_value=AssistantMessage(content='["optical instruments"]'))
        query = "Tell me about microscopes"
        with patch.object(provider, "_retrieve_chunks", return_value=([], [])) as retrieve:
            await provider.augment(conversation, query, client)

        client.chat.assert_awaited_once()
        prompt = client.chat.await_args_list[0].args[0][0].content
        assert query in prompt
        assert "lunar eclipses" not in prompt
        retrieve.assert_called_once_with(query, None, variants=["optical instruments"])

    @pytest.mark.asyncio
    async def test_followup_uses_compressed_history_for_rewrite_and_variants(
        self, provider: Any
    ) -> None:
        from chatty.client.openai_client import AssistantMessage, OpenAIClient

        conversation = Conversation()
        conversation.add_system_message("[Conversation summary]\nWe discussed optical microscopes.")
        client = MagicMock(spec=OpenAIClient)
        client.chat = AsyncMock(
            side_effect=[
                AssistantMessage(content="What limits optical microscopes?"),
                AssistantMessage(content='["optical resolution limits"]'),
            ]
        )
        with patch.object(provider, "_retrieve_chunks", return_value=([], [])):
            _, result = await provider.augment(conversation, "What are its limitations?", client)

        assert result.query_mode == "FOLLOWUP"
        assert client.chat.await_count == 2
        for request in client.chat.await_args_list:
            assert "We discussed optical microscopes." in request.args[0][0].content

    @pytest.mark.asyncio
    @pytest.mark.parametrize("history", ["reply", "summary", "summary-without-markers"])
    async def test_old_citation_reaches_rewrite_and_variant_prompts(
        self, provider: Any, history: str
    ) -> None:
        from chatty.client.openai_client import AssistantMessage, OpenAIClient

        conversation = Conversation()
        source = "The first paper was Lunar Optics [1.1]."
        long_answer = "Background material. " * 40 + source
        if history == "summary-without-markers":
            source = "The first paper was Lunar Optics."
            conversation.add_system_message(f"[Conversation summary]\n{source}", citation_turn=1)
        elif history == "summary":
            conversation.add_system_message(
                f"[Conversation summary]\n{long_answer}", citation_turn=1
            )
        else:
            conversation.add_user_message("Describe lunar eclipses")
            conversation.add_assistant_message(long_answer, citation_turn=1)
        for turn in range(2, 6):
            conversation.add_user_message(f"Question {turn}")
            conversation.add_assistant_message(f"Answer {turn}", citation_turn=turn)
        client = MagicMock(spec=OpenAIClient)
        client.chat = AsyncMock(
            side_effect=[
                AssistantMessage(content="Find the paper on lunar optics"),
                AssistantMessage(content='["optical astronomy"]'),
            ]
        )
        with patch.object(provider, "_retrieve_chunks", return_value=([], [])):
            await provider.augment(conversation, "Summarize [1.1]", client)

        assert client.chat.await_count == 2
        for request in client.chat.await_args_list:
            assert source in request.args[0][0].content

    @pytest.mark.asyncio
    async def test_grouped_comparison_includes_each_cited_reply(self, provider: Any) -> None:
        from chatty.client.openai_client import AssistantMessage, OpenAIClient

        conversation = Conversation()
        sources = []
        for turn in range(1, 9):
            source = f"Result from study {turn} [{turn}.1]."
            sources.append(source)
            conversation.add_user_message(f"Question {turn}")
            conversation.add_assistant_message(source, citation_turn=turn)
        client = MagicMock(spec=OpenAIClient)
        client.chat = AsyncMock(
            side_effect=[
                AssistantMessage(content="Compare the results of four studies"),
                AssistantMessage(content='["comparison of four studies"]'),
            ]
        )
        with patch.object(provider, "_retrieve_chunks", return_value=([], [])):
            await provider.augment(conversation, "Compare [1.1, 2.1, 3.1, 4.1]", client)

        assert client.chat.await_count == 2
        for request in client.chat.await_args_list:
            for source in sources[:4]:
                assert source in request.args[0][0].content

    @pytest.mark.parametrize("reuse", [None, [300]])
    async def test_multi_query_reuses_resources_and_merges_by_rank(
        self,
        provider: Any,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        reuse: list[int] | None,
    ) -> None:
        """Cross the worker boundary and count real per-process setup calls."""
        from chatty.client.openai_client import AssistantMessage, OpenAIClient

        package = tmp_path / "litkit"
        package.mkdir()
        (package / "__init__.py").touch()
        (package / "db.py").write_text("def connect_db(path): return None\n")
        (package / "cli.py").write_text(
            dedent("""
            import os
            from pathlib import Path
            from types import SimpleNamespace

            def record(event):
                with (Path(__file__).parent / "events").open("a") as stream:
                    print(event, file=stream)

            def get_runtime():
                record("runtime")
                cache = Path(os.environ["LITKIT_WORKSPACE"]) / "hf_cache"
                os.environ.setdefault("HF_HOME", str(cache))

            def model(name):
                expected = (Path.home() / ".cache" / "chatty-suite" / "hf_cache").resolve()
                assert Path(os.environ["HF_HOME"]).resolve() == expected

                record(name)
                return name, {}

            def deps():
                record("init")
                return SimpleNamespace(make_paper_embedder=lambda: model("paper"),
                                       make_chunk_embedder=lambda: model("chunk"))

            def shortlist_papers(query, k, *, embedder=None):
                assert embedder == "paper" or embedder is None
                record("shortlist")
                return [100] if query == "original query" else ([200, 200] if query == "duplicate" else [200])

            def search_chunks_constrained(query, paper_ids, k, *, embedder=None):
                assert embedder == "chunk" or embedder is None
                record(f"search {query} {paper_ids}")
                return ([99, 8, 5, 3, 7] if query == "original query" else [3, 6, 8, 6]), {}

            def get_chunks(conn, ids):
                return [dict(id=i, text=str(i), title="Paper") for i in ids if i != 99]
        """)
        )
        monkeypatch.setenv("PYTHONPATH", str(tmp_path))
        monkeypatch.delenv("HF_HOME", raising=False)
        client = MagicMock(spec=OpenAIClient)
        client.chat = AsyncMock(return_value=AssistantMessage(content='["variant query"]'))
        chunks, papers = await provider._multi_query_retrieve(
            "original query", Conversation(), client, reuse
        )

        assert [c.chunk_id for c in chunks] == [8, 3, 5, 6, 7]
        assert set(papers) == ({300} if reuse else {100, 200})
        events = (package / "events").read_text().splitlines()
        assert events[0] == "runtime"
        assert events.count("init") == 1
        assert events.count("paper") == (0 if reuse else 1)
        assert events.count("shortlist") == (0 if reuse else 2)
        assert events.count("chunk") == 1
        assert f"search original query {reuse or [100]}" in events
        assert f"search variant query {reuse or [200]}" in events

        if reuse is None:
            grouped = provider.retrieve_batch_with_shortlists(
                ["duplicate", "original query", "variant query"]
            )
            assert [ids for _, ids in grouped] == [[200], [100], [200]]
            assert [[c.chunk_id for c in hits] for hits, _ in grouped] == [
                [3, 6, 8],
                [8, 5, 3, 7],
                [3, 6, 8],
            ]
            batch_events = (package / "events").read_text().splitlines()[len(events) :]
            assert batch_events.count("paper") == batch_events.count("chunk") == 1

    @pytest.mark.asyncio
    async def test_multi_query_retrieve_fallback_on_error(self, provider: Any) -> None:
        """_multi_query_retrieve falls back on error."""
        from chatty.client.openai_client import OpenAIClient
        from chatty.rag.litkit_provider import RetrievedChunk

        conversation = Conversation(model="gpt-4")
        conversation.add_system_message("System")

        client = MagicMock(spec=OpenAIClient)
        client.chat = AsyncMock(side_effect=Exception("LLM error"))

        chunks = [RetrievedChunk(chunk_id=1, text="C1", paper_title="P")]

        with patch.object(provider, "_retrieve_chunks", return_value=(chunks, [100])):
            result_chunks, _ = await provider._multi_query_retrieve("query", conversation, client)

            # Should fall back to single-query result
            assert len(result_chunks) == 1

    @pytest.mark.parametrize("variants", [[], ["variant"]])
    async def test_failed_worker_retries_original_with_its_shortlist(
        self, provider: Any, variants: list[str]
    ) -> None:
        import json

        from chatty.client.openai_client import AssistantMessage, OpenAIClient
        from chatty.rag.litkit_provider import LitkitError, RetrievedChunk

        client = MagicMock(spec=OpenAIClient)
        client.chat = AsyncMock(return_value=AssistantMessage(content=json.dumps(variants)))
        original = ([RetrievedChunk(1, "Original", "Paper")], [100])
        with patch.object(
            provider, "_retrieve_chunks", side_effect=[LitkitError("variant failed"), original]
        ) as retrieve:
            assert await provider._multi_query_retrieve("query", None, client, [100]) == original
        assert retrieve.call_args_list == [
            call("query", [100], variants=variants),
            call("query", [100]),
        ]

    @pytest.mark.asyncio
    async def test_augment_uses_multi_query_when_enabled(self, provider: Any) -> None:
        """augment() uses _multi_query_retrieve when enabled and client provided."""
        from chatty.client.openai_client import AssistantMessage, OpenAIClient
        from chatty.rag.litkit_provider import RetrievedChunk

        conversation = Conversation(model="gpt-4")
        conversation.add_system_message("System")

        client = MagicMock(spec=OpenAIClient)
        client.chat = AsyncMock(return_value=AssistantMessage(content='["variant"]'))

        chunks = [RetrievedChunk(chunk_id=1, text="C1", paper_title="P")]

        with (
            patch.object(
                provider, "_multi_query_retrieve", return_value=(chunks, [100])
            ) as mock_multi,
            patch.object(provider, "_retrieve_chunks"),
        ):
            await provider.augment(conversation, "test query", client=client)
            mock_multi.assert_called_once()

    @pytest.mark.asyncio
    async def test_augment_skips_multi_query_without_client(self, provider: Any) -> None:
        """augment() skips multi-query when no client provided."""
        from chatty.rag.litkit_provider import RetrievedChunk

        conversation = Conversation(model="gpt-4")
        conversation.add_system_message("System")

        chunks = [RetrievedChunk(chunk_id=1, text="C1", paper_title="P")]

        with (
            patch.object(provider, "_multi_query_retrieve") as mock_multi,
            patch.object(provider, "_retrieve_chunks", return_value=(chunks, [100])),
        ):
            await provider.augment(conversation, "test query", client=None)
            mock_multi.assert_not_called()

    @pytest.mark.asyncio
    async def test_augment_skips_multi_query_when_disabled(
        self, provider_multi_disabled: Any
    ) -> None:
        """augment() skips multi-query when multi_query=False."""
        from chatty.client.openai_client import OpenAIClient
        from chatty.rag.litkit_provider import RetrievedChunk

        conversation = Conversation(model="gpt-4")
        conversation.add_system_message("System")

        client = MagicMock(spec=OpenAIClient)
        chunks = [RetrievedChunk(chunk_id=1, text="C1", paper_title="P")]

        with (
            patch.object(provider_multi_disabled, "_multi_query_retrieve") as mock_multi,
            patch.object(provider_multi_disabled, "_retrieve_chunks", return_value=(chunks, [100])),
        ):
            await provider_multi_disabled.augment(conversation, "test query", client=client)
            mock_multi.assert_not_called()


class TestLitkitErrorClasses:
    """Tests for LitkitProvider error classes."""

    def test_litkit_error_base(self) -> None:
        """LitkitError is the base exception class."""
        from chatty.rag.litkit_provider import LitkitError

        err = LitkitError("test message")
        assert str(err) == "test message"
        assert isinstance(err, Exception)

    def test_litkit_not_installed_error_message(self) -> None:
        """LitkitNotInstalledError has helpful message."""
        from chatty.rag.litkit_provider import LitkitNotInstalledError

        err = LitkitNotInstalledError()
        msg = str(err)
        assert "litkit package not installed" in msg
        assert "uv sync --python 3.12 --extra rag --extra litkit" in msg
        assert "rag_provider = 'none'" in msg

    def test_workspace_not_found_error_message(self) -> None:
        """WorkspaceNotFoundError includes workspace path."""
        from chatty.rag.litkit_provider import WorkspaceNotFoundError

        err = WorkspaceNotFoundError(Path("/test/workspace"))
        msg = str(err)
        assert str(Path("/test/workspace")) in msg
        assert "rag_workspace" in msg

    def test_faiss_index_not_found_error_message(self) -> None:
        """FAISSIndexNotFoundError includes build instructions."""
        from chatty.rag.litkit_provider import FAISSIndexNotFoundError

        err = FAISSIndexNotFoundError(Path("/test/workspace"), ["papers.faiss"])
        msg = str(err)
        assert str(Path("/test/workspace")) in msg
        assert "litkit --build-only" in msg

    def test_database_not_found_error_message(self) -> None:
        """DatabaseNotFoundError includes rebuild instructions."""
        from chatty.rag.litkit_provider import DatabaseNotFoundError

        err = DatabaseNotFoundError(Path("/test/litkit.db"))
        msg = str(err)
        assert str(Path("/test/litkit.db")) in msg
        assert "Rebuild" in msg
