"""LitkitProvider for RAG using litkit package."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from chatty.client.openai_client import Message
from chatty.core.citations import cited_turns
from chatty.core.conversation import Conversation
from chatty.core.tokenizer import encoding
from chatty.rag.models import model_cache
from chatty.rag.provider import RAGMetadata, RAGSource, source_location
from chatty.rag.rewriter import MODE_NEW_TOPIC, MODE_REFERENCE, QueryRewriter

if TYPE_CHECKING:
    from chatty.client.openai_client import OpenAIClient


# Reranking prompt - scores chunks 1-5 for relevance to query
RERANK_PROMPT = """\
Score each chunk's relevance to the query on a scale of 1-5:
1 = Not relevant at all
2 = Slightly relevant, tangential information
3 = Moderately relevant, some useful information
4 = Highly relevant, directly addresses query
5 = Perfectly relevant, essential information

Query: {query}

Chunks to score:
{chunks}

Output ONLY a JSON array of scores in order, e.g., [4, 2, 5, 3, 1]
No explanation, just the array:"""


class LitkitError(Exception):
    """Error related to litkit operations."""

    pass


class LitkitNotInstalledError(LitkitError):
    """Raised when litkit package is not installed."""

    def __init__(self) -> None:
        super().__init__(
            "litkit package not installed. "
            "Run `uv sync --python 3.12 --extra rag --extra litkit` "
            "or set `rag_provider = 'none'` in config."
        )


class WorkspaceNotFoundError(LitkitError):
    """Raised when the workspace directory doesn't exist."""

    def __init__(self, workspace: Path) -> None:
        super().__init__(
            f"litkit workspace not found at {workspace}. "
            f"Set 'rag_workspace' in config or LITKIT_WORKSPACE environment variable."
        )


class FAISSIndexNotFoundError(LitkitError):
    """Raised when FAISS index files are missing."""

    def __init__(self, workspace: Path, missing: list[str]) -> None:
        super().__init__(
            f"FAISS index not found in {workspace / 'indices'}: {', '.join(missing)}. "
            "Run `litkit --build-only --faiss-writer` to build indices."
        )


def missing_indices(workspace: Path) -> list[str]:
    return [
        name
        for name in ("papers.faiss", "chunks.faiss")
        if not (workspace / "indices" / name).is_file()
    ]


def database_path(workspace: Path) -> Path:
    return workspace / "sqlite" / os.environ.get("LITKIT_DB_FILE", "litkit.sqlite3")


class DatabaseNotFoundError(LitkitError):
    """Raised when SQLite database is missing."""

    def __init__(self, db_path: Path) -> None:
        super().__init__(
            f"SQLite database not found at {db_path}. "
            f"Index may be corrupted. Rebuild with `litkit --build-only`."
        )


@dataclass
class RetrievedChunk:
    """A chunk of text retrieved from the corpus."""

    chunk_id: int
    text: str
    paper_title: str
    pmid: str | None = None
    pmcid: str | None = None
    source_path: str | None = None
    page: int | None = None
    paper_id: int | None = None
    chunk_ord: int | None = None
    section: str | None = None
    score: float | None = None
    doi: str | None = None
    year: int | None = None
    authors: str | None = None
    journal: str | None = None
    doc_id: str | None = None


class LitkitProvider:
    """RAG provider using litkit for retrieval.

    This provider uses litkit's two-stage retrieval:
    1. Stage 1: Shortlist papers by abstract/title relevance
    2. Stage 2: Search chunks within shortlisted papers

    Install the RAG dependencies with `uv sync --python 3.12 --extra rag --extra litkit`.

    Note: Retrieval runs in a completely isolated subprocess (via subprocess.run
    with close_fds=True) to avoid fd inheritance issues with Textual's terminal I/O.

    Citation numbering uses turn-prefixed format [T.N] where T is the turn number
    and N is the chunk number within that turn. This ensures citation references
    remain unambiguous across multi-turn conversations.
    """

    def __init__(
        self,
        workspace: Path,
        top_papers: int = 500,
        top_chunks: int = 30,
        rewrite_enabled: bool = True,
        expand_synonyms: bool = True,
        rerank: bool = False,
        rerank_top_n: int = 10,
        multi_query: bool = False,
        multi_query_count: int = 3,
    ) -> None:
        """Initialize the LitkitProvider.

        Args:
            workspace: Path to litkit workspace containing indices and database.
            top_papers: Number of papers to shortlist in stage 1 (default: 500).
            top_chunks: Number of chunks to retrieve in stage 2 (default: 30).
            rewrite_enabled: Whether to enable LLM-based query rewriting.
            expand_synonyms: Whether to expand queries with domain synonyms
                for improved recall (default: True, v0.4.5+).
            rerank: Whether to use LLM reranking for improved precision
                (default: False, opt-in, v0.4.5+). Adds one LLM call.
            rerank_top_n: Number of top chunks to keep after reranking
                (default: 10, v0.4.5+).
            multi_query: Whether to use multi-query retrieval for improved
                recall (default: False, opt-in, v0.4.5+). Adds one LLM call.
            multi_query_count: Number of query variants to generate
                (default: 3, v0.4.5+).

        Raises:
            LitkitNotInstalledError: If litkit package is not installed.
            WorkspaceNotFoundError: If workspace directory doesn't exist.
            FAISSIndexNotFoundError: If FAISS index files are missing.
            DatabaseNotFoundError: If SQLite database is missing.
        """
        self._workspace = workspace
        self._top_papers = top_papers
        self._top_chunks = top_chunks
        self._rewriter = QueryRewriter(
            enabled=rewrite_enabled,
            expand_synonyms=expand_synonyms,
        )
        self._last_paper_ids: list[int] | None = None  # For shortlist reuse
        self._shortlist_turn: int | None = None
        self._rerank = rerank
        self._rerank_top_n = rerank_top_n
        self._multi_query = multi_query
        self._multi_query_count = multi_query_count

        # Verify litkit is available
        self._check_litkit_installed()

        # Validate workspace exists and has required files
        self._validate_workspace()

        # Note: We no longer pre-warm litkit in the main process because
        # retrieval runs in a completely isolated subprocess

    def _check_litkit_installed(self) -> None:
        """Check if litkit package is installed."""
        try:
            import litkit  # noqa: F401
        except ImportError:
            raise LitkitNotInstalledError() from None

    def _validate_workspace(self) -> None:
        """Validate that the workspace has required files.

        Standard litkit workspace layout:
            workspace/
            ├── indices/           # FAISS indices
            │   ├── papers.faiss
            │   └── chunks.faiss
            └── sqlite/            # SQLite database
                └── litkit.sqlite3

        Raises:
            WorkspaceNotFoundError: If workspace directory doesn't exist.
            FAISSIndexNotFoundError: If FAISS index files are missing.
            DatabaseNotFoundError: If SQLite database is missing.
        """
        if not self._workspace.is_dir():
            raise WorkspaceNotFoundError(self._workspace)

        missing = missing_indices(self._workspace)
        if missing:
            raise FAISSIndexNotFoundError(self._workspace, missing)

        self._db_path = database_path(self._workspace)
        if not self._db_path.is_file():
            raise DatabaseNotFoundError(self._db_path)

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        """Run both local retrieval stages without invoking an LLM."""
        chunks, _ = self._retrieve_chunks(query)
        return chunks

    def retrieve_with_shortlist(self, query: str) -> tuple[list[RetrievedChunk], list[int]]:
        """Run both local retrieval stages and also return the Stage-1 paper shortlist."""
        return self._retrieve_chunks(query)

    def reset(self) -> None:
        """Discard the paper shortlist when switching conversations."""
        self._last_paper_ids = None
        self._shortlist_turn = None

    def _retrieve_chunks(
        self,
        query: str,
        reuse_paper_ids: list[int] | None = None,
        *,
        variants: list[str] | None = None,
    ) -> tuple[list[RetrievedChunk], list[int]]:
        """Retrieve relevant chunks using litkit in a subprocess.

        Runs retrieval in a completely isolated subprocess using subprocess.run()
        with close_fds=True. This avoids all fd inheritance issues that occur
        when spawning processes from within Textual's terminal I/O context.

        Args:
            query: The primary search query.
            variants: Additional queries sharing this worker and its retrieval models.
            reuse_paper_ids: Optional list of paper IDs to reuse (skips stage-1).

        Returns:
            Tuple of (list of retrieved chunks, list of paper IDs used).
            Paper IDs can be cached for shortlist reuse in follow-up queries.

        Raises:
            LitkitError: If retrieval fails.
        """
        queries = [query, *(variants or [])]
        return self._run_queries(queries, reuse_paper_ids, separate=False)[0]

    def retrieve_batch_with_shortlists(
        self, queries: list[str]
    ) -> list[tuple[list[RetrievedChunk], list[int]]]:
        """Keep each query's ranked chunks and shortlist separate in one worker."""
        return self._run_queries(queries, None, separate=True) if queries else []

    def _run_queries(
        self, queries: list[str], reuse_paper_ids: list[int] | None, *, separate: bool
    ) -> list[tuple[list[RetrievedChunk], list[int]]]:
        timeout = 120 * len(queries)
        request: dict[str, Any] = {"queries": queries, "paper_ids": reuse_paper_ids}
        if separate:
            request["separate"] = True
        try:
            # Build command args
            cmd = [
                sys.executable,
                str(Path(__file__).with_name("semantic_engine.py")),
                str(self._workspace),
                str(self._db_path),
                str(self._top_papers),
                str(self._top_chunks),
            ]

            # Run retrieval script in isolated subprocess
            from chatty.rag.local_service import query_worker

            env = {
                **os.environ,
                "HF_HOME": str(model_cache(self._workspace)),
                "PYTHONIOENCODING": "utf-8",
            }
            deadline = time.monotonic() + timeout
            result = query_worker(
                self._workspace,
                self._db_path,
                self._top_papers,
                self._top_chunks,
                request,
                timeout,
                env,
            )
            if result is None:
                result = subprocess.run(
                    cmd,
                    input=json.dumps(request),
                    capture_output=True,
                    encoding="utf-8",
                    env=env,
                    close_fds=True,
                    timeout=max(0.0, deadline - time.monotonic()),
                )

            if result.returncode != 0:
                # Check for error message in stderr
                if result.stderr:
                    try:
                        error_data = json.loads(result.stderr)
                        if "error" in error_data:
                            raise LitkitError(f"Retrieval failed: {error_data['error']}")
                    except json.JSONDecodeError:
                        pass
                    raise LitkitError(f"Retrieval failed: {result.stderr}")
                raise LitkitError("Retrieval failed with unknown error")

            # Parse JSON output
            if not result.stdout.strip() and not separate:
                return [([], [])]
            output = json.loads(result.stdout)
            groups = output["results"] if separate else [output]
            if separate and len(groups) != len(queries):
                raise LitkitError("Retrieval worker returned the wrong number of query results")
            return [
                ([RetrievedChunk(**chunk) for chunk in group["chunks"]], group["paper_ids"])
                for group in groups
            ]

        except subprocess.TimeoutExpired:
            raise LitkitError(f"Retrieval timed out after {timeout} seconds") from None
        except json.JSONDecodeError as e:
            raise LitkitError(f"Failed to parse retrieval results: {e}") from e
        except Exception as e:
            if isinstance(e, LitkitError):
                raise
            raise LitkitError(f"Retrieval failed: {e}") from e

    def _estimate_tokens(self, text: str) -> int:
        """Count text's tokens with tiktoken, or cautiously at one token per byte without it.

        Text that looks like a special token, such as <|endoftext|>, is counted as the
        ordinary text it is in a passage or message. Without tiktoken's vocabulary,
        for example offline before tiktoken has cached it, a byte count keeps a small
        context from overflowing: about four characters per token undercounts
        numbers, tables, code and CJK text several times over.

        Args:
            text: The text to count tokens for.

        Returns:
            Token count, or the UTF-8 byte count without tiktoken's vocabulary.
        """
        enc = encoding(None)  # cl100k_base (GPT-4, GPT-3.5-turbo)
        if enc is None:
            return len(text.encode())
        return len(enc.encode_ordinary(text))

    def _estimate_conversation_tokens(self, conversation: Conversation) -> int:
        """Estimate total tokens used by conversation messages.

        Counts each message with _estimate_tokens. The endpoint's count for the last
        request, when it reported one, is exact for its model but also covers that
        turn's passages and any reasoning tokens, which the history doesn't keep, so
        it can only overstate the history. So can a byte count, used without
        tiktoken's vocabulary. With the vocabulary, the cl100k_base count is the one
        streamed replies always relied on. The smaller of the two counts is used.

        Args:
            conversation: The conversation to estimate tokens for.

        Returns:
            Estimated token count for all messages.
        """
        total = 0
        for msg in conversation.messages:
            total += self._estimate_tokens(msg.content)
            # Add overhead for message structure (role, etc.)
            total += 4  # Approximate overhead per message

        if conversation.server_reported_tokens is not None:
            return min(total, conversation.server_reported_tokens)
        return total

    def _deduplicate_chunks(self, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Remove duplicate chunks by text content.

        litkit may return the same text passage with different chunk_ids.
        This deduplicates by text content while preserving order (first occurrence wins).

        Args:
            chunks: List of retrieved chunks.

        Returns:
            Deduplicated list preserving original order.
        """
        seen_texts: set[str] = set()
        unique_chunks: list[RetrievedChunk] = []
        for chunk in chunks:
            # Normalize text for comparison (strip whitespace)
            normalized_text = " ".join(chunk.text.split())
            if normalized_text not in seen_texts:
                seen_texts.add(normalized_text)
                unique_chunks.append(chunk)
        return unique_chunks

    def _fit_to_budget(
        self,
        chunks: list[RetrievedChunk],
        available_tokens: int,
    ) -> list[RetrievedChunk]:
        """Fit chunks to available token budget.

        Preserve retrieval or reranker order so the highest-ranked passages
        receive the first citations and take priority when space is tight.

        Args:
            chunks: Retrieved chunks in priority order.
            available_tokens: Maximum tokens available for context.

        Returns:
            Subset of chunks that fit within the token budget.
        """
        if available_tokens <= 0:
            return []

        # Deduplicate chunks first (litkit may return same chunk multiple times)
        chunks = self._deduplicate_chunks(chunks)

        # Estimate overhead for context formatting
        # "The following excerpts..." + source headers + "---\nPlease use..."
        formatting_overhead = 200  # Conservative estimate

        fitted_chunks: list[RetrievedChunk] = []
        total_tokens = formatting_overhead

        for chunk in chunks:
            # Estimate tokens for this chunk (text + source header)
            chunk_tokens = self._estimate_tokens(chunk.text)
            # Add overhead for source info line
            source_overhead = 50  # "[1] Paper Title (PMID: xxx)\n"
            chunk_total = chunk_tokens + source_overhead

            # Check if adding this chunk would exceed budget
            if total_tokens + chunk_total > available_tokens:
                # If we haven't added any chunks yet, try to truncate this one
                if not fitted_chunks:
                    # Calculate how much we can fit
                    remaining = available_tokens - total_tokens - source_overhead
                    if remaining > 100:  # Only include if we can fit meaningful content
                        # Truncate text to fit
                        truncated_text = self._truncate_to_tokens(chunk.text, remaining)
                        if truncated_text:
                            fitted_chunks.append(replace(chunk, text=truncated_text))
                break

            fitted_chunks.append(chunk)
            total_tokens += chunk_total

        return fitted_chunks

    def _truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        """Truncate text to fit within a token budget.

        Args:
            text: The text to truncate.
            max_tokens: Maximum tokens allowed.

        Returns:
            Truncated text with ellipsis if truncated.
        """
        enc = encoding(None)  # cl100k_base
        if enc is None:
            # Without tiktoken's vocabulary, keep at most one byte per token, as
            # _estimate_tokens counts, and drop a character the cut would split.
            data = text.encode()
            if len(data) <= max_tokens:
                return text
            kept = data[: max(0, max_tokens - 3)].decode(errors="ignore")
            return kept.rstrip() + "..."

        tokens = enc.encode_ordinary(text)
        if len(tokens) <= max_tokens:
            return text

        # Truncate tokens and decode
        truncated_tokens = tokens[: max_tokens - 1]  # Leave room for "..."
        truncated_text: str = enc.decode(truncated_tokens)
        return truncated_text.rstrip() + "..."

    def _format_context(self, chunks: list[RetrievedChunk], turn: int) -> str:
        """Format retrieved chunks as context for the LLM.

        Uses turn-prefixed citation format [T.N] where T is turn number
        and N is chunk number within the turn. This ensures citation
        references remain unambiguous across multi-turn conversations.

        Args:
            chunks: List of retrieved chunks.
            turn: Current retrieval turn number.

        Returns:
            Formatted context string to prepend to user message.
        """
        if not chunks:
            return ""

        context_parts = ["The following excerpts from the corpus may be relevant:\n"]

        for i, chunk in enumerate(chunks, 1):
            # Use [T.N] format for turn-disambiguated citations
            source_info = f"[{turn}.{i}] {chunk.paper_title}"
            if chunk.pmid:
                source_info += f" (PMID: {chunk.pmid})"
            elif chunk.pmcid:
                source_info += f" (PMCID: {chunk.pmcid})"

            if location := source_location(chunk.source_path, chunk.page):
                source_info += f" · {location}"

            context_parts.append(f"{source_info}\n{chunk.text}\n")

        context_parts.append(
            "---\nCite sources using [T.N] format (e.g., [1.3] for turn 1, "
            "source 3). Use the above context to inform your response.\n"
        )

        return "\n".join(context_parts)

    async def _rerank_chunks(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        client: OpenAIClient,
        top_n: int = 10,
    ) -> list[RetrievedChunk]:
        """Rerank chunks using LLM scoring for improved precision.

        Uses a batch scoring approach where all chunks are sent to the LLM
        in a single request. Each chunk is scored 1-5 for relevance:
        1 = Not relevant at all
        5 = Perfectly relevant, essential information

        Args:
            query: The search query to rank against.
            chunks: List of chunks to rerank.
            client: OpenAI client for LLM scoring.
            top_n: Number of top-scoring chunks to return.

        Returns:
            List of top_n chunks sorted by LLM-assigned relevance score.
            Falls back to retrieval order on error.
        """
        if not chunks:
            return []

        if len(chunks) <= top_n:
            # No need to rerank if we have fewer chunks than top_n
            return chunks

        # Build chunk previews for scoring (truncate to ~500 chars each)
        chunk_previews = []
        for i, chunk in enumerate(chunks):
            preview = chunk.text[:500] + "..." if len(chunk.text) > 500 else chunk.text
            chunk_previews.append(f"[{i + 1}] {preview}")

        chunks_text = "\n\n".join(chunk_previews)
        prompt = RERANK_PROMPT.format(query=query, chunks=chunks_text)

        try:
            from chatty.client.openai_client import AssistantMessage

            # Single LLM call to score all chunks
            response = await client.chat(
                [Message(role="user", content=prompt)],
                stream=False,
            )

            # Check response type (stream=False returns AssistantMessage)
            if not isinstance(response, AssistantMessage):
                return chunks[:top_n]

            # Parse JSON array of scores from response
            scores = self._parse_rerank_scores(response.content, len(chunks))

            # Pair chunks with scores and sort by score descending
            scored_chunks = list(zip(chunks, scores, strict=False))
            scored_chunks.sort(key=lambda x: x[1], reverse=True)

            # Return top_n chunks, preserving RetrievedChunk objects
            return [chunk for chunk, _score in scored_chunks[:top_n]]

        except Exception:
            # On any error (LLM failure, parse error), fall back to original order
            return chunks[:top_n]

    def _parse_rerank_scores(self, response: str, expected_count: int) -> list[int]:
        """Parse LLM response into list of integer scores.

        Expects JSON array format: [4, 2, 5, 3, 1]

        Args:
            response: LLM response text (should be JSON array).
            expected_count: Expected number of scores.

        Returns:
            List of integer scores (1-5). Returns default score of 3
            for any missing or invalid entries.

        Raises:
            ValueError: If response is not valid JSON array.
        """
        # Clean response - remove any markdown code blocks
        cleaned = response.strip()
        if cleaned.startswith("```"):
            # Remove markdown code fence
            lines = cleaned.split("\n")
            # Find content between fences
            content_lines = []
            in_fence = False
            for line in lines:
                if line.startswith("```"):
                    in_fence = not in_fence
                    continue
                if in_fence or not line.startswith("```"):
                    content_lines.append(line)
            cleaned = "\n".join(content_lines).strip()

        # Parse JSON array
        try:
            scores = json.loads(cleaned)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in rerank response: {e}") from e

        if not isinstance(scores, list):
            raise ValueError(f"Expected JSON array, got {type(scores).__name__}")

        # Validate and normalize scores
        result: list[int] = []
        for i in range(expected_count):
            if i < len(scores):
                try:
                    score = int(scores[i])
                    # Clamp to valid range 1-5
                    score = max(1, min(5, score))
                    result.append(score)
                except (ValueError, TypeError):
                    # Invalid score, use default
                    result.append(3)
            else:
                # Missing score, use default
                result.append(3)

        return result

    async def _multi_query_retrieve(
        self,
        query: str,
        conversation: Conversation | None,
        client: OpenAIClient,
        reuse_paper_ids: list[int] | None = None,
        *,
        original_query: str | None = None,
    ) -> tuple[list[RetrievedChunk], list[int]]:
        """Retrieve using multiple query variants for improved recall.

        Generates N query variants using LLM, runs retrieval for each,
        and merges by best rank across queries. Ties follow query order.

        Args:
            query: The primary search query.
            conversation: Conversation history for variant generation.
            client: OpenAI client for generating variants.
            reuse_paper_ids: Optional paper IDs to reuse across all variants.
            original_query: User input before rewriting, for resolving cited turns.

        Returns:
            Tuple of (deduplicated chunks, paper_ids).
            Falls back to single-query retrieval on error.
        """
        try:
            # Generate query variants
            variants = await self._rewriter.generate_query_variants(
                query,
                conversation,
                client,
                count=self._multi_query_count,
                original_query=original_query,
            )

            variants = list(dict.fromkeys(v for v in variants if v != query))
            return await asyncio.to_thread(
                self._retrieve_chunks, query, reuse_paper_ids, variants=variants
            )
        except Exception:
            # Recover with the original query, including a transient worker failure.
            return await asyncio.to_thread(self._retrieve_chunks, query, reuse_paper_ids)

    def _build_metadata(
        self,
        chunks: list[RetrievedChunk],
        total_chunks: int,
        retrieval_time_s: float,
    ) -> RAGMetadata:
        """Build RAG metadata from retrieved chunks.

        Args:
            chunks: List of fitted chunks (after budget fitting).
            total_chunks: Total chunks retrieved before budget fitting.
            retrieval_time_s: Time taken for retrieval in seconds.

        Returns:
            RAGMetadata with source information.
        """
        sources: list[RAGSource] = []
        for chunk in chunks:
            # Create snippet (first 200 chars) for preview
            snippet = chunk.text[:200] + "..." if len(chunk.text) > 200 else chunk.text
            source = RAGSource(
                title=chunk.paper_title,
                pmid=chunk.pmid,
                pmcid=chunk.pmcid,
                source_path=chunk.source_path,
                page=chunk.page,
                snippet=snippet,
                full_text=chunk.text,  # Store complete chunk text
            )
            sources.append(source)

        return RAGMetadata(
            sources=sources,
            retrieval_time_s=retrieval_time_s,
            chunk_count=total_chunks,
        )

    async def augment(
        self,
        conversation: Conversation,
        user_text: str,
        client: object | None = None,
    ) -> tuple[list[Message], RAGMetadata]:
        """Augment messages with retrieved context.

        This method:
        1. Optionally rewrites the query for better retrieval (v0.4.2+)
        2. Retrieves relevant chunks from litkit (in isolated subprocess)
        3. Fits chunks to available token budget
        4. Injects context into the user message
        5. Returns augmented messages and metadata

        Retrieval runs via subprocess.run() with close_fds=True to completely
        isolate the subprocess from Textual's terminal I/O, avoiding fd
        inheritance errors that occur with ProcessPoolExecutor/asyncio.to_thread.

        Args:
            conversation: Current conversation history.
            user_text: New user input.
            client: Optional OpenAI client for query rewriting.

        Returns:
            Tuple of (augmented messages, retrieval metadata).
        """
        import time

        # Rewrite query if needed (v0.4.2+)
        retrieval_query = user_text
        rewritten_query: str | None = None
        # Cast client to expected type (protocol allows object for flexibility)
        from chatty.client.openai_client import OpenAIClient

        openai_client = client if isinstance(client, OpenAIClient) else None
        if openai_client:
            result = await self._rewriter.rewrite_structured(user_text, conversation, openai_client)
            retrieval_query = result.rewritten_query
            query_mode = result.mode
            # Only store rewritten_query if actually different
            if result.was_rewritten and retrieval_query != user_text:
                rewritten_query = retrieval_query
        else:
            # Classify mode even when not rewriting
            query_mode = self._rewriter.classify_mode(user_text, conversation)

        # Only the most recent shortlist is cached. References spanning other
        # turns need the full corpus even though their rewrite needs history.
        if query_mode == MODE_NEW_TOPIC or (
            query_mode == MODE_REFERENCE
            and (self._shortlist_turn is None or cited_turns(user_text) - {self._shortlist_turn})
        ):
            self.reset()
        reuse_paper_ids = self._last_paper_ids

        # Run subprocess retrieval in thread pool to avoid blocking event loop
        # The subprocess itself is completely isolated (close_fds=True)
        start_time = time.monotonic()

        # Optional: Multi-query retrieval for improved recall (v0.4.5+)
        # Generates query variants and unions results
        if self._multi_query and openai_client:
            chunks, paper_ids = await self._multi_query_retrieve(
                retrieval_query,
                conversation if query_mode != MODE_NEW_TOPIC else None,
                openai_client,
                reuse_paper_ids,
                original_query=user_text,
            )
        else:
            chunks, paper_ids = await asyncio.to_thread(
                self._retrieve_chunks, retrieval_query, reuse_paper_ids
            )

        retrieval_time_s = time.monotonic() - start_time

        if paper_ids and set(paper_ids) != set(self._last_paper_ids or ()):
            self._last_paper_ids = paper_ids
            self._shortlist_turn = None

        if not chunks:
            # No relevant chunks found, return messages unchanged
            messages = list(conversation.messages) + [Message(role="user", content=user_text)]
            return messages, RAGMetadata(
                sources=[],
                retrieval_time_s=retrieval_time_s,
                rewritten_query=rewritten_query,
                query_mode=query_mode,
            )

        total_chunks = len(chunks)

        # Optional: LLM reranking for improved precision (v0.4.5+)
        # Reranking uses an extra LLM call to score chunks by relevance
        if self._rerank and openai_client:
            chunks = await self._rerank_chunks(
                retrieval_query,
                chunks,
                openai_client,
                top_n=self._rerank_top_n,
            )

        # Calculate available token budget
        # Reserve 2000 tokens for response, use remaining for context
        current_tokens = self._estimate_conversation_tokens(conversation)
        context_window = conversation.context_window
        response_buffer = 2000
        available_tokens = context_window - current_tokens - response_buffer

        # Fit chunks to budget
        fitted_chunks = self._fit_to_budget(chunks, available_tokens)

        turn = conversation.last_citation_turn + 1
        if paper_ids and fitted_chunks:
            self._shortlist_turn = turn

        # Format context and build augmented message
        context = self._format_context(fitted_chunks, turn)
        augmented_text = f"{context}\nQuestion: {user_text}" if context else user_text

        # Build messages list
        messages = list(conversation.messages) + [Message(role="user", content=augmented_text)]

        # Build metadata with rewritten query, mode, and turn number
        metadata = self._build_metadata(fitted_chunks, total_chunks, retrieval_time_s)
        metadata.rewritten_query = rewritten_query
        metadata.query_mode = query_mode
        metadata.turn_number = turn

        return messages, metadata
