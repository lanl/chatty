"""RAG provider protocol and implementations."""

from dataclasses import dataclass, field
from typing import Protocol

from chatty.client.openai_client import Message
from chatty.core.conversation import Conversation


@dataclass
class RAGSource:
    """A single source document from RAG retrieval.

    Attributes:
        title: Document/paper title.
        pmid: PubMed ID if available.
        pmcid: PubMed Central ID if available.
        snippet: Preview text from the retrieved chunk (first ~200 chars).
        full_text: Complete text of the retrieved chunk.
        score: Relevance score if the provider supplies one (higher is better).
    """

    title: str
    pmid: str | None = None
    pmcid: str | None = None
    snippet: str = ""
    full_text: str = ""
    score: float | None = None
    source_path: str | None = None
    page: int | None = None


def source_location(path: str | None, page: int | None) -> str:
    """Format a corpus-relative filename and optional physical PDF page."""
    if not path:
        return ""
    return f"{path}, p. {page}" if page is not None else path


@dataclass
class RAGMetadata:
    """Metadata about retrieved documents.

    Attributes:
        sources: List of RAGSource objects with structured source info.
        retrieval_time_s: Time taken for retrieval in seconds.
        chunk_count: Number of chunks retrieved before budget fitting.
        rewritten_query: The rewritten query if QueryRewriter was used,
            or None if query was unchanged.
        query_mode: Query intent classification (NEW_TOPIC, FOLLOWUP,
            REFERENCE), or None if not classified.
        turn_number: Retrieval turn number for citation disambiguation.
            Citations use [T.N] format where T is turn number.
    """

    sources: list[RAGSource] = field(default_factory=list)
    retrieval_time_s: float = 0.0
    chunk_count: int = 0
    rewritten_query: str | None = None
    query_mode: str | None = None
    turn_number: int = 1

    @property
    def none_fit(self) -> bool:
        """Whether retrieval found passages but none fit the token budget."""
        return self.chunk_count > 0 and not self.sources


class RAGProvider(Protocol):
    """Protocol defining the RAG augmentation interface."""

    async def augment(
        self,
        conversation: Conversation,
        user_text: str,
        client: object | None = None,
    ) -> tuple[list[Message], RAGMetadata]:
        """Augment messages with retrieved context.

        Args:
            conversation: Current conversation history
            user_text: New user input
            client: Optional OpenAI client for query rewriting

        Returns:
            Tuple of (augmented messages, retrieval metadata)
        """
        ...


class NullProvider:
    """Passthrough provider — no augmentation (v0.1 default)."""

    async def augment(
        self,
        conversation: Conversation,
        user_text: str,
        client: object | None = None,  # noqa: ARG002
    ) -> tuple[list[Message], RAGMetadata]:
        """Return messages unchanged with empty metadata."""
        messages = list(conversation.messages) + [Message(role="user", content=user_text)]
        return messages, RAGMetadata(sources=[])
