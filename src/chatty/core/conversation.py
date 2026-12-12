"""In-memory conversation state management."""

from dataclasses import dataclass, field

from chatty.client.openai_client import Message

CONVERSATION_SUMMARY_PREFIX = "[Conversation summary]\n"
FALLBACK_CONTEXT_WINDOW = 128_000


@dataclass
class Conversation:
    """Manages conversation history and token tracking.

    Attributes:
        messages: List of conversation messages.
        server_reported_tokens: Token count from last API response (if available).
        context_window: Maximum context size in tokens (should be set by ChatApp).
        model: Model name for tiktoken encoding (used for token estimation).
    """

    messages: list[Message] = field(default_factory=list)
    server_reported_tokens: int | None = None
    context_window: int = FALLBACK_CONTEXT_WINDOW
    model: str = "gpt-4"  # Model name for tiktoken encoding

    def set_context_window(self, size: int) -> None:
        """Update the context window size.

        Called when context_window is resolved from config or endpoint.

        Args:
            size: Context window size in tokens.
        """
        self.context_window = size

    def add_user_message(self, content: str) -> None:
        """Add a user message to the conversation."""
        self.messages.append(Message(role="user", content=content))

    def add_assistant_message(
        self, content: str, usage: dict[str, int] | None = None, *, citation_turn: int | None = None
    ) -> None:
        """Add an assistant message to the conversation."""
        self.messages.append(
            Message(role="assistant", content=content, citation_turn=citation_turn)
        )
        if usage and "total_tokens" in usage:
            self.server_reported_tokens = usage["total_tokens"]

    def add_system_message(self, content: str, *, citation_turn: int | None = None) -> None:
        """Add a system message to the conversation."""
        self.messages.append(Message(role="system", content=content, citation_turn=citation_turn))

    @property
    def last_citation_turn(self) -> int:
        """Highest retrieval turn reserved by a reply or a compressed conversation."""
        return max((m.citation_turn or 0 for m in self.messages), default=0)

    def clear(self) -> None:
        """Clear all messages and reset token count."""
        self.messages = []
        self.server_reported_tokens = None

    def get_messages_for_api(self) -> list[dict[str, str]]:
        """Return messages in OpenAI API format."""
        return [{"role": m.role, "content": m.content} for m in self.messages]

    def get_token_display(self) -> str:
        """Get token count for status bar display.

        Shows exact token counts with comma formatting for readability.
        Server-reported tokens are preferred; tiktoken estimate as fallback.
        """
        if self.server_reported_tokens is not None:
            used = f"{self.server_reported_tokens:,}"
            total = f"{self.context_window:,}"
            return f"{used} / {total} tokens"

        # Try tiktoken estimate using configured model
        try:
            import tiktoken

            try:
                # Try to get encoding for the specific model
                enc = tiktoken.encoding_for_model(self.model)
            except KeyError:
                # Model not recognized by tiktoken, use cl100k_base (GPT-4 encoding)
                # This is a reasonable default for most modern models
                enc = tiktoken.get_encoding("cl100k_base")

            total_tokens = sum(len(enc.encode_ordinary(m.content)) for m in self.messages)
            used = f"{total_tokens:,}"
            total = f"{self.context_window:,}"
            return f"~{used} / {total} tokens (est)"
        except (ImportError, OSError, ValueError):
            # An air-gapped installation may not have the tokenizer's vocabulary cached.
            return f"usage unknown / {self.context_window:,} tokens"

    def is_near_context_limit(self, threshold: float = 0.8) -> bool:
        """Check if conversation is approaching context limit."""
        if self.server_reported_tokens is not None:
            return self.server_reported_tokens > (self.context_window * threshold)
        return False
