"""Context compression utilities.

This module provides LLM-based conversation summarization for reducing
context window usage while preserving key information.
"""

from __future__ import annotations

from chatty.client.openai_client import Message
from chatty.core.tokenizer import encoding

COMPRESSION_PROMPT = """Summarize the following conversation concisely.
Preserve:
- Key topics discussed
- Important decisions or conclusions
- Technical details that may be referenced later

Conversation:
{conversation}

Summary:"""


def build_compression_prompt(messages: list[Message]) -> str:
    """Build prompt for compression LLM call.

    Formats conversation messages into a prompt for summarization.
    System messages are excluded from the summary.

    Args:
        messages: List of conversation messages.

    Returns:
        Formatted prompt string for the LLM.
    """
    conversation_lines: list[str] = []

    for msg in messages:
        if msg.role == "system":
            continue  # Skip system messages
        role_label = msg.role.capitalize()
        conversation_lines.append(f"{role_label}: {msg.content}")

    conversation_text = "\n\n".join(conversation_lines)
    return COMPRESSION_PROMPT.format(conversation=conversation_text)


def detect_code_blocks(messages: list[Message]) -> bool:
    """Check if any messages contain code blocks (``` markers).

    Args:
        messages: List of conversation messages.

    Returns:
        True if any message contains ``` markers.
    """
    return any("```" in msg.content for msg in messages)


def estimate_tokens(text: str, model: str = "gpt-4") -> int:
    """Estimate token count using tiktoken, for display.

    Text that looks like a special token, such as <|endoftext|>, is counted as the
    ordinary text it is in a message. Without tiktoken's vocabulary, the estimate
    is about four characters per token, which can undercount dense text several
    times over, so don't size a prompt with it.

    Args:
        text: Text to count tokens for.
        model: Model name for encoding selection.

    Returns:
        Estimated token count.
    """
    enc = encoding(model)
    if enc is None:
        # Without tiktoken, or offline before it has cached its vocabulary.
        return len(text) // 4
    return len(enc.encode_ordinary(text))


def estimate_messages_tokens(messages: list[Message], model: str = "gpt-4") -> int:
    """Estimate total token count for a list of messages.

    Args:
        messages: List of messages to count tokens for.
        model: Model name for encoding selection.

    Returns:
        Estimated total token count.
    """
    total = 0
    for msg in messages:
        total += estimate_tokens(msg.content, model)
        # Add overhead for role tokens (approximately 4 tokens per message)
        total += 4
    return total
