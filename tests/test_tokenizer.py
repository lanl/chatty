"""Tests for loading tiktoken encodings once per process."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from chatty.core.compression import estimate_tokens
from chatty.core.conversation import Conversation
from chatty.core.tokenizer import encoding


def test_encoding_by_model() -> None:
    enc = encoding("gpt-4.1")
    assert enc is not None
    assert enc.name == "o200k_base"
    base = encoding(None)
    assert base is not None
    assert base.name == "cl100k_base"
    assert encoding("unknown-model-xyz") is base


def test_encoding_without_tiktoken() -> None:
    with patch.dict("sys.modules", {"tiktoken": None}):
        assert encoding("gpt-4.1") is None


def test_offline_known_model_tries_vocabulary_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every count after a failed download uses the estimate without retrying it."""
    import tiktoken

    unreachable = MagicMock(side_effect=ConnectionError("unreachable"))
    monkeypatch.setattr(tiktoken, "encoding_for_model", unreachable)
    text = "Hello, world! This is a test."
    conversation = Conversation(model="gpt-4.1", context_window=32768)
    conversation.add_user_message(text)

    for _ in range(3):
        assert estimate_tokens(text, "gpt-4.1") == len(text) // 4
        assert conversation.get_token_display() == "usage unknown / 32,768 tokens"

    unreachable.assert_called_once_with("gpt-4.1")


def test_offline_unknown_models_share_one_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    """Models tiktoken doesn't know all fall back to one attempt at cl100k_base."""
    import tiktoken

    unreachable = MagicMock(side_effect=OSError("unreachable"))
    monkeypatch.setattr(tiktoken, "get_encoding", unreachable)
    text = "Hello, world! This is a test."
    conversation = Conversation(model="local-model-b")
    conversation.add_user_message(text)

    for _ in range(3):
        assert estimate_tokens(text, "local-model-a") == len(text) // 4
        assert conversation.get_token_display() == "usage unknown / 128,000 tokens"
        assert encoding(None) is None

    unreachable.assert_called_once_with("cl100k_base")


def test_estimate_tokens_with_special_token() -> None:
    """Text tiktoken refuses to encode is estimated by characters, as before."""
    text = "Explain the token <|endoftext|> in one line."
    assert estimate_tokens(text, "gpt-4.1") == len(text) // 4
