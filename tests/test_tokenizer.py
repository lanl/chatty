"""Tests for loading tiktoken encodings once per process."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from chatty.core.compression import estimate_tokens
from chatty.core.conversation import Conversation
from chatty.core.tokenizer import encoding

TEXT = "Hello, world! This is a test."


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


@pytest.mark.parametrize(
    "error",
    [
        ConnectionError("unreachable"),
        ValueError("hash mismatch"),
        ImportError("No module named 'requests'"),  # tiktoken imports it to download
    ],
)
def test_unloadable_vocabulary_falls_back(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    import tiktoken

    monkeypatch.setattr(tiktoken, "get_encoding", MagicMock(side_effect=error))
    assert encoding("gpt-4.1") is None
    assert estimate_tokens(TEXT, "gpt-4.1") == len(TEXT) // 4


@pytest.mark.parametrize(
    ("models", "vocabulary"),
    [
        (["gpt-4.1", "gpt-4o"], "o200k_base"),
        (["gpt-4", "local-model-a", "local-model-b", None], "cl100k_base"),
    ],
)
def test_offline_models_sharing_a_vocabulary_try_it_once(
    monkeypatch: pytest.MonkeyPatch, models: list[str | None], vocabulary: str
) -> None:
    """Every count after a failed download uses the estimate without retrying it."""
    import tiktoken

    unreachable = MagicMock(side_effect=ConnectionError("unreachable"))
    monkeypatch.setattr(tiktoken, "get_encoding", unreachable)

    for _ in range(3):
        for model in models:
            assert encoding(model) is None
            if model is None:
                continue
            assert estimate_tokens(TEXT, model) == len(TEXT) // 4
            conversation = Conversation(model=model, context_window=32768)
            conversation.add_user_message(TEXT)
            assert conversation.get_token_display() == "usage unknown / 32,768 tokens"

    unreachable.assert_called_once_with(vocabulary)


def test_estimate_tokens_with_special_token() -> None:
    """Text containing <|endoftext|> is counted with tiktoken, as the text it is."""
    enc = encoding("gpt-4.1")
    assert enc is not None
    # About 0.75 tokens a character, so four characters a token undercounts it threefold.
    text = "<|endoftext|> " + "7.3 ± 0.2 mg/L; " * 20
    tokens = estimate_tokens(text, "gpt-4.1")
    assert tokens == len(enc.encode_ordinary(text))
    assert tokens > 2 * (len(text) // 4)
