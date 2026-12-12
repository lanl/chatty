"""tiktoken encodings, loaded at most once per process."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tiktoken import Encoding


@functools.cache
def encoding(model: str | None) -> Encoding | None:
    """Return tiktoken's encoding for ``model``, or ``cl100k_base`` for no or an unknown model.

    Returns None when tiktoken isn't installed or can't load the vocabulary, for
    example offline before tiktoken has cached it. The result, None included, is
    remembered for the life of the process. tiktoken downloads a missing vocabulary
    with no timeout, so without this an offline process would wait on a fresh
    download at every count.
    """
    try:
        import tiktoken
    except ImportError:
        return None
    try:
        if model is None:
            return tiktoken.get_encoding("cl100k_base")
        try:
            return tiktoken.encoding_for_model(model)
        except KeyError:
            # Share the cached cl100k_base, so unknown models don't download it again.
            return encoding(None)
    except (OSError, ValueError):
        return None
