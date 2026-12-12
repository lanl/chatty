"""tiktoken encodings, each loaded at most once per process."""

from __future__ import annotations

import contextlib
import functools
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tiktoken import Encoding


def encoding(model: str | None) -> Encoding | None:
    """Return tiktoken's encoding for ``model``, or ``cl100k_base`` for no or an unknown model.

    Returns None when tiktoken isn't installed or can't load the vocabulary, for
    example offline before tiktoken has cached it. Models that share a vocabulary
    share one attempt to load it (see load_encoding).
    """
    try:
        import tiktoken
    except ImportError:
        return None
    name = "cl100k_base"
    if model is not None:
        with contextlib.suppress(KeyError):  # a model tiktoken doesn't know
            name = tiktoken.encoding_name_for_model(model)  # a lookup, no download
    return load_encoding(name)


@functools.cache
def load_encoding(name: str) -> Encoding | None:
    """Return tiktoken's encoding ``name``, or None when it can't be loaded.

    The result, None included, is remembered for the life of the process.
    tiktoken downloads a missing vocabulary with no timeout, so without this an
    offline process would wait on a fresh download at every count.
    """
    try:
        import tiktoken

        return tiktoken.get_encoding(name)
    except (ImportError, OSError, ValueError):
        # ImportError too: tiktoken imports requests only when it has to download.
        return None
