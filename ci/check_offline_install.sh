#!/bin/bash
# Exercise the documented transfer and install outside the source tree.
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
target="$(mktemp -d)"
trap 'rm -rf "$target"' EXIT
mkdir -p "$target/scripts"
cp "$project_root/scripts/install-offline.sh" "$target/scripts/"
cd "$target"
"$project_root/scripts/build-wheelhouse.sh" "$target/wheelhouse"
UV_OFFLINE=1 UV_CACHE_DIR="$target/empty-cache" scripts/install-offline.sh
.venv/bin/chatty --help
uv pip check --offline --python .venv/bin/python

# The bundle carries tiktoken's vocabularies. Load them where the CLI finds them,
# with every download sent to a dead proxy.
env -u TIKTOKEN_CACHE_DIR -u DATA_GYM_CACHE_DIR \
    HTTPS_PROXY=http://127.0.0.1:9 https_proxy=http://127.0.0.1:9 NO_PROXY= no_proxy= \
    .venv/bin/python - <<'PY'
import os
import tempfile

import requests
import tiktoken

from chatty.cli import _use_installed_tiktoken_vocabularies

# Without the vocabularies, the proxy must stop the download.
with tempfile.TemporaryDirectory() as empty:
    os.environ["TIKTOKEN_CACHE_DIR"] = empty
    try:
        tiktoken.get_encoding("cl100k_base")
    except requests.exceptions.ConnectionError:
        pass
    else:
        raise SystemExit("tiktoken reached the network")
del os.environ["TIKTOKEN_CACHE_DIR"]

_use_installed_tiktoken_vocabularies()
print("TIKTOKEN_CACHE_DIR =", os.environ["TIKTOKEN_CACHE_DIR"])
for encoding in ("o200k_base", "cl100k_base", "o200k_harmony"):
    tiktoken.get_encoding(encoding)
for model in ("gpt-4.1", "gpt-oss-120b"):
    tiktoken.encoding_for_model(model)
PY

# A checkout can produce a new build with the same version. The installed
# entry point must come from the transferred wheel even on a repeated install.
echo 'exit 1' > .venv/bin/chatty
UV_OFFLINE=1 UV_CACHE_DIR="$target/empty-cache" scripts/install-offline.sh
.venv/bin/chatty --help

# A legacy package and chatty-cli would both own the command and module.
# Reproduce an old installation without needing an old wheel or a network.
mkdir -p legacy/scripts
cp scripts/install-offline.sh legacy/scripts/
uv venv --offline --python .venv/bin/python legacy/.venv
legacy/.venv/bin/python -I - <<'PY'
import sysconfig
from pathlib import Path

metadata = Path(sysconfig.get_path("purelib")) / "chatty-0.10.0.dist-info"
metadata.mkdir()
(metadata / "METADATA").write_text("Metadata-Version: 2.1\nName: chatty\nVersion: 0.10.0\n")
PY
if legacy/scripts/install-offline.sh "$target/wheelhouse" > legacy.log 2>&1; then
    echo "Expected the existing chatty distribution to be protected" >&2
    exit 1
fi
grep -F 'contains chatty. Move it aside' legacy.log
test ! -e legacy/.venv/bin/chatty

# Refuse to reuse a virtual environment for a different Python minor version.
bundle="wheelhouse/$(cat wheelhouse/current)"
echo "3.99" > "$bundle/.python-version"
if scripts/install-offline.sh > mismatch.log 2>&1; then
    echo "Expected an incompatible virtual environment to be rejected" >&2
    exit 1
fi
grep -F "Python 3.99" mismatch.log
