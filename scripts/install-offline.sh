#!/bin/bash
# Install base Chatty from a transferred wheelhouse using an installed Python.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(dirname "$script_dir")"
wheelhouse="${1:-$project_root/wheelhouse}"
venv="$project_root/.venv"

if [[ ! -s "$wheelhouse/current" ]]; then
    echo "Incomplete wheelhouse at $wheelhouse. Rebuild with scripts/build-wheelhouse.sh." >&2
    exit 1
fi
bundle="$wheelhouse/$(cat "$wheelhouse/current")"
required_python="$(cat "$bundle/.python-version")"
# Older transfers pinned chatty. Both distributions own the same command
# and module, and pip can leave both sets of metadata in a reused environment.
package=chatty-cli
other=chatty
if grep -q '^chatty==' "$bundle/requirements.lock"; then
    package=chatty
    other=chatty-cli
fi

if [[ -d "$venv" ]]; then
    installed_python="$("$venv/bin/python" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
    if [[ "$installed_python" != "$required_python" ]]; then
        echo "$venv uses Python $installed_python. Move it aside to install the Python $required_python bundle." >&2
        exit 1
    fi
    "$venv/bin/python" -I - "$other" <<'PY'
import sys
from importlib.metadata import PackageNotFoundError, distribution

try:
    distribution(sys.argv[1])
except PackageNotFoundError:
    pass
else:
    sys.exit(f"{sys.prefix} contains {sys.argv[1]}. Move it aside and run the installer again.")
PY
else
    uv venv --offline --python "$required_python" "$venv"
fi
uv pip install --offline --python "$venv/bin/python" --no-index --reinstall-package "$package" \
    --find-links "$bundle" --require-hashes -r "$bundle/requirements.lock"

# Chatty reads tiktoken's vocabularies from here unless TIKTOKEN_CACHE_DIR is set.
vocabularies="$venv/share/chatty/tiktoken"
rm -rf "$vocabularies"
if [[ -d "$bundle/tiktoken" ]]; then
    mkdir -p "$(dirname "$vocabularies")"
    cp -R "$bundle/tiktoken" "$vocabularies"
else
    echo "This wheelhouse has no tiktoken vocabularies, so Chatty will estimate token counts." \
        "Rebuild it with scripts/build-wheelhouse.sh to include them." >&2
fi

echo "Installation complete. Run $venv/bin/chatty --help"
