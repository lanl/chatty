![Chatty Suite — Steller’s jay with a gold heartline](docs/assets/chatty-suite-card.svg)

# Chatty Suite

[![PyPI chatty-suite](https://img.shields.io/pypi/v/chatty-suite?label=PyPI%20chatty-suite)](https://pypi.org/project/chatty-suite/)
[![PyPI chatty-cli](https://img.shields.io/pypi/v/chatty-cli?label=PyPI%20chatty-cli)](https://pypi.org/project/chatty-cli/)
[![PyPI chatty-text-fetch](https://img.shields.io/pypi/v/chatty-text-fetch?label=PyPI%20chatty-text-fetch)](https://pypi.org/project/chatty-text-fetch/)
[![PyPI chatty-litkit](https://img.shields.io/pypi/v/chatty-litkit?label=PyPI%20chatty-litkit)](https://pypi.org/project/chatty-litkit/)

Collect, index, search, and explore scientific literature and other documents
with verifiable citations. Search a folder of PDFs, Markdown or text files,
follow references between papers, and open the passage behind a citation.

**[Install Chatty Suite](#installation)** · [Getting started](docs/laptop-quickstart.md) · [Documentation](https://lanl.github.io/chatty/) · [For AI agents](#for-ai-agents) · [Releases](https://github.com/lanl/chatty/releases)

One installation gives you three commands. Start with `chatty` for most tasks.

| Component | What it does |
| --- | --- |
| **Chatty** (`chatty`) | Manage collections, search, verify quotations and ask questions. Run `chatty chat` to open the terminal chat interface. |
| **[text-fetch](https://github.com/lanl/text-fetch)** (`text-fetch`) | Find and download papers, follow citations and convert documents to JATS XML. |
| **[LitKit](https://github.com/lanl/litkit)** (`litkit`) | Build searchable indexes and retrieve passages from a workspace on a workstation or HPC cluster. |

This repository hosts the suite releases, installers and documentation, along
with the Chatty application. The suite version identifies the tested combination.
Each component has its own version, which you can check with `--version`.
See [releases and compatibility](docs/releases.md) for the transition from
calendar versions to Semantic Versioning.

## For AI agents

- Run `chatty skill` to read the installed [corpus guide](docs/agent-skill/SKILL.md)
  offline. Save it with `chatty skill --out ~/.claude/skills/chatty-corpus/SKILL.md`
  or choose `~/.agents/skills/chatty-corpus/SKILL.md` for Codex and Gemini CLI.
- Use `chatty corpus list --json` to discover collections. After creating
  [the demo](#try-it-offline), try `chatty retrieve hotplates --corpus demo --mode exact --limit 1 --json`.
  Reopen the returned `evidence_handle` with `chatty context HANDLE --corpus demo --json`
  before quoting. Check `error.code` against the [suite exit statuses](docs/agent-skill/SKILL.md#suite-exit-statuses).
- For agents with a shell, see the [worked search example](docs/retrieval.md#shell-tool-example).
  For desktop clients, see [MCP setup](docs/laptop-quickstart.md#use-a-named-corpus-in-claude-desktop).
  Chatty Suite 1.0.0 includes MCP. Run `chatty mcp --corpus demo` for read-only access to the demo.
- Browse the [recipes](docs/recipes/SKILL.md), [documentation index for agents](docs/llms.txt)
  and [benchmark results by workflow](benchmarks/README.md#results-by-workflow).
  Check `chatty skill --help` for options supported by your build.

## Installation

<a id="laptop-release-chatty-text-fetch-and-litkit"></a>

<!-- --8<-- [start:install] -->
### Install Chatty Suite

Choose one way to install the suite. Both give you `chatty`, `text-fetch`
and `litkit`, including indexing and MCP support.

- Use the **[managed installer](#managed-installer)** for a private Python
  and tested CPU builds. You don't need Python installed.
- Choose **[PyPI](#install-from-pypi)** to use your own Python environment
  or install a single application.

### Install from PyPI

In a fresh, activated Python 3.12+ virtual environment, install
[Chatty Suite](https://pypi.org/project/chatty-suite/) and check the three commands.

```sh
python -m pip install chatty-suite
chatty --version
text-fetch --version
litkit --version
```

`chatty-suite` pins the three application versions. Start with `chatty --help`.
There is no separate `chatty-suite` command. Your Python installer resolves
the other dependencies and may download CUDA libraries on Linux. Embedding
models and system tools such as Tesseract are separate.

For a single application, choose one row below. The PyPI projects named
`chatty` and `litkit` belong to other authors.

| Application | Install from PyPI | Command |
| --- | --- | --- |
| [Chatty](https://pypi.org/project/chatty-cli/) | `python -m pip install chatty-cli` | `chatty` |
| [text-fetch](https://pypi.org/project/chatty-text-fetch/) | `python -m pip install chatty-text-fetch` | `text-fetch` |
| [LitKit](https://pypi.org/project/chatty-litkit/) | `python -m pip install chatty-litkit` | `litkit` |

`chatty-cli` includes the terminal UI (`chatty chat`). For collection,
indexing and MCP together, install the suite. After installing the suite
with pip, keep the environment active and [try it offline](#try-it-offline).

### Managed installer

Run the command for your platform from any directory. The installer downloads uv,
provisions a private CPython 3.12.12, and verifies the release manifest, the platform
requirements file, and every wheel before exposing the three commands. A standard
user account and internet access are sufficient on a standard desktop installation.
Minimal Linux installations also need curl, CA certificates, tar, gzip, Perl and the standard GNU utilities.

On a Linux NFS home with remote locking enabled, lifecycle commands use a private writable lock file inside the suite prefix. Uninstall leaves `.chatty-suite-coordination/lifecycle` in place so a reinstall from another client uses the same lock. The coordination directory and file are restricted to the installing user.

**Linux x86_64 or arm64** (glibc 2.34 or later) **and macOS 14 or later on Apple Silicon**

<!-- install-macos-arm64 linux-x86_64 linux-arm64 -->
```bash
/bin/sh -c 'installer=$(curl -fsSL https://raw.githubusercontent.com/lanl/chatty/8ff34924355d841698ab40b3b724c70d2d2b45f4/release/install.sh) && /bin/sh -c "$installer" sh "$@"' sh
```

**Windows x64** (64-bit Windows PowerShell 5.1 or PowerShell 7)

<!-- install-windows-x64 -->
```powershell
& ([scriptblock]::Create((Invoke-RestMethod -ErrorAction Stop https://raw.githubusercontent.com/lanl/chatty/8ff34924355d841698ab40b3b724c70d2d2b45f4/release/install.ps1)))
```

### Try it offline

Chatty Suite 1.0.0 supplies Chatty 0.10.0, text-fetch 0.6.0 and LitKit 0.6.0.
If you used the managed installer, follow its PATH instructions and open a
fresh terminal. These two commands search the bundled history collection offline.

```sh
chatty corpus create demo --example
chatty retrieve '"Black Beauties"' --corpus demo --mode exact
```

The result names Gosling’s PDF and page 26. Open `sources/gosling-los-alamos-excerpt.pdf` inside the corpus directory printed by the first command. The kitchen photograph’s caption explains why Los Alamos residents used hotplates. Follow [Getting started](https://github.com/lanl/chatty/blob/main/docs/laptop-quickstart.md) to ask the same question with a model or index your own papers.

### Manage your installation

For **PyPI**, activate your virtual environment and run
`python -m pip install --upgrade chatty-suite` to update the suite.

The following paths and maintenance commands apply to the **managed installer**.

On Linux and macOS, commands are linked into `~/.local/bin`
(`chatty`, `text-fetch`, `litkit`, refusing to overwrite unrelated files), and the private Python
and versioned runtimes live under `${XDG_DATA_HOME:-~/.local/share}/chatty-suite` (override with
`CHATTY_SUITE_HOME` / `--prefix`, `--bin-dir`, `--no-modify-path`, or `--verbose`; full install logs
are written to `install.log`). On Windows, runtimes live under `%LOCALAPPDATA%\ChattySuite`. Use `-NoModifyPath` to run them by their printed paths.
Rerun the command to check or repair the installed suite, or run the command for a newer release to
upgrade. Existing macOS installs under `~/Library/Application Support/ChattySuite` migrate
automatically on upgrade after the new runtime passes health checks. After activation, the installer
automatically prunes older runtimes (keeping the active runtime and at most one previous runtime).

If the installer detects Claude Code, Codex, or Gemini CLI, it offers the Chatty corpus guide.
Append `--install-agent-guides` to the install command on macOS or Linux, or `-InstallAgentGuides` on Windows, to accept.
Claude Code uses its configuration directory's `skills/chatty-corpus/SKILL.md`. Codex and Gemini CLI share
`~/.agents/skills/chatty-corpus/SKILL.md`. The installer preserves existing copies, including your edits.
Exported guides now identify the Chatty version. After an upgrade, run
`chatty skill --check PATH` with the displayed filename. It exits 1 for a missing or different copy.
Compare any edits before replacing a saved copy with `chatty skill --out PATH`.

If a Windows desktop client stores the absolute path to `chatty.exe`, close all terminal windows after an
upgrade or repair, open PowerShell and use `(Get-Command chatty.exe).Source` to update the client.
With `-NoModifyPath`, use the commands directory printed by the installer instead.
Restart the client before running `-Clean`.

Pass `--status`, `--clean`, or `--uninstall` to inspect the installation, remove inactive runtimes,
or uninstall suite-owned files while preserving other files in the installation prefix, `~/.config/chatty` and user workspaces:

```bash
# Linux and macOS (replace --status with --clean or --uninstall)
/bin/sh -c 'installer=$(curl -fsSL https://raw.githubusercontent.com/lanl/chatty/8ff34924355d841698ab40b3b724c70d2d2b45f4/release/install.sh) && /bin/sh -c "$installer" sh "$@"' sh --status
```

```powershell
# Windows (replace -Status with -Clean or -Uninstall)
& ([scriptblock]::Create((Invoke-RestMethod -ErrorAction Stop https://raw.githubusercontent.com/lanl/chatty/8ff34924355d841698ab40b3b724c70d2d2b45f4/release/install.ps1))) -Status
```

Keep your corpus and LitKit workspace (including its indices) in your own working
directory. Chatty reads user settings from `~/.config/chatty/config.toml` and saves
sessions in `./sessions` by default. To share sessions across working directories,
set `session_path = "~/.config/chatty/sessions"` in that config. These locations
are independent of the installed runtime.

The [Chatty Suite 1.0.0 manifest](https://github.com/lanl/chatty/releases/download/chatty-suite-1.0.0/manifest.json)
records the source revisions and wheel hashes. See the [maintainer release guide](https://github.com/lanl/chatty/blob/main/release/README.md)
to reproduce the suite.

<!-- --8<-- [end:install] -->

<details>
<summary>Other installations including containers, source and offline HPC</summary>

<!-- --8<-- [start:advanced] -->
### Existing Python 3.14 on Linux

Starting with Chatty Suite 2026.12.6, each release also publishes requirements files for installing the suite into a CPython 3.14 you already have on Linux x86_64 or arm64, such as a container image's system Python. Every line names a wheel URL and its SHA-256. pip downloads exactly the published wheels, needs no package index, and refuses a file that doesn't match. The wheels need glibc 2.34 or later, as in Ubuntu 22.04, Debian 12 and RHEL 9, and the standard CPython 3.14 build rather than the free-threaded `python3.14t`. On Debian and Ubuntu, install `python3-venv` first.

**Linux x86_64**

<!-- system-python-linux-x86_64 -->
```bash
python3 -m venv /opt/chatty-suite
/opt/chatty-suite/bin/pip install --no-index --no-deps --require-hashes -r https://github.com/lanl/chatty/releases/download/chatty-suite-1.0.0/linux-x86_64-cp314.txt
```

**Linux arm64**

<!-- system-python-linux-arm64 -->
```bash
python3 -m venv /opt/chatty-suite
/opt/chatty-suite/bin/pip install --no-index --no-deps --require-hashes -r https://github.com/lanl/chatty/releases/download/chatty-suite-1.0.0/linux-arm64-cp314.txt
```

Put `/opt/chatty-suite/bin` on `PATH`. Searching an existing corpus needs no network after that. Semantic search and vector indexing need the embedding models, so download them while you still have a network:

```bash
export HF_HOME=/opt/chatty-models
chatty models --download
```

Add `--with-pdf` to also download Granite-Docling for converting PDFs. Wherever the suite runs, set `HF_HOME` to the same directory and set `HF_HUB_OFFLINE=1`, so the models are found and nothing tries to reach Hugging Face.

These commands use the network on purpose:

- `text-fetch` downloads papers and their metadata. `chatty corpus create` with `--topic` or `--seed` (including `--dry-run`), `chatty corpus add`, `chatty refs --missing --fetch` and the MCP tools that collect papers and fetch references run it.
- `chatty ask`, `chatty chat`, `chatty census`, `chatty doctor` and the MCP `ask` tool call the chat endpoint you configure. Any OpenAI-compatible endpoint works:
  - Set its address with `OPENAI_BASE_URL` or `CHATTY_BASE_URL`, and the model name with `CHATTY_MODEL` (the default is `gpt-4.1`).
  - Supply the key with `OPENAI_API_KEY`, `CHATTY_API_KEY` or `api_key_file` in `chatty.toml`. Chatty sends it as a bearer token and requires one. If a gateway adds the credential for you, any placeholder value works.
  - Use `CHATTY_CA_BUNDLE` for an endpoint signed by a private certificate authority.
- `chatty index --pdf-backend grobid` sends PDFs to the GROBID service at `GROBID_URL`.
- Indexing (`chatty index`, `chatty corpus index`, `chatty corpus create --from-folder` and paper collection) and `chatty models --download` fetch any missing models, unless `HF_HUB_OFFLINE=1` is set.
- Token counting in `chatty ask`, chat and conversation compression downloads tiktoken's vocabularies the first time a process needs them. Without a network, Chatty estimates instead, sizing prompts at about one token per byte. To count exactly offline, add the vocabularies while you still have a network, as [Offline (air-gapped HPC)](#offline-air-gapped-hpc) describes. Chat then counts exactly. `chatty ask` still estimates while `HF_HUB_OFFLINE=1` is set.
- `litkit search-vectors` fetches the full text of matching papers when it searches a vector release.

Release verification runs the install commands above in Ubuntu 26.04's `python3` and downloads the models into `/opt/chatty-models`. Then it removes the container's network and searches the bundled example with exact and semantic retrieval, with `HF_HUB_OFFLINE=1`.

### Base Chatty from source (Python 3.12 to 3.14)

This installs the Chatty application for development. For the full indexing and MCP dependencies, use `uv sync --locked --python 3.12 --extra index --extra mcp` in the checkout.

```bash
git clone https://github.com/lanl/chatty.git
cd chatty
uv sync
```

### Offline (air-gapped HPC)

```bash
# On a matching OS and architecture with uv and Python 3.12 installed
scripts/build-wheelhouse.sh

# Transfer wheelhouse/ and scripts/install-offline.sh, keeping this layout

# On air-gapped machine: install from wheelhouse
scripts/install-offline.sh
.venv/bin/chatty --help
```

This bundle installs base Chatty. The optional LitKit retrieval stack requires a separate installation.

The build also downloads tiktoken's `o200k_base` and `cl100k_base` vocabularies from `openaipublic.blob.core.windows.net`, so chat can count tokens without a network instead of estimating. `o200k_base` serves models tiktoken knows, such as the default `gpt-4.1`, and `cl100k_base` serves RAG passages and other models. If the build can't reach that host, it warns and leaves them out. The install puts them in `.venv/share/chatty/tiktoken`. `chatty` reads vocabularies from `share/chatty/tiktoken` in the Python environment it runs from, unless `TIKTOKEN_CACHE_DIR` is set. `chatty ask` still estimates when `HF_HUB_OFFLINE` or `TRANSFORMERS_OFFLINE` is set, or the HPC profile sets `offline = true`.

To add the vocabularies to another installation, such as a virtual environment in a container image, run its Python while you still have a network:

```bash
/opt/chatty-suite/bin/python -c 'import os, sys, tiktoken; os.environ["TIKTOKEN_CACHE_DIR"] = os.path.join(sys.prefix, "share", "chatty", "tiktoken"); [tiktoken.get_encoding(n) for n in ("o200k_base", "cl100k_base")]'
```

<!-- --8<-- [end:advanced] -->

</details>

## Using Chatty

- [Configure a model endpoint or an HPC profile](docs/configuration.md)
- [Open the Chatty TUI, manage sessions and use keyboard shortcuts](docs/terminal.md)
- [Search named collections, inspect citations and use JSON](docs/retrieval.md)
- [Run the three commands separately](docs/laptop-quickstart.md#advanced--custom-pipelines)

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for the contribution policy (DCO sign-off, tests, review) and [CONTRIBUTORS.md](CONTRIBUTORS.md) for contributor credits.

```bash
uv sync --dev
pre-commit install
pytest
```

## License

chatty is released under the MIT License. See [LICENSE](LICENSE) for the full text.

**LANL Copyright Assertion O5064**

© 2026. Triad National Security, LLC. All rights reserved.
This program was produced under U.S. Government contract 89233218CNA000001 for Los Alamos
National Laboratory (LANL), which is operated by Triad National Security, LLC for the U.S.
Department of Energy/National Nuclear Security Administration. All rights in the program are
reserved by Triad National Security, LLC, and the U.S. Department of Energy/National Nuclear
Security Administration. The Government is granted for itself and others acting on its behalf a
nonexclusive, paid-up, irrevocable worldwide license in this material to reproduce, prepare
derivative works, distribute copies to the public, perform publicly and display publicly, and to permit
others to do so.
